//! A layer  W = U Vᵀ + S  as an explicit split/merge dual pair (AD_AS_DUALITY.md).
//!
//! Forward is a MERGE: two operators (low-rank backbone, sparse spikes) sum into one y.
//! Its adjoint is therefore a SPLIT of dy to both branches, and — because x is DUP'd
//! into both branches (primal split) — a MERGE (sum) of their dx contributions.
//!
//!   primal  MERGE (y = a ⊕ b)   ⇒   dual  SPLIT (dy → a, dy → b)
//!   primal  SPLIT/DUP (x → a,b) ⇒   dual  MERGE (dx = da + db)
//!
//! Encapsulating both here makes it impossible to feed one branch in forward and forget
//! it in backward (or in the val path) — the earlier bug class is structurally excluded.

use crate::lowrank::LowRank;
use crate::rng::Rng;
use crate::sparse::SparseMat;
use std::io::{Read, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceKernel {
    Scalar,
    Panel,
}

pub struct Layer {
    pub lr: LowRank,   // low-rank escape backbone U Vᵀ
    pub s: SparseMat,  // sparse contribution spikes
}

impl Layer {
    pub fn new(rows: u32, cols: u32, live: usize, rank: usize, std_s: f32,
               structured: bool, rng: &mut Rng) -> Self {
        let s = if structured {
            SparseMat::new_structured(rows, cols, live, std_s, rng)
        } else {
            SparseMat::new_random(rows, cols, live, std_s, rng)
        };
        Layer { s, lr: LowRank::new(rows as usize, cols as usize, rank, rng) }
    }

    /// G1 thundering-herd fix: deterministically stagger the born-live Young cohort's
    /// initial ages so they don't all cross the Y→T threshold on the same collection.
    /// `matrix_id` must be stable and distinct per projection. See
    /// `SparseMat::stagger_initial_young_ages`.
    pub fn stagger_young(&mut self, seed: u64, matrix_id: u64, young_promote_after: u16) {
        self.s.stagger_initial_young_ages(seed, matrix_id, young_promote_after);
    }

    /// MERGE: y[out] = (U Vᵀ x)[out] + (S x)[out].  Single forward used by train AND val.
    pub fn forward(&mut self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0f32; rows];
        self.s.forward_add(x, &mut y);   // branch A
        self.lr.forward_add(x, &mut y);  // branch B  (⊕ merge)
        y
    }

    /// Sequence-batched form of [`Self::forward`]. Scalar CSR coordinates are
    /// broadcast across a whole physical token panel; low-rank remains an
    /// independent branch and preserves the same merge law.
    pub fn forward_sequence(
        &mut self,
        inputs: &[Vec<f32>],
        rows: usize,
        kernel: SequenceKernel,
    ) -> Vec<Vec<f32>> {
        if kernel == SequenceKernel::Scalar {
            return inputs.iter().map(|input| self.forward(input, rows)).collect();
        }
        let input_panel = crate::dense_kernels::FeaturePanel::from_token_rows(inputs);
        let mut output_panel = crate::dense_kernels::FeaturePanel::zeros(rows, inputs.len());
        self.s.forward_panel(&input_panel, &mut output_panel);
        let mut outputs = output_panel.into_token_rows();
        for (input, output) in inputs.iter().zip(&mut outputs) {
            self.lr.forward_add(input, output);
        }
        outputs
    }

    /// Dual: SPLIT dy into both branches, MERGE (accumulate) their dx contributions.
    pub fn backward(&mut self, x: &[f32], dy: &[f32], cols: usize) -> Vec<f32> {
        let mut dx = vec![0f32; cols];
        self.s.backward(x, dy, &mut dx);   // dy → A ; dx += A†
        self.lr.backward(x, dy, &mut dx);  // dy → B ; dx += B†   (merge of grads)
        dx
    }

    /// Sequence-batched dual of [`Self::forward_sequence`].
    pub fn backward_sequence(
        &mut self,
        inputs: &[Vec<f32>],
        output_adjoints: &[Vec<f32>],
        cols: usize,
        kernel: SequenceKernel,
    ) -> Vec<Vec<f32>> {
        assert_eq!(inputs.len(), output_adjoints.len());
        if kernel == SequenceKernel::Scalar {
            return inputs
                .iter()
                .zip(output_adjoints)
                .map(|(input, output_adjoint)| self.backward(input, output_adjoint, cols))
                .collect();
        }
        let input_panel = crate::dense_kernels::FeaturePanel::from_token_rows(inputs);
        let output_adjoint_panel =
            crate::dense_kernels::FeaturePanel::from_token_rows(output_adjoints);
        let mut input_adjoint_panel =
            crate::dense_kernels::FeaturePanel::zeros(cols, inputs.len());
        self.s.backward_panel(&input_panel, &output_adjoint_panel, &mut input_adjoint_panel);
        let mut input_adjoints = input_adjoint_panel.into_token_rows();
        for ((input, output_adjoint), input_adjoint) in inputs
            .iter()
            .zip(output_adjoints)
            .zip(&mut input_adjoints)
        {
            self.lr.backward(input, output_adjoint, input_adjoint);
        }
        input_adjoints
    }

    pub fn zero_grad(&mut self) { self.s.zero_grad(); self.lr.zero_grad(); }

    /// Minibatch: snapshot sparse grad before an example; fold this example's g_b² after;
    /// finalize = optimizer_grad (Σg/B) for sparse + low-rank, contribution_event (Σg²/B).
    pub fn mb_snapshot(&mut self) { self.s.mb_snapshot(); }
    pub fn mb_accum(&mut self) { self.s.mb_accum(); }
    pub fn mb_finalize(&mut self, b: f32) { self.s.mb_finalize(b); self.lr.scale_grad(1.0 / b); }

    pub fn adam(&mut self, lr: f32, b1: f32, b2: f32, eps: f32, t: i32) {
        self.s.adam_step(lr, b1, b2, eps, t);
        self.lr.adam_step(lr, b1, b2, eps, t);
    }

    pub fn save(&self, w: &mut impl Write) { self.lr.save(w); self.s.save(w); }
    pub fn load_into(&mut self, r: &mut impl Read) { self.lr.load_into(r); self.s.load_into(r); }
}

/// Elementwise relu as a primal op with its dual (mask). Kept explicit so the
/// forward/adjoint pair sits next to each other.
pub fn relu(pre: &[f32]) -> Vec<f32> {
    pre.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect()
}
pub fn relu_bwd(dy: &mut [f32], pre: &[f32]) {
    for (d, &p) in dy.iter_mut().zip(pre) {
        if p <= 0.0 { *d = 0.0; }
    }
}

/// Embed gather is a DUP/select (row v copied into x); its dual is a scatter-MERGE
/// (accumulate dx back into the touched rows). Adam handled by caller on the touched rows.
pub fn embed_gather(emb: &[f32], ctx: &[u8], de: usize) -> Vec<f32> {
    let mut x = vec![0f32; ctx.len() * de];
    for (t, &b) in ctx.iter().enumerate() {
        let e = b as usize * de;
        x[t * de..t * de + de].copy_from_slice(&emb[e..e + de]);
    }
    x
}
