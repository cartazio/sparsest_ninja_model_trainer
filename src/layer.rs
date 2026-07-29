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

use crate::dense_kernels::{FloatWorkspace, TokenMatrix};
use crate::lowrank::LowRank;
use crate::sampling::Rng;
use crate::sparse::SparseMat;
use std::io::{Read, Write};
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceKernel {
    Scalar,
    Panel,
}

pub struct Layer {
    pub lr: LowRank,  // low-rank escape backbone U Vᵀ
    pub s: SparseMat, // sparse contribution spikes
}

/// One let-bound tensor used by several linear bindings.
///
/// This is the executing model-layer form of ANF use-count fan-out: no
/// source-level `Split` node is invented. Forward copies the immutable input
/// capability to every use; reverse accumulates every use's adjoint into one
/// uniquely owned panel.
pub struct LinearFanout<'a, const N: usize> {
    branches: [&'a Layer; N],
}

impl<'a, const N: usize> LinearFanout<'a, N> {
    pub fn new(branches: [&'a Layer; N]) -> Self {
        assert!(N > 0, "a fanout must contain at least one use");
        let cols = branches[0].lr.cols;
        assert!(branches.iter().all(|branch| branch.lr.cols == cols));
        Self { branches }
    }

    pub fn forward_panel(
        self,
        input: crate::dense_kernels::PanelRead<'_>,
    ) -> [crate::dense_kernels::FeaturePanel; N] {
        self.branches.map(|branch| branch.forward_panel(input))
    }

    pub fn forward_panel_in(
        self,
        workspace: &Rc<FloatWorkspace>,
        input: crate::dense_kernels::PanelRead<'_>,
    ) -> [crate::dense_kernels::FeaturePanel; N] {
        self.branches
            .map(|branch| branch.forward_panel_in(workspace, input))
    }

    pub fn forward_sequence(
        self,
        inputs: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> [TokenMatrix; N] {
        self.branches
            .map(|branch| branch.forward_sequence(inputs, kernel))
    }

    pub fn forward_sequence_in(
        self,
        workspace: &Rc<FloatWorkspace>,
        inputs: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> [TokenMatrix; N] {
        self.branches
            .map(|branch| branch.forward_sequence_in(workspace, inputs, kernel))
    }
}

/// Reverse executor for [`LinearFanout`]. Mutable branch access is required
/// only here because parameter adjoints are accumulated during each VJP.
pub struct LinearFanoutAdjoint<'a, const N: usize> {
    branches: [&'a mut Layer; N],
}

impl<'a, const N: usize> LinearFanoutAdjoint<'a, N> {
    pub fn new(branches: [&'a mut Layer; N]) -> Self {
        assert!(N > 0, "a fanout must contain at least one use");
        let cols = branches[0].lr.cols;
        assert!(branches.iter().all(|branch| branch.lr.cols == cols));
        Self { branches }
    }

    pub fn backward_panel(
        self,
        input: crate::dense_kernels::PanelRead<'_>,
        output_adjoints: [crate::dense_kernels::PanelRead<'_>; N],
    ) -> crate::dense_kernels::FeaturePanel {
        let cols = self.branches[0].lr.cols;
        let mut input_adjoint =
            crate::dense_kernels::FeaturePanel::zeros(cols, input.logical_tokens());
        let mut sum = input_adjoint.sum();
        for (branch, output_adjoint) in self.branches.into_iter().zip(output_adjoints) {
            branch.backward_panel_add(input, output_adjoint, sum.reborrow());
        }
        input_adjoint
    }

    pub fn backward_panel_in(
        self,
        workspace: &Rc<FloatWorkspace>,
        input: crate::dense_kernels::PanelRead<'_>,
        output_adjoints: [crate::dense_kernels::PanelRead<'_>; N],
    ) -> crate::dense_kernels::FeaturePanel {
        let cols = self.branches[0].lr.cols;
        let mut input_adjoint =
            crate::dense_kernels::FeaturePanel::zeros_in(workspace, cols, input.logical_tokens());
        let mut sum = input_adjoint.sum();
        for (branch, output_adjoint) in self.branches.into_iter().zip(output_adjoints) {
            branch.backward_panel_add(input, output_adjoint, sum.reborrow());
        }
        input_adjoint
    }

    pub fn backward_sequence(
        self,
        inputs: &TokenMatrix,
        output_adjoints: [&TokenMatrix; N],
        kernel: SequenceKernel,
    ) -> TokenMatrix {
        assert!(output_adjoints
            .iter()
            .all(|output_adjoint| output_adjoint.tokens() == inputs.tokens()));
        let cols = self.branches[0].lr.cols;
        let mut input_adjoint = TokenMatrix::zeros(inputs.tokens(), cols);
        for (branch, output_adjoint) in self.branches.into_iter().zip(output_adjoints) {
            let branch_adjoint = branch.backward_sequence(inputs, output_adjoint, kernel);
            for (sum, contribution) in input_adjoint.rows_mut().zip(branch_adjoint.rows()) {
                for (sum, contribution) in sum.iter_mut().zip(contribution) {
                    *sum += contribution;
                }
            }
        }
        input_adjoint
    }

    pub fn backward_sequence_in(
        self,
        workspace: &Rc<FloatWorkspace>,
        inputs: &TokenMatrix,
        output_adjoints: [&TokenMatrix; N],
        kernel: SequenceKernel,
    ) -> TokenMatrix {
        assert!(output_adjoints
            .iter()
            .all(|output_adjoint| output_adjoint.tokens() == inputs.tokens()));
        let cols = self.branches[0].lr.cols;
        let mut input_adjoint = TokenMatrix::zeros_in(workspace, inputs.tokens(), cols);
        for (branch, output_adjoint) in self.branches.into_iter().zip(output_adjoints) {
            let branch_adjoint =
                branch.backward_sequence_in(workspace, inputs, output_adjoint, kernel);
            for (sum, contribution) in input_adjoint.rows_mut().zip(branch_adjoint.rows()) {
                for (sum, contribution) in sum.iter_mut().zip(contribution) {
                    *sum += contribution;
                }
            }
        }
        input_adjoint
    }
}

impl Layer {
    pub fn new(
        rows: u32,
        cols: u32,
        live: usize,
        rank: usize,
        std_s: f32,
        structured: bool,
        rng: &mut Rng,
    ) -> Self {
        let s = if structured {
            SparseMat::new_structured(rows, cols, live, std_s, rng)
        } else {
            SparseMat::new_random(rows, cols, live, std_s, rng)
        };
        Layer {
            s,
            lr: LowRank::new(rows as usize, cols as usize, rank, rng),
        }
    }

    /// G1 thundering-herd fix: deterministically stagger the born-live Young cohort's
    /// initial ages so they don't all cross the Y→T threshold on the same collection.
    /// `matrix_id` must be stable and distinct per projection. See
    /// `SparseMat::stagger_initial_young_ages`.
    pub fn stagger_young(&mut self, seed: u64, matrix_id: u64, young_promote_after: u16) {
        self.s
            .stagger_initial_young_ages(seed, matrix_id, young_promote_after);
    }

    /// MERGE: y[out] = (U Vᵀ x)[out] + (S x)[out].  Single forward used by train AND val.
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let rows = self.lr.rows;
        assert_eq!(rows, self.s.rows as usize, "Layer branch row mismatch");
        let mut y = vec![0f32; rows];
        self.s.forward_add(x, &mut y); // branch A
        self.lr.forward_add(x, &mut y); // branch B  (⊕ merge)
        y
    }

    /// Sequence-batched form of [`Self::forward`]. Scalar CSR coordinates are
    /// broadcast across a whole physical token panel; low-rank remains an
    /// independent branch and preserves the same merge law.
    pub fn forward_sequence(&self, inputs: &TokenMatrix, kernel: SequenceKernel) -> TokenMatrix {
        if kernel == SequenceKernel::Scalar {
            let mut output = TokenMatrix::zeros(inputs.tokens(), self.lr.rows);
            for (input, output) in inputs.rows().zip(output.rows_mut()) {
                self.s.forward_add(input, output);
                self.lr.forward_add(input, output);
            }
            return output;
        }
        let input_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(inputs);
        self.forward_panel(input_panel.read()).into_token_matrix()
    }

    pub fn forward_sequence_in(
        &self,
        workspace: &Rc<FloatWorkspace>,
        inputs: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> TokenMatrix {
        if kernel == SequenceKernel::Scalar {
            let mut output = TokenMatrix::zeros_in(workspace, inputs.tokens(), self.lr.rows);
            for (input, output) in inputs.rows().zip(output.rows_mut()) {
                self.s.forward_add(input, output);
                self.lr.forward_add(input, output);
            }
            return output;
        }
        let input_panel =
            crate::dense_kernels::FeaturePanel::from_token_matrix_in(workspace, inputs);
        self.forward_panel_in(workspace, input_panel.read())
            .into_token_matrix_in(workspace)
    }

    /// Panel-native merge. The caller owns the panel lifetime and may reuse one
    /// input across sibling projections.
    pub fn forward_panel(
        &self,
        input: crate::dense_kernels::PanelRead<'_>,
    ) -> crate::dense_kernels::FeaturePanel {
        let rows = self.lr.rows;
        assert_eq!(rows, self.s.rows as usize, "Layer branch row mismatch");
        let mut output_panel =
            crate::dense_kernels::FeaturePanel::zeros(rows, input.logical_tokens());
        let mut output_sum = output_panel.sum();
        self.s.forward_panel(input, output_sum.reborrow());
        self.lr.forward_panel_add(input, output_sum.reborrow());
        output_panel
    }

    pub fn forward_panel_in(
        &self,
        workspace: &Rc<FloatWorkspace>,
        input: crate::dense_kernels::PanelRead<'_>,
    ) -> crate::dense_kernels::FeaturePanel {
        let rows = self.lr.rows;
        assert_eq!(rows, self.s.rows as usize, "Layer branch row mismatch");
        let mut output_panel =
            crate::dense_kernels::FeaturePanel::zeros_in(workspace, rows, input.logical_tokens());
        let mut output_sum = output_panel.sum();
        self.s.forward_panel(input, output_sum.reborrow());
        self.lr.forward_panel_add(input, output_sum.reborrow());
        output_panel
    }

    /// Dual: SPLIT dy into both branches, MERGE (accumulate) their dx contributions.
    pub fn backward(&mut self, x: &[f32], dy: &[f32]) -> Vec<f32> {
        let cols = self.lr.cols;
        assert_eq!(cols, self.s.cols as usize, "Layer branch column mismatch");
        let mut dx = vec![0f32; cols];
        self.s.backward(x, dy, &mut dx); // dy → A ; dx += A†
        self.lr.backward(x, dy, &mut dx); // dy → B ; dx += B†   (merge of grads)
        dx
    }

    /// Sequence-batched dual of [`Self::forward_sequence`].
    pub fn backward_sequence(
        &mut self,
        inputs: &TokenMatrix,
        output_adjoints: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> TokenMatrix {
        assert_eq!(inputs.tokens(), output_adjoints.tokens());
        if kernel == SequenceKernel::Scalar {
            let mut input_adjoint = TokenMatrix::zeros(inputs.tokens(), self.lr.cols);
            for ((input, output_adjoint), input_adjoint) in inputs
                .rows()
                .zip(output_adjoints.rows())
                .zip(input_adjoint.rows_mut())
            {
                self.s.backward(input, output_adjoint, input_adjoint);
                self.lr.backward(input, output_adjoint, input_adjoint);
            }
            return input_adjoint;
        }
        let input_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(inputs);
        let output_adjoint_panel =
            crate::dense_kernels::FeaturePanel::from_token_matrix(output_adjoints);
        self.backward_panel(input_panel.read(), output_adjoint_panel.read())
            .into_token_matrix()
    }

    pub fn backward_sequence_in(
        &mut self,
        workspace: &Rc<FloatWorkspace>,
        inputs: &TokenMatrix,
        output_adjoints: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> TokenMatrix {
        assert_eq!(inputs.tokens(), output_adjoints.tokens());
        if kernel == SequenceKernel::Scalar {
            let mut input_adjoint = TokenMatrix::zeros_in(workspace, inputs.tokens(), self.lr.cols);
            for ((input, output_adjoint), input_adjoint) in inputs
                .rows()
                .zip(output_adjoints.rows())
                .zip(input_adjoint.rows_mut())
            {
                self.s.backward(input, output_adjoint, input_adjoint);
                self.lr.backward(input, output_adjoint, input_adjoint);
            }
            return input_adjoint;
        }
        let input_panel =
            crate::dense_kernels::FeaturePanel::from_token_matrix_in(workspace, inputs);
        let output_adjoint_panel =
            crate::dense_kernels::FeaturePanel::from_token_matrix_in(workspace, output_adjoints);
        self.backward_panel_in(workspace, input_panel.read(), output_adjoint_panel.read())
            .into_token_matrix_in(workspace)
    }

    /// Panel-native split/merge dual. The returned input adjoint can be merged
    /// with sibling adjoints before any token-row reformat.
    pub fn backward_panel(
        &mut self,
        input: crate::dense_kernels::PanelRead<'_>,
        output_adjoint: crate::dense_kernels::PanelRead<'_>,
    ) -> crate::dense_kernels::FeaturePanel {
        let cols = self.lr.cols;
        assert_eq!(cols, self.s.cols as usize, "Layer branch column mismatch");
        let mut input_adjoint_panel =
            crate::dense_kernels::FeaturePanel::zeros(cols, input.logical_tokens());
        self.backward_panel_add(input, output_adjoint, input_adjoint_panel.sum());
        input_adjoint_panel
    }

    pub fn backward_panel_in(
        &mut self,
        workspace: &Rc<FloatWorkspace>,
        input: crate::dense_kernels::PanelRead<'_>,
        output_adjoint: crate::dense_kernels::PanelRead<'_>,
    ) -> crate::dense_kernels::FeaturePanel {
        let cols = self.lr.cols;
        assert_eq!(cols, self.s.cols as usize, "Layer branch column mismatch");
        let mut input_adjoint_panel =
            crate::dense_kernels::FeaturePanel::zeros_in(workspace, cols, input.logical_tokens());
        self.backward_panel_add(input, output_adjoint, input_adjoint_panel.sum());
        input_adjoint_panel
    }

    /// Add this branch's adjoint into a uniquely owned sum view. Immutable
    /// primal panels may be shared across sibling factors; the writable merge
    /// target remains singular.
    pub fn backward_panel_add(
        &mut self,
        input: crate::dense_kernels::PanelRead<'_>,
        output_adjoint: crate::dense_kernels::PanelRead<'_>,
        mut input_adjoint: crate::dense_kernels::PanelSum<'_>,
    ) {
        self.s
            .backward_panel(input, output_adjoint, input_adjoint.reborrow());
        self.lr
            .backward_panel(input, output_adjoint, input_adjoint.reborrow());
    }

    pub fn zero_grad(&mut self) {
        self.s.zero_grad();
        self.lr.zero_grad();
    }

    /// Minibatch: snapshot sparse grad before an example; fold this example's g_b² after;
    /// finalize = optimizer_grad (Σg/B) for sparse + low-rank, contribution_event (Σg²/B).
    pub fn mb_snapshot(&mut self) {
        self.s.mb_snapshot();
    }
    pub fn mb_accum(&mut self) {
        self.s.mb_accum();
    }
    pub fn mb_finalize(&mut self, b: f32) {
        self.s.mb_finalize(b);
        self.lr.scale_grad(1.0 / b);
    }
    pub fn mb_finalize_grad_only(&mut self, b: f32) {
        self.s.mb_finalize_grad_only(b);
        self.lr.scale_grad(1.0 / b);
    }

    pub fn adam(&mut self, lr: f32, b1: f32, b2: f32, eps: f32, t: i32) {
        self.s.adam_step(lr, b1, b2, eps, t);
        self.lr.adam_step(lr, b1, b2, eps, t);
    }

    pub fn save(&self, w: &mut impl Write) {
        self.lr.save(w);
        self.s.save(w);
    }
    pub fn load_into(&mut self, r: &mut impl Read) {
        self.lr.load_into(r);
        self.s.load_into(r);
    }
}

/// Elementwise relu as a primal op with its dual (mask). Kept explicit so the
/// forward/adjoint pair sits next to each other.
pub fn relu(pre: &[f32]) -> Vec<f32> {
    pre.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect()
}
pub fn relu_bwd(dy: &mut [f32], pre: &[f32]) {
    for (d, &p) in dy.iter_mut().zip(pre) {
        if p <= 0.0 {
            *d = 0.0;
        }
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
