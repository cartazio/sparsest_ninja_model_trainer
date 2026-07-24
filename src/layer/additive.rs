//! `Layer = LowRank ⊕ SparseMat` — the concrete additive-of-two-branches
//! instantiation used throughout the trainer.
//!
//! Layer is closed under the branch algebra: it implements both
//! [`LinearBranch`] and [`TrainableBranch`], so a Layer can appear inside a
//! [`crate::layer::LinearFanout`] alongside any other branch, and Layers
//! could in principle be nested (this crate doesn't currently do so).
//!
//! The struct keeps its two branches as public fields (`lr`, `s`) because the
//! turnover / support-arm machinery downstream (electrical G8, generational
//! collection, staggered admission) reaches directly into the sparse branch's
//! representation — that access remains explicit rather than mediated by the
//! trait. The trait handles the *merge/split* discipline; the sparse
//! representation stays legibly reachable for the arms that need it.

use std::io::{Read, Write};
use std::rc::Rc;

use crate::dense_kernels::{FloatWorkspace, PanelRead, PanelSum, TokenMatrix};
use crate::lowrank::LowRank;
use crate::rng::Rng;
use crate::sparse::SparseMat;

use super::branch::{LinearBranch, TrainableBranch};
use super::fanout::{
    backward_sequence_alone, backward_sequence_in_alone, forward_panel_alone,
    forward_panel_in_alone, forward_sequence_alone, forward_sequence_in_alone,
};
use super::sequence_kernel::SequenceKernel;

/// The `W = U Vᵀ + S` layer, expressed as a MERGE of two `LinearBranch`
/// instances. Both branches share `rows()` and `cols()`; the algebra requires
/// it and Layer::new asserts it.
pub struct Layer {
    /// Low-rank escape backbone `U Vᵀ`.
    pub lr: LowRank,
    /// Sparse contribution spikes `S`.
    pub s: SparseMat,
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
        let lr = LowRank::new(rows as usize, cols as usize, rank, rng);
        assert_eq!(
            <LowRank as LinearBranch>::rows(&lr),
            <SparseMat as LinearBranch>::rows(&s),
            "Layer branch row mismatch",
        );
        assert_eq!(
            <LowRank as LinearBranch>::cols(&lr),
            <SparseMat as LinearBranch>::cols(&s),
            "Layer branch column mismatch",
        );
        Layer { lr, s }
    }

    /// G1 thundering-herd fix: deterministically stagger the born-live Young
    /// cohort's initial ages so they don't all cross the Y→T threshold on the
    /// same collection. `matrix_id` must be stable and distinct per projection.
    /// See `SparseMat::stagger_initial_young_ages`.
    pub fn stagger_young(&mut self, seed: u64, matrix_id: u64, young_promote_after: u16) {
        self.s
            .stagger_initial_young_ages(seed, matrix_id, young_promote_after);
    }

    // -------- convenience wrappers used pervasively in the trainer --------

    /// Scalar MERGE (identical to `LinearBranch::forward_add` but returning a
    /// fresh output, matching the historical Layer API).
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; self.rows()];
        self.forward_add(x, &mut y);
        y
    }

    /// Scalar dual, allocating the input adjoint (matches historical API).
    pub fn backward(&mut self, x: &[f32], dy: &[f32]) -> Vec<f32> {
        let mut dx = vec![0f32; self.cols()];
        self.backward_add(x, dy, &mut dx);
        dx
    }

    /// Sequence-batched forward. Scalar CSR coordinates broadcast across a whole
    /// physical token panel; low-rank stays an independent branch.
    pub fn forward_sequence(&self, inputs: &TokenMatrix, kernel: SequenceKernel) -> TokenMatrix {
        forward_sequence_alone(self, inputs, kernel)
    }

    pub fn forward_sequence_in(
        &self,
        workspace: &Rc<FloatWorkspace>,
        inputs: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> TokenMatrix {
        forward_sequence_in_alone(self, workspace, inputs, kernel)
    }

    /// Panel-native MERGE (allocating output). Callers who need to reuse a
    /// caller-owned buffer go through `forward_panel_add` (from `LinearBranch`).
    pub fn forward_panel(&self, input: PanelRead<'_>) -> crate::dense_kernels::FeaturePanel {
        forward_panel_alone(self, input)
    }

    pub fn forward_panel_in(
        &self,
        workspace: &Rc<FloatWorkspace>,
        input: PanelRead<'_>,
    ) -> crate::dense_kernels::FeaturePanel {
        forward_panel_in_alone(self, workspace, input)
    }

    pub fn backward_sequence(
        &mut self,
        inputs: &TokenMatrix,
        output_adjoints: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> TokenMatrix {
        backward_sequence_alone(self, inputs, output_adjoints, kernel)
    }

    pub fn backward_sequence_in(
        &mut self,
        workspace: &Rc<FloatWorkspace>,
        inputs: &TokenMatrix,
        output_adjoints: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> TokenMatrix {
        backward_sequence_in_alone(self, workspace, inputs, output_adjoints, kernel)
    }

    /// Panel-native SPLIT/MERGE dual, allocating input adjoint.
    pub fn backward_panel(
        &mut self,
        input: PanelRead<'_>,
        output_adjoint: PanelRead<'_>,
    ) -> crate::dense_kernels::FeaturePanel {
        let cols = self.cols();
        let mut input_adjoint =
            crate::dense_kernels::FeaturePanel::zeros(cols, input.logical_tokens());
        self.backward_panel_add(input, output_adjoint, input_adjoint.sum());
        input_adjoint
    }

    pub fn backward_panel_in(
        &mut self,
        workspace: &Rc<FloatWorkspace>,
        input: PanelRead<'_>,
        output_adjoint: PanelRead<'_>,
    ) -> crate::dense_kernels::FeaturePanel {
        let cols = self.cols();
        let mut input_adjoint =
            crate::dense_kernels::FeaturePanel::zeros_in(workspace, cols, input.logical_tokens());
        self.backward_panel_add(input, output_adjoint, input_adjoint.sum());
        input_adjoint
    }
}

// -----------------------------------------------------------------------------
// LinearBranch / TrainableBranch impl: Layer as a MERGE of its two branches.
// The algebra is closed — a Layer is itself a linear branch made of linear
// branches, so it can appear anywhere a branch can.
// -----------------------------------------------------------------------------

impl LinearBranch for Layer {
    fn rows(&self) -> usize {
        <LowRank as LinearBranch>::rows(&self.lr)
    }

    fn cols(&self) -> usize {
        <LowRank as LinearBranch>::cols(&self.lr)
    }

    fn forward_add(&self, x: &[f32], y_acc: &mut [f32]) {
        // primal MERGE: y_acc += A x ⊕ B x
        self.s.forward_add(x, y_acc);
        self.lr.forward_add(x, y_acc);
    }

    fn forward_panel_add(&self, x: PanelRead<'_>, mut y_acc: PanelSum<'_>) {
        self.s.forward_panel_add(x, y_acc.reborrow());
        self.lr.forward_panel_add(x, y_acc.reborrow());
    }
}

impl TrainableBranch for Layer {
    fn backward_add(&mut self, x: &[f32], dy: &[f32], dx_acc: &mut [f32]) {
        // dual SPLIT (dy → each branch), dual MERGE (dx += each branch's dx contribution)
        self.s.backward_add(x, dy, dx_acc);
        self.lr.backward_add(x, dy, dx_acc);
    }

    fn backward_panel_add(
        &mut self,
        x: PanelRead<'_>,
        dy: PanelRead<'_>,
        mut dx_acc: PanelSum<'_>,
    ) {
        self.s.backward_panel_add(x, dy, dx_acc.reborrow());
        self.lr.backward_panel_add(x, dy, dx_acc.reborrow());
    }

    fn zero_grad(&mut self) {
        self.s.zero_grad();
        self.lr.zero_grad();
    }

    fn mb_snapshot(&mut self) {
        self.s.mb_snapshot();
        self.lr.mb_snapshot();
    }

    fn mb_accum(&mut self) {
        self.s.mb_accum();
        self.lr.mb_accum();
    }

    fn mb_finalize(&mut self, b: f32) {
        self.s.mb_finalize(b);
        self.lr.mb_finalize(b);
    }

    fn adam(&mut self, lr: f32, b1: f32, b2: f32, eps: f32, t: i32) {
        self.s.adam(lr, b1, b2, eps, t);
        self.lr.adam(lr, b1, b2, eps, t);
    }

    fn save(&self, w: &mut dyn Write) {
        // Ordering matches the original layer.save: low-rank first, then sparse.
        self.lr.save(w);
        self.s.save(w);
    }

    fn load_into(&mut self, r: &mut dyn Read) {
        self.lr.load_into(r);
        self.s.load_into(r);
    }
}
