//! ANF-style linear fanout: one let-bound input consumed by N sibling linear
//! branches.
//!
//! The primal fanout is a SPLIT/DUP (`x → a_1, ..., a_N`) whose dual is a MERGE
//! (`dx = Σ_i da_i`). Because forward and reverse are packaged together here,
//! the earlier bug class — forgetting one sibling in reverse — is structurally
//! excluded.
//!
//! Fanout is generic over the branch type `L: LinearBranch`, following the
//! taste of `numerical-layout` where iteration structure is const-generic over
//! rank *and* generic over the concrete layout implementation. In practice
//! `L = Layer` (three-way QKV, two-way gate/up), but the abstraction admits any
//! branch impl.

use std::rc::Rc;

use crate::dense_kernels::{FeaturePanel, FloatWorkspace, PanelRead, TokenMatrix};

use super::branch::{LinearBranch, TrainableBranch};
use super::sequence_kernel::SequenceKernel;

/// One let-bound input, N sibling branches.
///
/// `LinearFanout::new` asserts that all branches agree on `cols()` (input size).
/// Row counts are per-branch — the result is an N-tuple of outputs, one per
/// branch's row count.
pub struct LinearFanout<'a, L: LinearBranch, const N: usize> {
    branches: [&'a L; N],
}

impl<'a, L: LinearBranch, const N: usize> LinearFanout<'a, L, N> {
    pub fn new(branches: [&'a L; N]) -> Self {
        assert!(N > 0, "a fanout must contain at least one use");
        let cols = branches[0].cols();
        assert!(
            branches.iter().all(|branch| branch.cols() == cols),
            "LinearFanout: sibling branches must share input width",
        );
        Self { branches }
    }

    pub fn forward_panel(self, input: PanelRead<'_>) -> [FeaturePanel; N] {
        self.branches
            .map(|branch| forward_panel_alone(branch, input))
    }

    pub fn forward_panel_in(
        self,
        workspace: &Rc<FloatWorkspace>,
        input: PanelRead<'_>,
    ) -> [FeaturePanel; N] {
        self.branches
            .map(|branch| forward_panel_in_alone(branch, workspace, input))
    }

    pub fn forward_sequence(
        self,
        inputs: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> [TokenMatrix; N] {
        self.branches
            .map(|branch| forward_sequence_alone(branch, inputs, kernel))
    }

    pub fn forward_sequence_in(
        self,
        workspace: &Rc<FloatWorkspace>,
        inputs: &TokenMatrix,
        kernel: SequenceKernel,
    ) -> [TokenMatrix; N] {
        self.branches
            .map(|branch| forward_sequence_in_alone(branch, workspace, inputs, kernel))
    }
}

/// Reverse executor for [`LinearFanout`]. Mutable branch access is required
/// only here — parameter adjoints accumulate during each VJP.
pub struct LinearFanoutAdjoint<'a, L: TrainableBranch, const N: usize> {
    branches: [&'a mut L; N],
}

impl<'a, L: TrainableBranch, const N: usize> LinearFanoutAdjoint<'a, L, N> {
    pub fn new(branches: [&'a mut L; N]) -> Self {
        assert!(N > 0, "a fanout must contain at least one use");
        let cols = branches[0].cols();
        assert!(
            branches.iter().all(|branch| branch.cols() == cols),
            "LinearFanoutAdjoint: sibling branches must share input width",
        );
        Self { branches }
    }

    pub fn backward_panel(
        self,
        input: PanelRead<'_>,
        output_adjoints: [PanelRead<'_>; N],
    ) -> FeaturePanel {
        let cols = self.branches[0].cols();
        let mut input_adjoint = FeaturePanel::zeros(cols, input.logical_tokens());
        let mut sum = input_adjoint.sum();
        for (branch, output_adjoint) in self.branches.into_iter().zip(output_adjoints) {
            branch.backward_panel_add(input, output_adjoint, sum.reborrow());
        }
        input_adjoint
    }

    pub fn backward_panel_in(
        self,
        workspace: &Rc<FloatWorkspace>,
        input: PanelRead<'_>,
        output_adjoints: [PanelRead<'_>; N],
    ) -> FeaturePanel {
        let cols = self.branches[0].cols();
        let mut input_adjoint = FeaturePanel::zeros_in(workspace, cols, input.logical_tokens());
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
        let cols = self.branches[0].cols();
        let mut input_adjoint = TokenMatrix::zeros(inputs.tokens(), cols);
        for (branch, output_adjoint) in self.branches.into_iter().zip(output_adjoints) {
            let branch_adjoint = backward_sequence_alone(branch, inputs, output_adjoint, kernel);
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
        let cols = self.branches[0].cols();
        let mut input_adjoint = TokenMatrix::zeros_in(workspace, inputs.tokens(), cols);
        for (branch, output_adjoint) in self.branches.into_iter().zip(output_adjoints) {
            let branch_adjoint =
                backward_sequence_in_alone(branch, workspace, inputs, output_adjoint, kernel);
            for (sum, contribution) in input_adjoint.rows_mut().zip(branch_adjoint.rows()) {
                for (sum, contribution) in sum.iter_mut().zip(contribution) {
                    *sum += contribution;
                }
            }
        }
        input_adjoint
    }
}

// --- single-branch helpers shared with `additive.rs` -----------------------
//
// These allocate the output and delegate the MERGE into it. Keeping them free
// functions (rather than trait methods) lets both fanout and Layer share the
// dispatch without imposing an allocation policy on the branch impls.

pub(super) fn forward_panel_alone<L: LinearBranch>(
    branch: &L,
    input: PanelRead<'_>,
) -> FeaturePanel {
    let mut out = FeaturePanel::zeros(branch.rows(), input.logical_tokens());
    branch.forward_panel_add(input, out.sum());
    out
}

pub(super) fn forward_panel_in_alone<L: LinearBranch>(
    branch: &L,
    workspace: &Rc<FloatWorkspace>,
    input: PanelRead<'_>,
) -> FeaturePanel {
    let mut out = FeaturePanel::zeros_in(workspace, branch.rows(), input.logical_tokens());
    branch.forward_panel_add(input, out.sum());
    out
}

pub(super) fn forward_sequence_alone<L: LinearBranch>(
    branch: &L,
    inputs: &TokenMatrix,
    kernel: SequenceKernel,
) -> TokenMatrix {
    match kernel {
        SequenceKernel::Scalar => {
            let mut out = TokenMatrix::zeros(inputs.tokens(), branch.rows());
            for (input, output) in inputs.rows().zip(out.rows_mut()) {
                branch.forward_add(input, output);
            }
            out
        }
        SequenceKernel::Panel => {
            let input_panel = FeaturePanel::from_token_matrix(inputs);
            forward_panel_alone(branch, input_panel.read()).into_token_matrix()
        }
    }
}

pub(super) fn forward_sequence_in_alone<L: LinearBranch>(
    branch: &L,
    workspace: &Rc<FloatWorkspace>,
    inputs: &TokenMatrix,
    kernel: SequenceKernel,
) -> TokenMatrix {
    match kernel {
        SequenceKernel::Scalar => {
            let mut out = TokenMatrix::zeros_in(workspace, inputs.tokens(), branch.rows());
            for (input, output) in inputs.rows().zip(out.rows_mut()) {
                branch.forward_add(input, output);
            }
            out
        }
        SequenceKernel::Panel => {
            let input_panel = FeaturePanel::from_token_matrix_in(workspace, inputs);
            forward_panel_in_alone(branch, workspace, input_panel.read())
                .into_token_matrix_in(workspace)
        }
    }
}

pub(super) fn backward_sequence_alone<L: TrainableBranch>(
    branch: &mut L,
    inputs: &TokenMatrix,
    output_adjoints: &TokenMatrix,
    kernel: SequenceKernel,
) -> TokenMatrix {
    match kernel {
        SequenceKernel::Scalar => {
            let mut dx = TokenMatrix::zeros(inputs.tokens(), branch.cols());
            for ((input, output_adjoint), input_adjoint) in inputs
                .rows()
                .zip(output_adjoints.rows())
                .zip(dx.rows_mut())
            {
                branch.backward_add(input, output_adjoint, input_adjoint);
            }
            dx
        }
        SequenceKernel::Panel => {
            let input_panel = FeaturePanel::from_token_matrix(inputs);
            let output_adjoint_panel = FeaturePanel::from_token_matrix(output_adjoints);
            let cols = branch.cols();
            let mut input_adjoint = FeaturePanel::zeros(cols, input_panel.read().logical_tokens());
            branch.backward_panel_add(
                input_panel.read(),
                output_adjoint_panel.read(),
                input_adjoint.sum(),
            );
            input_adjoint.into_token_matrix()
        }
    }
}

pub(super) fn backward_sequence_in_alone<L: TrainableBranch>(
    branch: &mut L,
    workspace: &Rc<FloatWorkspace>,
    inputs: &TokenMatrix,
    output_adjoints: &TokenMatrix,
    kernel: SequenceKernel,
) -> TokenMatrix {
    match kernel {
        SequenceKernel::Scalar => {
            let mut dx = TokenMatrix::zeros_in(workspace, inputs.tokens(), branch.cols());
            for ((input, output_adjoint), input_adjoint) in inputs
                .rows()
                .zip(output_adjoints.rows())
                .zip(dx.rows_mut())
            {
                branch.backward_add(input, output_adjoint, input_adjoint);
            }
            dx
        }
        SequenceKernel::Panel => {
            let input_panel = FeaturePanel::from_token_matrix_in(workspace, inputs);
            let output_adjoint_panel =
                FeaturePanel::from_token_matrix_in(workspace, output_adjoints);
            let cols = branch.cols();
            let mut input_adjoint =
                FeaturePanel::zeros_in(workspace, cols, input_panel.read().logical_tokens());
            branch.backward_panel_add(
                input_panel.read(),
                output_adjoint_panel.read(),
                input_adjoint.sum(),
            );
            input_adjoint.into_token_matrix_in(workspace)
        }
    }
}
