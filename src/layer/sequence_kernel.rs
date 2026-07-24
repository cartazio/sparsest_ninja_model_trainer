//! Dispatch-granularity choice for sequence-batched branch application.
//!
//! Kept in its own module because it's an *orthogonal concern* to the branch
//! algebra: any `LinearBranch` runs at either granularity, and the choice is a
//! caller-side dispatch decision, not a property of the branch.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceKernel {
    /// Row-at-a-time scalar dispatch: each token flows through `forward_add`.
    Scalar,
    /// Panel dispatch: whole physical token panels flow through
    /// `forward_panel_add`.
    Panel,
}
