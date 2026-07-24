//! Linear branch algebra for the trainer's layers.
//!
//! # Split/merge duality made structural
//!
//! Every Layer is a MERGE of one or more linear branches: `y = A_1 x ⊕ … ⊕ A_n x`.
//! The current `Layer` type instantiates two branches (`A_1 = U Vᵀ`, `A_2 = S`),
//! but the algebra is not fixed to those two branch kinds — anything that
//! implements [`LinearBranch`] is admissible, and Layer itself is such a thing
//! (a Layer is a linear branch made of two other linear branches; the algebra
//! is closed).
//!
//! Following `AD_AS_DUALITY.md`:
//!
//!   primal  MERGE (y = a ⊕ b)   ⇒   dual  SPLIT (dy → a, dy → b)
//!   primal  SPLIT/DUP (x → a,b) ⇒   dual  MERGE (dx = da + db)
//!
//! The [`LinearBranch`] and [`TrainableBranch`] traits factor out this
//! discipline. Every branch — sparse, low-rank, a whole Layer — provides the
//! same MERGE (`forward_add`, `forward_panel_add`) whose adjoint is a MERGE-of-
//! contributions (`backward_add`, `backward_panel_add`). Every uniquely-owned
//! merge target is a plain `&mut [f32]` (scalar) or a [`PanelSum<'_>`] (panel);
//! neither can be aliased between two callers, structurally excluding the
//! "forget one branch in reverse" bug class.
//!
//! # Module layout
//!
//! The concerns are separated:
//!
//! - [`branch`] — the traits (`LinearBranch`, `TrainableBranch`), the algebraic
//!   contract every branch satisfies.
//! - [`fanout`] — `LinearFanout` and `LinearFanoutAdjoint`, ANF-style one-input-
//!   many-branches, generic over the branch type.
//! - [`additive`] — the concrete two-branch `Layer` currently used everywhere.
//! - [`sequence_kernel`] — dispatch-granularity choice (scalar vs panel),
//!   orthogonal to the branch algebra.
//! - [`elementwise`] — non-linear pointwise primal/adjoint pairs (`relu`,
//!   `embed_gather`) that sit outside the linear algebra but share the
//!   forward/adjoint-pair naming discipline.
//!
//! The layout mirrors the `numerical-layout` crate's file-per-concern split.
//!
//! [`PanelSum<'_>`]: crate::dense_kernels::PanelSum

pub mod additive;
pub mod branch;
pub mod elementwise;
pub mod fanout;
pub mod sequence_kernel;

pub use additive::Layer;
pub use branch::{
    assert_branch_contract, check_trainable_branch, BranchCheck, BranchContractOpts,
    LinearBranch, TrainableBranch,
};
pub use elementwise::{embed_gather, relu, relu_bwd};
pub use fanout::{LinearFanout, LinearFanoutAdjoint};
pub use sequence_kernel::SequenceKernel;
