//! Semantic-slot recurrent cells for paired-slot experiments.
//!
//! This crate factors the femto (paired-slot) recurrence architecture out of the
//! trainer proper into a testable module. It is the Stage-1 landing of the ideas from:
//!
//!   - `docs/femto_paired_slot_experiments.pdf` (this session)
//!   - `docs/phase_projective_semantic_embeddings.pdf` (prior session)
//!
//! ## Scope by stage
//!
//! **Stage 1 (this crate, implemented):**
//!   - `Cell` + `TrainableCell` extension pyramid covering forward, backward, and tape-oracle grad-check
//!   - Real cells: `PlainTanh`, `Leaky`, `Residual`, `RmsResidual`, `Additive`, `LearnedGain`, `Gru`
//!   - Complex cell: `ComplexRotation` (per-slot unit rotation; the femto phase cell)
//!   - `DetachedRollout` and `FullBpttRollout`: credit-assignment boundary choices
//!   - `Action` alphabet: `Byte(0..255) | More | Done` with vocab size 258
//!   - `femto_trace` mod-K trace generator + `LocalSupervisor` interface
//!   - `bake_off::run_bake_off`: numerically reproduces the femto Exp 1 gradient table
//!
//! **Stage 2 (planned, TODO markers in-tree):**
//!   - Full unitary linear layer (Cayley or Householder parameterization) — the
//!     phase-proposal "bias-free complex linear" primitive
//!   - Radial gate `f(z_k) = g(|z_k|) · z_k` — phase-preserving nonlinearity
//!   - Gauge-covariant attention transport `T_{ij} = c̄_{ij} / |c_{ij}|` with the
//!     epsilon-guarded gradient path (attention piece not tested in femto yet)
//!   - Commutator relation channel `s_R(a, b) = 2 Im(α · b† H_R a)` for directional
//!     relations
//!   - Wire the cell path into `crate::transformer::Block` behind an opt-in Cfg flag
//!
//! **Stage 3 (planned, needs abstractions):**
//!   - Density-matrix state `Mixed(ρ)` with low-rank factored storage
//!   - Cell state update `ρ → W ρ W†` for unitary W
//!   - Mixed-state overlap `tr(ρ_i ρ_j)` as the phase-invariant attention compatibility
//!   - Separable rollout (never materialize joint ρ across positions)
//!   - Rank-management primitives (truncation, projection to rank-k manifold)
//!
//! ## Slot-in path
//!
//! To wire this into the existing transformer (kit's `src/transformer.rs`), a Stage-2
//! task must:
//!   1. Extend `Cfg::vocab` to 258 (add `More` + `Done` to the byte alphabet).
//!   2. Add a semantic-state buffer per residual position, shape (seq_len, d_semantic).
//!   3. Instantiate one `Box<dyn Cell>` in `Model` — cell type driven by `Cfg`.
//!   4. Insert a semantic update between attention and MLP (or in the residual path).
//!   5. Add future-byte decoder heads for local supervision (§3 of the femto report's
//!      "What appears useful" section).
//!
//! The `Cell`/`TrainableCell` traits's parameter-generic form is deliberately not typed against
//! kit's `FloatBuffer` / `Rc<FloatWorkspace>` machinery. That coupling happens at wire-in
//! time (Stage 2) — the current form runs standalone for femto-scale ablations.

pub mod alphabet;
pub mod anf;

pub mod bake_off;
pub mod cell;
pub mod channels;
pub mod cell_contract;
pub mod cells_complex;
pub mod cells_real;
pub mod commutator_relation;
pub mod detach;
pub mod experiments;
pub mod kuramoto_gate;
pub mod kuramoto_phase;
pub mod mixed_state;
pub mod phase_attention;
pub mod phase_state;
pub mod radial_gate;
pub mod state;
pub mod tape_ext;
pub mod test_util;
pub mod unitary;
pub mod wirtinger;

// Re-exports for common use.
pub use alphabet::{Action, Trace, femto_trace, LocalSupervisor, TerminalOnly, PerSlotDense, N_ACTIONS};
pub use cell::{check_trainable_cell, probe_gradient, rollout, ActionId, Cell, TrainableCell};
pub use cell_contract::{assert_cell_contract, CellContractOpts};
pub use cells_complex::ComplexRotation;
pub use cells_real::{Additive, Gru, LearnedGain, Leaky, PlainTanh, Residual, RmsResidual};
pub use commutator_relation::{CommutatorRelation, CommutatorRelationGrads};
pub use detach::{DetachedRollout, FullBpttRollout};
pub use kuramoto_gate::{KuramotoGate, KuramotoGateGrads};
pub use mixed_state::{DensityMatrix, LowRankRho, MixedUnitary, MixedUnitaryGrads};
pub use phase_attention::{AttentionMode, PhaseAttention, PhaseAttentionGrads};
pub use radial_gate::{RadialFn, RadialGate, RadialGateGrads};
pub use state::{SemanticState, StateKind};
pub use test_util::{normalized, seeded_normal, seeded_uniform};
pub use unitary::{UnitaryLinear, UnitaryLinearGrads};
