//! `assert_cell_contract` — the standard test battery every `TrainableCell`
//! must pass.
//!
//! Modeled on [`numerical_layout::tests::assert_core_laws`] in the kit's own
//! numerical-layout crate: one call verifies the load-bearing properties of
//! the trait so a new cell impl needs one test line to gain coverage.
//!
//! The battery runs at multiple seeds and (where applicable) at multiple
//! actions, catching per-action-slot bugs that a single-shot grad-check would
//! miss.
//!
//! ## What it checks
//!
//! For every seed × action combination:
//!
//! - **State-gradient correctness**: hand-VJP `backward` matches the tape
//!   oracle `forward_on_tape → tape.backward` to within `state_grad_tol`.
//!   This is [`check_trainable_cell`], repeated across multiple probes so a
//!   VJP that's exact for one probe direction but wrong for another gets
//!   caught.
//!
//! For every seed:
//!
//! - **Norm preservation** (if `expect_norm_preserving`): rollout stays inside
//!   `[1 - norm_tol, 1 + norm_tol]` of the initial norm through `depth`
//!   steps. Cheap sanity for the unitary / phase family.
//!
//! ## What it does NOT check
//!
//! - Parameter-gradient correctness (would require the impl to expose Grads
//!   flat, or another tape mirror). For now, that's on the cell's own tests.
//! - Learning behavior. Grad-check catches structural bugs; learning is a
//!   separate concern gated on a task.

use crate::cell::{check_trainable_cell, ActionId, Cell, TrainableCell};
use crate::state::{SemanticState, StateKind};
use crate::test_util::seeded_uniform;

/// Options for the cell contract battery. Sensible defaults are in
/// [`CellContractOpts::default`].
#[derive(Clone, Debug)]
pub struct CellContractOpts {
    /// Number of seeds to sweep for the grad-check.
    pub n_seeds: usize,
    /// If `Some(n)`, sweep the first `n` actions; if `None`, only test
    /// `ActionId(0)`.
    pub actions: Option<usize>,
    /// Maximum acceptable relative error in the state-gradient tape check.
    pub state_grad_tol: f32,
    /// Whether the cell is expected to preserve `‖s‖` (unitary, phase family).
    pub expect_norm_preserving: bool,
    /// Depth for the norm-preservation rollout.
    pub norm_depth: usize,
    /// Maximum relative drift `|‖s_T‖ − ‖s_0‖| / ‖s_0‖` in a norm rollout.
    pub norm_tol: f32,
}

impl Default for CellContractOpts {
    fn default() -> Self {
        Self {
            n_seeds: 4,
            actions: None,
            state_grad_tol: 5e-3,
            expect_norm_preserving: false,
            norm_depth: 32,
            norm_tol: 1e-3,
        }
    }
}

impl CellContractOpts {
    /// Preset for unitary / phase-family cells: expect norm preservation.
    pub fn unitary() -> Self {
        Self {
            expect_norm_preserving: true,
            norm_depth: 128,
            norm_tol: 5e-3,
            ..Self::default()
        }
    }

    /// Preset for real cells: standard grad-check, no norm check.
    pub fn real() -> Self {
        Self::default()
    }
}

/// Run the standard contract battery on a `TrainableCell`.
///
/// `cell_factory` builds a fresh cell for each seed so the sweep exercises
/// different parameter draws. `cell_factory(0)` should return one valid
/// instance; the exact seed-to-parameter mapping is up to the impl.
pub fn assert_cell_contract<C: TrainableCell, F: Fn(u64) -> C>(
    cell_factory: F,
    opts: &CellContractOpts,
) {
    for seed in 0..opts.n_seeds as u64 {
        let cell = cell_factory(seed);
        let d_scalar = match cell.state_kind() {
            StateKind::Real => cell.semantic_dim(),
            StateKind::Complex => 2 * cell.semantic_dim(),
            StateKind::Mixed => 2 * cell.semantic_dim(), // a pure ψ of dim d
        };

        // Sample a state and probe from seeded_uniform, keyed off the seed so
        // repeated runs produce the same trial.
        let state_vec = seeded_uniform(1000 + seed, d_scalar);
        let state = match cell.state_kind() {
            StateKind::Real => SemanticState::Real(state_vec),
            StateKind::Complex => SemanticState::Complex(state_vec),
            StateKind::Mixed => SemanticState::mixed_pure(&state_vec),
        };

        let action_count = opts.actions.unwrap_or(1).min(cell.n_actions());
        for a in 0..action_count.max(1) {
            let action = ActionId(a as u32);
            // Sweep several probes so a VJP that's exact along one direction
            // but wrong elsewhere gets caught.
            for probe_seed in 0..3 {
                let probe = seeded_uniform(2000 + seed * 8 + probe_seed as u64, d_scalar);
                let err = check_trainable_cell(&cell, &state, action, &probe);
                assert!(
                    err < opts.state_grad_tol,
                    "cell contract: state-grad error {} exceeded tol {} (seed {}, action {}, probe_seed {})",
                    err, opts.state_grad_tol, seed, a, probe_seed,
                );
            }
        }

        if opts.expect_norm_preserving {
            assert_norm_preserving(&cell, &state, opts.norm_depth, opts.norm_tol, seed);
        }
    }
}

/// Roll a cell forward for `depth` steps using `ActionId(t % n_actions)` and
/// verify the state norm stays within `tol` (relative) of the initial norm.
fn assert_norm_preserving<C: TrainableCell>(
    cell: &C,
    init: &SemanticState,
    depth: usize,
    tol: f32,
    seed: u64,
) {
    let norm_in = init.norm();
    let mut s = init.clone();
    let mut buf = match init {
        SemanticState::Real(v) => SemanticState::Real(vec![0.0; v.len()]),
        SemanticState::Complex(v) => SemanticState::Complex(vec![0.0; v.len()]),
        SemanticState::Mixed(rho) => SemanticState::Mixed(rho.clone()),
    };
    for t in 0..depth {
        let a = ActionId((t % cell.n_actions().max(1)) as u32);
        cell.forward(&s, a, &mut buf);
        std::mem::swap(&mut s, &mut buf);
    }
    let norm_out = s.norm();
    let rel = (norm_in - norm_out).abs() / norm_in.max(1e-8);
    assert!(
        rel < tol,
        "cell contract: norm drift {} exceeded tol {} over depth {} (seed {})",
        rel, tol, depth, seed,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cells_complex::ComplexRotation;
    use crate::cells_real::{Additive, PlainTanh};

    // The trait-generic battery works on any TrainableCell.

    #[test]
    fn contract_passes_for_plain_tanh() {
        assert_cell_contract(
            |seed| PlainTanh {
                d: 6,
                n_actions: 2,
                w: seeded_uniform(seed, 2 * 6 * 6),
            },
            &CellContractOpts {
                actions: Some(2),
                state_grad_tol: 1e-3,
                ..CellContractOpts::real()
            },
        );
    }

    #[test]
    fn contract_passes_for_additive() {
        assert_cell_contract(
            |seed| Additive {
                d: 5,
                n_actions: 2,
                c: seeded_uniform(seed, 2 * 5),
            },
            &CellContractOpts {
                actions: Some(2),
                state_grad_tol: 1e-3,
                ..CellContractOpts::real()
            },
        );
    }

    #[test]
    fn contract_passes_for_complex_rotation() {
        assert_cell_contract(
            |seed| ComplexRotation {
                d: 4,
                n_actions: 2,
                theta: seeded_uniform(seed, 2 * 4),
            },
            &CellContractOpts {
                actions: Some(2),
                ..CellContractOpts::unitary()
            },
        );
    }
}
