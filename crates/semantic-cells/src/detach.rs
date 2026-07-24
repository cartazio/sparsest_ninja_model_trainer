//! Detach boundary: a first-class "stop-gradient" primitive at the semantic-token boundary.
//!
//! Femto Experiment 3 showed that treating each semantic token as a credit-assignment
//! boundary (feeding stop_gradient(s_t) into the next transition) still lets local
//! supervision train the cell, without requiring full BPTT through the entire trace.
//!
//! This module provides:
//!   - `DetachedRollout::forward` : rollout that stops gradients at each boundary
//!   - `DetachedRollout::backward`: backward that respects the boundaries
//!
//! Design note. Detach isn't a "cell" — it's a rollout mode. A trace with detached
//! boundaries decomposes into independent (prev, action) → next transitions, each
//! backpropagated locally. Nothing crosses a boundary. This is what lets the plain-cell
//! and GRU baselines in femto Exp 2 solve the long task despite end-to-end gradient
//! being ~10^{-16}: the credit path is local, not through.

use crate::cell::{ActionId, Cell, TrainableCell};
use crate::state::SemanticState;

/// Trace-level rollout with a hard stop-gradient at every boundary (default).
///
/// The forward pass is identical to `crate::cell::rollout`. What differs is `backward`:
/// gradient at slot t+1 does NOT propagate to slot t. Each (s_t, action_t, s_{t+1}) triple
/// is a locally-supervised transition.
pub struct DetachedRollout;

impl DetachedRollout {
    pub fn forward<C: Cell>(
        cell: &C,
        init: &SemanticState,
        actions: &[ActionId],
    ) -> Vec<SemanticState> {
        // Same as ordinary rollout at the value level.
        crate::cell::rollout(cell, init, actions)
    }

    /// Backward with per-slot supervision. `slot_grads[t]` is the loss adjoint on `s_t`.
    /// Length must be `states.len()` (one adjoint per slot, though the initial slot's
    /// adjoint is ignored — the initial state is a leaf here).
    ///
    /// Returns accumulated parameter gradients. The state-gradients don't cross the
    /// stop-grad boundary — each transition is backpropagated in isolation.
    pub fn backward<C: TrainableCell>(
        cell: &C,
        states: &[SemanticState],
        actions: &[ActionId],
        slot_grads: &[Vec<f32>],
    ) -> C::Grads {
        assert_eq!(states.len(), actions.len() + 1);
        assert_eq!(slot_grads.len(), states.len());

        let mut grads = cell.new_grads();
        // For each transition, the adjoint of s_{t+1} is exactly slot_grads[t+1].
        // We do NOT accumulate downstream adjoints — that's the whole point of detach.
        for (t, &action) in actions.iter().enumerate() {
            let prev = &states[t];
            let d_next = &slot_grads[t + 1];
            // Discard d_prev — it doesn't cross the boundary. Local supervision only.
            let mut d_prev = vec![0.0f32; prev.scalar_len()];
            cell.backward(prev, action, d_next, &mut d_prev, &mut grads);
        }
        grads
    }
}

/// Contrast: full BPTT — gradient at slot T flows all the way back to slot 0.
/// This is the ordinary rollout backward pass, provided here as a companion so callers
/// can flip between modes with the same interface.
pub struct FullBpttRollout;

impl FullBpttRollout {
    pub fn forward<C: Cell>(
        cell: &C,
        init: &SemanticState,
        actions: &[ActionId],
    ) -> Vec<SemanticState> {
        crate::cell::rollout(cell, init, actions)
    }

    /// Backward with per-slot supervision AND cross-boundary flow. Returns
    /// (grad_wrt_init, cell_grads).
    pub fn backward<C: TrainableCell>(
        cell: &C,
        states: &[SemanticState],
        actions: &[ActionId],
        slot_grads: &[Vec<f32>],
    ) -> (Vec<f32>, C::Grads) {
        assert_eq!(states.len(), actions.len() + 1);
        assert_eq!(slot_grads.len(), states.len());

        let mut grads = cell.new_grads();
        // Start with the adjoint at the last slot, add local slot supervision as we go.
        let mut d_state = slot_grads.last().unwrap().clone();

        for (t, &action) in actions.iter().enumerate().rev() {
            let prev = &states[t];
            let mut d_prev = vec![0.0f32; prev.scalar_len()];
            cell.backward(prev, action, &d_state, &mut d_prev, &mut grads);
            // Add local slot supervision at slot t (before the cross-time flow).
            for (i, g) in slot_grads[t].iter().enumerate() {
                d_prev[i] += g;
            }
            d_state = d_prev;
        }
        (d_state, grads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cells_real::{Additive, AdditiveGrads};
    use crate::state::SemanticState;

    #[test]
    fn detached_backward_ignores_downstream_adjoints() {
        // With an additive cell (identity gradient in state), full BPTT would sum
        // adjoints across all downstream slots; detached should not.
        let d = 3;
        let cell = Additive {
            d,
            n_actions: 2,
            c: vec![0.1; 2 * d],
        };
        let init = SemanticState::real_zeros(d);
        let actions = vec![ActionId(0), ActionId(1), ActionId(0)];
        let states = DetachedRollout::forward(&cell, &init, &actions);

        // Local supervision: adjoint 1.0 on last slot only.
        let mut slot_grads: Vec<Vec<f32>> = (0..states.len()).map(|_| vec![0.0f32; d]).collect();
        for v in slot_grads.last_mut().unwrap().iter_mut() {
            *v = 1.0;
        }

        let AdditiveGrads { c: g_detached } =
            DetachedRollout::backward(&cell, &states, &actions, &slot_grads);

        // Detached: only the LAST transition (action = ActionId(0), the third action) sees
        // the adjoint, so only c[action=0, ...] gets +1 for each dim, and just once.
        // action[2] is ActionId(0), so grads on c[0, i] should be 1.0.
        // But c[0, i] was also used for action[0] — that transition's adjoint is 0 (no
        // supervision on slot 1), so it doesn't accumulate.
        for i in 0..d {
            assert!((g_detached[0 * d + i] - 1.0).abs() < 1e-6);
            assert!((g_detached[1 * d + i]).abs() < 1e-6);
        }
    }

    #[test]
    fn full_bptt_accumulates_downstream() {
        let d = 3;
        let cell = Additive {
            d,
            n_actions: 2,
            c: vec![0.1; 2 * d],
        };
        let init = SemanticState::real_zeros(d);
        let actions = vec![ActionId(0), ActionId(1), ActionId(0)];
        let states = FullBpttRollout::forward(&cell, &init, &actions);

        let mut slot_grads: Vec<Vec<f32>> = (0..states.len()).map(|_| vec![0.0f32; d]).collect();
        for v in slot_grads.last_mut().unwrap().iter_mut() {
            *v = 1.0;
        }

        let (_d_init, AdditiveGrads { c: g_full }) =
            FullBpttRollout::backward(&cell, &states, &actions, &slot_grads);

        // Full BPTT with identity gradient: adjoint 1.0 propagates from slot 3 all the way back.
        // Action[0]=0 fires at t=0 (adds c[0]), sees adjoint 1.0 → +1.
        // Action[1]=1 fires at t=1 (adds c[1]), sees adjoint 1.0 → +1.
        // Action[2]=0 fires at t=2 (adds c[0]), sees adjoint 1.0 → +1.
        // So c[0, i] should be 2.0 and c[1, i] should be 1.0.
        for i in 0..d {
            assert!((g_full[0 * d + i] - 2.0).abs() < 1e-6);
            assert!((g_full[1 * d + i] - 1.0).abs() < 1e-6);
        }
    }
}
