//! Semantic-cell traits, mirroring the trainer's `LinearBranch` /
//! `TrainableBranch` extension pyramid.
//!
//! - [`Cell`] — the minimal contract: shape (dim, kind, n_actions) and forward.
//!   Enough to *use* a cell for rollout/inference. Doesn't require gradient
//!   plumbing, so a rollout-only or serving-only path can be typed against
//!   `Cell` without dragging in optimizer machinery.
//! - [`TrainableCell`] — extends [`Cell`] with the backward hand-VJP, a
//!   Wengert-tape mirror `forward_on_tape` for grad-checking, and the per-cell
//!   `Grads` accumulator type.
//!
//! This is the numerical-layout / kit-layer pattern: minimal core trait,
//! extension trait for the extra capability, closure under composition (a
//! trace of cells is itself trained by delegating to the per-cell VJP).
//!
//! ## What Q2 flagged, still true
//!
//! The kit's `LinearBranch` is a *real linear* operator: `y = Wx`. Semantic
//! cells break that shape three ways:
//!   - state is complex-valued for the phase family,
//!   - transitions are action-conditioned (per-action parameter slots),
//!   - non-linearity is intrinsic (tanh, unitary rotation with radial gate).
//!
//! So semantic cells cannot slot as `LinearBranch` impls directly. They get
//! their own extension pyramid with the same discipline (merge-safe
//! accumulation, tape-checkable hand VJPs) instead.

use crate::state::{SemanticState, StateKind};
use crate::tape_ext::Tape;

/// An action is the surface event that drives a semantic transition. The
/// femto/paired-slot alphabet is `Byte(0..255) | More | Done`; a cell only
/// needs an integer id to index its per-action parameter slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionId(pub u32);

/// The minimal cell contract: shape and forward.
///
/// A cell maps `(previous state, action) → next state`. `forward` OVERWRITES
/// the caller-owned `next` buffer, which must have the same layout as `prev`
/// (both Real of the same length, or both Complex of the same complex-dim).
pub trait Cell {
    fn state_kind(&self) -> StateKind;
    fn semantic_dim(&self) -> usize;
    fn n_actions(&self) -> usize;
    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState);
}

/// [`Cell`] with the training-time contract: hand-VJP backward, a tape mirror
/// for grad-checking, and a per-cell gradient accumulator type.
///
/// `Grads` stays opaque so complex cells can carry complex-shaped accumulators
/// (e.g. `theta: Vec<f32>` for ComplexRotation, `(u, v): (Vec<f32>, Vec<f32>)`
/// for a low-rank cell) without leaking through the trait.
///
/// The backward convention matches `LinearBranch::backward_add`: `d_prev` is
/// an ACCUMULATING view (caller pre-zeroes if it's a leaf), and `grads` is
/// also accumulating (caller zeroes at the start of a minibatch, this method
/// adds).
pub trait TrainableCell: Cell {
    /// Per-cell gradient accumulator. Opaque; concrete cells expose the fields
    /// through the impl's inherent methods when needed.
    type Grads;

    /// Fresh gradient accumulator, zeroed.
    fn new_grads(&self) -> Self::Grads;

    /// Hand-VJP: given `s_prev`, the action, and the upstream state adjoint
    /// `d_next`, ADD the input-state gradient into `d_prev` AND add parameter
    /// gradients into `grads`. Neither buffer is overwritten; both accumulate.
    fn backward(
        &self,
        prev: &SemanticState,
        action: ActionId,
        d_next: &[f32],
        d_prev: &mut [f32],
        grads: &mut Self::Grads,
    );

    /// Forward on a shared reverse-mode tape. Every impl must provide this so
    /// the hand-VJP is checkable against `Tape::backward` — the same discipline
    /// as `crate::autodiff::check_layer` for the kit's `Layer`.
    fn forward_on_tape(
        &self,
        tape: &mut Tape,
        prev_nodes: &[usize],
        action: ActionId,
    ) -> Vec<usize>;
}

/// Rollout: run a cell forward from an initial state through a trace of
/// actions. Returns `[s_0, s_1, ..., s_T]` where `s_0 = init` and
/// `s_{t+1} = cell.forward(s_t, actions[t])`.
///
/// Uses only [`Cell`], so serving-only paths can call this without dragging
/// in the training extension.
pub fn rollout<C: Cell + ?Sized>(
    cell: &C,
    init: &SemanticState,
    actions: &[ActionId],
) -> Vec<SemanticState> {
    let mut out = Vec::with_capacity(actions.len() + 1);
    out.push(init.clone());
    let mut buf = init.clone();
    let mut next = init.clone();
    for &a in actions {
        cell.forward(&buf, a, &mut next);
        out.push(next.clone());
        std::mem::swap(&mut buf, &mut next);
    }
    out
}

/// Femto Exp 1 gradient-transport probe: run a rollout of length T, then
/// backpropagate `L = ⟨probe, s_T⟩` and return `∂L/∂s_0`.
///
/// Requires [`TrainableCell`] (for backward); the returned norm ratio
/// `‖∂L/∂s_0‖ / ‖probe‖` is what the bake-off tabulates.
pub fn probe_gradient<C: TrainableCell + ?Sized>(
    cell: &C,
    init: &SemanticState,
    actions: &[ActionId],
    probe: &[f32],
) -> Vec<f32> {
    let states = rollout(cell, init, actions);
    let final_state = states.last().unwrap();
    assert_eq!(final_state.scalar_len(), probe.len());

    let mut d_state = probe.to_vec();
    let mut grads = cell.new_grads();
    for (t, &action) in actions.iter().enumerate().rev() {
        let prev = &states[t];
        let mut d_prev = vec![0.0f32; prev.scalar_len()];
        cell.backward(prev, action, &d_state, &mut d_prev, &mut grads);
        d_state = d_prev;
    }
    d_state
}

/// Grad-check any [`TrainableCell`] against its `forward_on_tape` oracle for
/// a random state and action. Returns the worst relative error in ∂L/∂prev
/// (compared against the tape's exact reverse sweep for `L = ⟨probe, next⟩`).
///
/// This is the semantic-cells analog of `crate::autodiff::check_layer` in the
/// trainer, generalized to any `TrainableCell` impl. Every new cell gets
/// grad-check coverage as a byproduct of implementing the trait.
pub fn check_trainable_cell<C: TrainableCell>(
    cell: &C,
    state: &SemanticState,
    action: ActionId,
    probe: &[f32],
) -> f32 {
    let d = state.scalar_len();
    assert_eq!(probe.len(), d, "probe length must match state scalar length");

    // Hand VJP.
    let mut d_prev_hand = vec![0.0f32; d];
    let mut grads = cell.new_grads();
    cell.backward(state, action, probe, &mut d_prev_hand, &mut grads);

    // Tape oracle.
    let mut tape = Tape::new();
    let prev_nodes: Vec<usize> = state.as_slice().iter().map(|&v| tape.leaf(v)).collect();
    let out_nodes = cell.forward_on_tape(&mut tape, &prev_nodes, action);
    assert_eq!(out_nodes.len(), d, "forward_on_tape must produce d nodes");

    // L = Σ probe_i * out_i
    let mut l = tape.leaf(0.0);
    for i in 0..d {
        let p = tape.leaf(probe[i]);
        let po = tape.mul(p, out_nodes[i]);
        l = tape.add(l, po);
    }
    let g = tape.backward(l);

    // Compare
    let mut worst = 0.0f32;
    for i in 0..d {
        let a = d_prev_hand[i];
        let b = g[prev_nodes[i]];
        let scale = a.abs().max(b.abs());
        let e = if scale > 1e-3 {
            (a - b).abs() / scale
        } else {
            (a - b).abs()
        };
        if e > worst {
            worst = e;
        }
    }
    worst
}
