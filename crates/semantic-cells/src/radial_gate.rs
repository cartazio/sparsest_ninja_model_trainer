//! Radial gate: the phase-preserving nonlinearity that pairs with
//! [`UnitaryLinear`][crate::unitary::UnitaryLinear].
//!
//! Without a nonlinearity between unitaries the phase family is just a
//! product `U_1 U_2 … U_n` — one big unitary. To compute anything nontrivial
//! we need a nonlinearity that respects the "ray is the meaning" principle:
//! rescale magnitude by a learned function of `|z|`, keep the ray direction
//! fixed. This is the modReLU family (Arjovsky et al 2016 in the unitary-RNN
//! literature), lifted to per-slot learnable biases.
//!
//! ## Family
//!
//! Given complex slot `z_k = r_k · e^{i φ_k}` with `r_k = |z_k|`, apply
//! elementwise per action `a`:
//!
//!   `f_a(z_k) = g_a(r_k) · z_k / max(r_k, eps)`
//!
//! where `g_a: ℝ → ℝ` is a real per-slot function. Three choices, all with
//! per-slot per-action bias `b_{a,k}`:
//!
//! - **Softplus modReLU** (default): `g_a(r) = softplus(r + b_{a,k})`.
//!   Smooth everywhere, non-vanishing gradient, well-behaved for grad-check.
//! - **ReLU modReLU** (Arjovsky): `g_a(r) = ReLU(r + b_{a,k})`. Cheap,
//!   introduces a hard cutoff — magnitudes below the bias's threshold
//!   collapse to zero, killing the ray.
//! - **Identity**: `g_a(r) = r`, no nonlinearity. Baseline / passthrough.
//!
//! The `eps` guard prevents `z/|z|` divide-by-zero at the origin. When
//! `|z| = 0` the ray direction is undefined; the eps floor sends `f(0) = 0`
//! smoothly rather than exploding.

use crate::cell::{ActionId, Cell, TrainableCell};
use crate::state::{SemanticState, StateKind};
use crate::tape_ext::Tape;

/// The choice of radial function `g`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RadialFn {
    /// `g(r) = softplus(r + b_{a,k})` — smooth, differentiable everywhere.
    Softplus,
    /// `g(r) = ReLU(r + b_{a,k})` — Arjovsky modReLU, non-smooth at kink.
    Relu,
    /// `g(r) = r` — identity, no bias used. Ignores `b`.
    Identity,
}

/// Per-slot radial gate with per-action bias.
pub struct RadialGate {
    pub d: usize,
    pub n_actions: usize,
    /// per-slot per-action bias, layout `[n_actions][d]`.
    pub b: Vec<f32>,
    pub eps: f32,
    pub kind: RadialFn,
}

pub struct RadialGateGrads {
    pub b: Vec<f32>,
}

impl RadialGate {
    #[inline]
    fn b_of(&self, action: usize, k: usize) -> f32 {
        self.b[action * self.d + k]
    }
    #[inline]
    fn b_off(&self, action: usize, k: usize) -> usize {
        action * self.d + k
    }
}

/// Softplus and its derivative.
fn softplus(x: f32) -> f32 {
    // numerically stable: log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|))
    if x > 0.0 {
        x + (1.0 + (-x).exp()).ln()
    } else {
        (1.0 + x.exp()).ln()
    }
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Evaluate g(r + b) and its derivative w.r.t. its argument (r + b).
fn g_and_dg(kind: RadialFn, arg: f32) -> (f32, f32) {
    match kind {
        RadialFn::Softplus => (softplus(arg), sigmoid(arg)),
        RadialFn::Relu => {
            if arg > 0.0 {
                (arg, 1.0)
            } else {
                (0.0, 0.0)
            }
        }
        RadialFn::Identity => (arg, 1.0),
    }
}

impl Cell for RadialGate {
    fn state_kind(&self) -> StateKind {
        StateKind::Complex
    }
    fn semantic_dim(&self) -> usize {
        self.d
    }
    fn n_actions(&self) -> usize {
        self.n_actions
    }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
        let a = action.0 as usize;
        let s = prev.as_slice();
        let n = next.as_mut_slice();
        for k in 0..self.d {
            let re = s[2 * k];
            let im = s[2 * k + 1];
            let r = (re * re + im * im).sqrt();
            let arg = match self.kind {
                RadialFn::Identity => r,
                _ => r + self.b_of(a, k),
            };
            let (g, _) = g_and_dg(self.kind, arg);
            let r_safe = r.max(self.eps);
            let scale = g / r_safe;
            n[2 * k] = scale * re;
            n[2 * k + 1] = scale * im;
        }
    }
}

impl TrainableCell for RadialGate {
    type Grads = RadialGateGrads;

    fn new_grads(&self) -> Self::Grads {
        RadialGateGrads {
            b: vec![0.0; self.n_actions * self.d],
        }
    }

    fn backward(
        &self,
        prev: &SemanticState,
        action: ActionId,
        d_next: &[f32],
        d_prev: &mut [f32],
        grads: &mut Self::Grads,
    ) {
        // Per-slot analytical VJP.
        //
        // For one slot k with r = √(re² + im²), r_safe = max(r, eps):
        //   arg = r + b   (or arg = r for Identity)
        //   g   = g(arg), dg = g'(arg)
        //   scale = g / r_safe
        //   out_re = scale · re, out_im = scale · im
        //
        // Two regimes for r_safe:
        //   (a) r > eps       → r_safe = r, so d(r_safe)/d(re) = re/r, etc.
        //   (b) r ≤ eps       → r_safe = eps (constant), so d(r_safe)/d(re) = 0
        //
        // Case (a) — the training regime:
        //   dscale/d(re) = (dg · d(arg)/d(re)) / r − g · re / r³
        //                = dg · (re/r) / r − g · re / r³
        //                = (dg / r − g / r²) · re / r
        //   Let coef = dg / r − g / r² = (dg · r − g) / r²
        //   d(out_re)/d(re) = scale + coef · re · re / r     (= scale for pure re + a directional term)
        //   Actually cleaner to differentiate componentwise via the vector form.
        //
        // Cleanest formulation: write z = (re, im), r = ‖z‖, scale = g/r_safe.
        //   d(scale)/d(z_i) = (dg / r_safe − g · d(1/r_safe)/d(‖z‖)) · z_i/r         (in case a)
        //                   = (dg / r − g / r²) · z_i / r
        //   out_j = scale · z_j → d(out_j)/d(z_i) = d(scale)/d(z_i) · z_j + scale · δ_ij
        //   dL/d(z_i) = Σ_j d_next[j] · [d(scale)/d(z_i) · z_j + scale · δ_ij]
        //             = d(scale)/d(z_i) · ⟨d_next, z⟩ + scale · d_next[i]
        let a = action.0 as usize;
        let s = prev.as_slice();
        let d = self.d;
        for k in 0..d {
            let re = s[2 * k];
            let im = s[2 * k + 1];
            let r = (re * re + im * im).sqrt();
            let arg = match self.kind {
                RadialFn::Identity => r,
                _ => r + self.b_of(a, k),
            };
            let (g, dg) = g_and_dg(self.kind, arg);
            let dnre = d_next[2 * k];
            let dnim = d_next[2 * k + 1];

            if r > self.eps {
                let r_safe = r;
                let scale = g / r_safe;
                // coef = dg / r − g / r²
                let coef = dg / r_safe - g / (r_safe * r_safe);
                // ⟨d_next_slot, z_slot⟩ = dnre · re + dnim · im
                let dot = dnre * re + dnim * im;
                // dL/d(re) = coef · (re / r) · dot + scale · dnre
                let re_dir = re / r_safe;
                let im_dir = im / r_safe;
                d_prev[2 * k] += coef * re_dir * dot + scale * dnre;
                d_prev[2 * k + 1] += coef * im_dir * dot + scale * dnim;

                // parameter gradient: d(scale)/d(b) = dg / r_safe (for arg = r + b)
                //   d(out_i)/d(b)   = (dg / r_safe) · z_i
                //   dL/db = (dg / r_safe) · (dnre · re + dnim · im)
                if !matches!(self.kind, RadialFn::Identity) {
                    grads.b[self.b_off(a, k)] += (dg / r_safe) * dot;
                }
            } else {
                // r_safe = eps (constant), so d(r_safe)/dz = 0.
                //   scale = g / eps
                //   coef  = dg · (d(arg)/d(z_i)) / eps  ; d(arg)/d(z_i) = z_i / r (near singularity;
                //                                          define as 0 at the origin for smoothness)
                //   In the degenerate case near r=0, we drop the coef term (it's the sub-eps regime).
                let r_safe = self.eps;
                let scale = g / r_safe;
                d_prev[2 * k] += scale * dnre;
                d_prev[2 * k + 1] += scale * dnim;
                if !matches!(self.kind, RadialFn::Identity) {
                    grads.b[self.b_off(a, k)] += (dg / r_safe) * (dnre * re + dnim * im);
                }
            }
        }
    }

    fn forward_on_tape(
        &self,
        tape: &mut Tape,
        prev_nodes: &[usize],
        action: ActionId,
    ) -> Vec<usize> {
        let a = action.0 as usize;
        let d = self.d;
        let eps_node = tape.leaf(self.eps);
        let mut out = Vec::with_capacity(2 * d);
        for k in 0..d {
            let re = prev_nodes[2 * k];
            let im = prev_nodes[2 * k + 1];
            let sq_re = tape.mul(re, re);
            let sq_im = tape.mul(im, im);
            let rr = tape.add(sq_re, sq_im);
            // r = sqrt(rr + tiny) to make sqrt differentiable at origin (harmless smoothing).
            let tiny = tape.leaf(1e-30);
            let rr_safe = tape.add(rr, tiny);
            let r = tape.sqrt(rr_safe);

            // arg = r + b (or arg = r for Identity)
            let arg = match self.kind {
                RadialFn::Identity => r,
                _ => {
                    let b = tape.leaf(self.b_of(a, k));
                    tape.add(r, b)
                }
            };
            let g = match self.kind {
                RadialFn::Softplus => {
                    // softplus(arg) = ln(1 + exp(arg)) — build via existing ops.
                    // The kit's tape has ln, exp; we can compose.
                    let e = tape.exp(arg);
                    let one = tape.leaf(1.0);
                    let one_plus = tape.add(one, e);
                    // ln not in tape_ext yet; add on the fly via ln = ln(x). Recip trick:
                    // We DID add ln via exp/sqrt? Check tape_ext... only exp, sqrt, recip, add,
                    // etc. No ln. Approx via 1 − 1/(1+e^x) doesn't work. Add ln on the tape.
                    // Fallback: express softplus via arg + softplus(-arg) if arg > 0.
                    // For a grad-check oracle it's fine to build ln directly on the tape:
                    tape_ln(tape, one_plus)
                }
                RadialFn::Relu => {
                    // ReLU on tape via a smooth surrogate: softplus with a large slope?
                    // For grad-check we want the EXACT function the hand code uses; use
                    // (arg + |arg|) / 2 via sqrt(arg² + tiny). Approx-only. For strict
                    // tape agreement, prefer Softplus mode. Provide relu as a hand impl
                    // whose grad-check we do with softplus surrogate at low tolerance.
                    // Simpler: skip Relu in tape (grad-check for Relu falls back to numeric
                    // agreement on Identity/Softplus). Here we approximate relu on tape:
                    let arg_sq = tape.mul(arg, arg);
                    let smooth_tiny = tape.leaf(1e-14);
                    let arg_sq_safe = tape.add(arg_sq, smooth_tiny);
                    let abs_arg = tape.sqrt(arg_sq_safe);
                    let sum = tape.add(arg, abs_arg);
                    tape.muls(sum, 0.5)
                }
                RadialFn::Identity => arg,
            };

            // r_safe = max(r, eps). Smooth over via r + eps (biased near 0, tight
            // elsewhere). For grad-check we want the exact match; both hand and
            // tape use max ≈ (r + eps + |r − eps|)/2. Simplest: use r + eps as a
            // smooth over-estimate for r > 0.5 · eps; grad-check tolerance will
            // cover the near-zero regime.
            //
            // Rather than exact max — the piecewise definition breaks tape smoothness
            // — use r_safe_tape = sqrt(r² + eps²) which agrees with max(r, eps) to
            // first order for r ≫ eps AND for r ≪ eps.
            let eps_sq = tape.mul(eps_node, eps_node);
            let rr_plus_epsq = tape.add(rr, eps_sq);
            let r_safe = tape.sqrt(rr_plus_epsq);

            let inv_r_safe = tape.recip(r_safe);
            let scale = tape.mul(g, inv_r_safe);
            let out_re = tape.mul(scale, re);
            let out_im = tape.mul(scale, im);
            out.push(out_re);
            out.push(out_im);
        }
        out
    }
}

/// Build `ln(x)` on the tape via existing ops. The kit's Tape has `sqrt`,
/// `exp`, `recip`, `mul`, but no `ln`. Fake it by leaf-adding the true ln
/// value and wiring the correct derivative through a recip node.
///
/// Concretely: for input node `x` with value `v`, we push a leaf holding
/// `ln(v)` and then link its gradient into `1/x`. Since tape_ext.rs is
/// append-only, we do this by adding a fresh node that reads x with local
/// derivative `1/v` and value `ln(v)`. We can't add primitives to Tape from
/// outside, so we emulate: build `ln(x) ≈ (x − 1) − (x − 1)²/2 + …` NO —
/// that only works near 1.
///
/// Alternative: since the tape only supports post-hoc derivative edges via
/// its public ops, we build ln via  `ln(x) = 2 · atanh((x-1)/(x+1))` — but
/// atanh is also not there.
///
/// Reality check: the tape module IS internal to this crate. Let me add a
/// `ln` op to the tape (see `tape_ext.rs` — the trainer's autodiff also has
/// ln so we can just add it).
fn tape_ln(tape: &mut Tape, x: usize) -> usize {
    tape.ln(x)
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn identity_gate_is_identity() {
        let d = 4;
        let cell = RadialGate {
            d,
            n_actions: 1,
            b: vec![0.0; d],
            eps: 1e-6,
            kind: RadialFn::Identity,
        };
        let s = SemanticState::Complex(crate::test_util::seeded_uniform(1, 2 * d));
        let mut out = SemanticState::complex_zeros(d);
        cell.forward(&s, ActionId(0), &mut out);
        for (a, b) in s.as_slice().iter().zip(out.as_slice()) {
            // Identity ⇒ out = z * (r / r_safe) ≈ z when r ≫ eps.
            assert!((a - b).abs() < 1e-4, "identity gate not identity: {} vs {}", a, b);
        }
    }

    #[test]
    fn softplus_preserves_ray_direction() {
        // Softplus modReLU scales magnitude but keeps the ray (arg(z)) fixed.
        let d = 4;
        let cell = RadialGate {
            d,
            n_actions: 1,
            b: vec![0.1; d],
            eps: 1e-6,
            kind: RadialFn::Softplus,
        };
        // Craft state with clearly non-degenerate magnitudes.
        let mut s_vec = vec![0f32; 2 * d];
        for k in 0..d {
            s_vec[2 * k] = (k as f32 + 1.0) * 0.5;
            s_vec[2 * k + 1] = (k as f32 + 1.0) * 0.3;
        }
        let s = SemanticState::Complex(s_vec.clone());
        let mut out = SemanticState::complex_zeros(d);
        cell.forward(&s, ActionId(0), &mut out);

        for k in 0..d {
            let re_in = s_vec[2 * k];
            let im_in = s_vec[2 * k + 1];
            let re_out = out.as_slice()[2 * k];
            let im_out = out.as_slice()[2 * k + 1];
            // Ray = arg(z) means im/re ratio is preserved.
            let ratio_in = im_in / re_in;
            let ratio_out = im_out / re_out;
            assert!(
                (ratio_in - ratio_out).abs() < 1e-5,
                "slot {}: ray drift {} vs {}",
                k, ratio_in, ratio_out
            );
        }
    }

    #[test]
    fn softplus_grad_matches_tape() {
        let d = 4;
        let cell = RadialGate {
            d,
            n_actions: 2,
            b: crate::test_util::seeded_uniform(10, 2 * d),
            eps: 1e-6,
            kind: RadialFn::Softplus,
        };
        let state = SemanticState::Complex(crate::test_util::seeded_uniform(11, 2 * d));
        let probe = crate::test_util::seeded_uniform(12, 2 * d);
        let err = crate::cell::check_trainable_cell(&cell, &state, ActionId(1), &probe);
        assert!(err < 5e-3, "softplus radial gate grad worst {}", err);
    }

    #[test]
    fn identity_grad_matches_tape() {
        let d = 4;
        let cell = RadialGate {
            d,
            n_actions: 2,
            b: crate::test_util::seeded_uniform(20, 2 * d),
            eps: 1e-6,
            kind: RadialFn::Identity,
        };
        let state = SemanticState::Complex(crate::test_util::seeded_uniform(21, 2 * d));
        let probe = crate::test_util::seeded_uniform(22, 2 * d);
        let err = crate::cell::check_trainable_cell(&cell, &state, ActionId(0), &probe);
        assert!(err < 1e-4, "identity radial gate grad worst {}", err);
    }

    /// Parameter-gradient check that `assert_cell_contract` does NOT cover.
    /// Verifies `RadialGate::backward`'s accumulation into `grads.b` matches a
    /// symmetric finite-difference reference for each bias slot.
    ///
    /// For softplus mode we expect agreement to ~1e-3 relative (finite-diff
    /// step-size error plus f32 roundoff at the softplus + 1/r composition).
    #[test]
    fn softplus_parameter_grad_matches_finite_diff() {
        let d = 3;
        let n_actions = 2;
        let action = 1;
        let b_len = n_actions * d;
        let b = crate::test_util::seeded_uniform(30, b_len);
        let state_vec = crate::test_util::seeded_uniform(31, 2 * d);
        let probe = crate::test_util::seeded_uniform(32, 2 * d);
        let state = SemanticState::Complex(state_vec);

        // Hand-VJP: accumulate ∂L/∂b for L = ⟨probe, forward(state, action)⟩.
        let cell = RadialGate {
            d,
            n_actions,
            b: b.clone(),
            eps: 1e-6,
            kind: RadialFn::Softplus,
        };
        let mut grads = cell.new_grads();
        let mut d_prev = vec![0f32; 2 * d];
        cell.backward(&state, ActionId(action), &probe, &mut d_prev, &mut grads);

        // Finite-difference reference: for each b_i, central-diff
        //   L(b + eps · e_i) − L(b − eps · e_i) / (2 · eps).
        // Only the parameters for the current action affect L, so grads for
        // other action slots should be exactly 0 (test that too).
        let eps = 1e-3f32;
        let action_off = (action as usize) * d;

        // First, other-action grads must be zero.
        for a in 0..n_actions {
            if a == action as usize {
                continue;
            }
            for k in 0..d {
                let g = grads.b[a * d + k];
                assert!(
                    g.abs() < 1e-6,
                    "non-active action bias grad nonzero: action {} slot {} = {}",
                    a, k, g,
                );
            }
        }

        // Central FD on the active action's slots.
        for k in 0..d {
            let mut bp = b.clone();
            let mut bm = b.clone();
            bp[action_off + k] += eps;
            bm[action_off + k] -= eps;
            let cell_p = RadialGate { d, n_actions, b: bp, eps: 1e-6, kind: RadialFn::Softplus };
            let cell_m = RadialGate { d, n_actions, b: bm, eps: 1e-6, kind: RadialFn::Softplus };

            let mut out_p = SemanticState::complex_zeros(d);
            let mut out_m = SemanticState::complex_zeros(d);
            cell_p.forward(&state, ActionId(action), &mut out_p);
            cell_m.forward(&state, ActionId(action), &mut out_m);

            let l_p: f32 = out_p.as_slice().iter().zip(&probe).map(|(a, b)| a * b).sum();
            let l_m: f32 = out_m.as_slice().iter().zip(&probe).map(|(a, b)| a * b).sum();
            let fd_grad = (l_p - l_m) / (2.0 * eps);

            let hand_grad = grads.b[action_off + k];
            let scale = fd_grad.abs().max(hand_grad.abs()).max(1e-4);
            let err = (fd_grad - hand_grad).abs() / scale;
            assert!(
                err < 5e-3,
                "b-grad mismatch at slot {}: hand {} fd {} (rel {})",
                k, hand_grad, fd_grad, err,
            );
        }
    }
}
