//! Complex unit-rotation cells.
//!
//! This is the femto Experiment 1's `complex_rotation` variant and Experiment 2's
//! phase cell: state is a complex vector, and each action applies a per-pair unitary
//! rotation. Every action's rotation is unitary by construction, so gradient norm is
//! preserved exactly at any depth (femto Exp 1 shows median = 1.000 with zero seed
//! variance through T=256).
//!
//! Complex state is stored as interleaved (re, im) pairs — `SemanticState::Complex(v)`
//! with `v.len() = 2 * complex_dim`. A rotation by angle θ_k on the k-th complex slot:
//!   (re_k, im_k) := (cos θ_k · re_k - sin θ_k · im_k,
//!                    sin θ_k · re_k + cos θ_k · im_k)
//!
//! When the angles are learnable (femto Exp 2 phase cell), one θ_k per (action, slot).

use crate::cell::{ActionId, Cell, TrainableCell};
use crate::state::{SemanticState, StateKind};
use crate::tape_ext::{rotate_by_theta, Tape};

/// Per-slot unit rotations: `s'_k = s_k * exp(i θ_{a,k})` where s_k is the k-th complex slot.
/// Preserves both magnitude and per-slot separability. Native cyclic-group representation:
/// stacking rotations composes them additively in angle space.
pub struct ComplexRotation {
    /// number of complex slots (real storage is 2*d)
    pub d: usize,
    pub n_actions: usize,
    /// angles: theta[a * d + k]
    pub theta: Vec<f32>,
}

pub struct ComplexRotationGrads {
    pub theta: Vec<f32>,
}

impl ComplexRotation {
    pub fn theta_of(&self, a: usize) -> &[f32] {
        &self.theta[a * self.d..(a + 1) * self.d]
    }
}

impl Cell for ComplexRotation {
    fn state_kind(&self) -> StateKind { StateKind::Complex }

    fn semantic_dim(&self) -> usize { self.d }

    fn n_actions(&self) -> usize { self.n_actions }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
            let s = prev.as_slice();     // len 2d
            let n = next.as_mut_slice(); // len 2d
            let theta = self.theta_of(action.0 as usize);
            for k in 0..self.d {
                let re = s[2 * k];
                let im = s[2 * k + 1];
                let c = theta[k].cos();
                let sn = theta[k].sin();
                n[2 * k]     = c * re - sn * im;
                n[2 * k + 1] = sn * re + c * im;
            }
        }
}

impl TrainableCell for ComplexRotation {
    type Grads = ComplexRotationGrads;

    fn backward(
            &self,
            prev: &SemanticState,
            action: ActionId,
            d_next: &[f32],
            d_prev: &mut [f32],
            grads: &mut Self::Grads,
        ) {
            let s = prev.as_slice();
            let theta = self.theta_of(action.0 as usize);
            let a_off = action.0 as usize * self.d;
            for k in 0..self.d {
                let re = s[2 * k];
                let im = s[2 * k + 1];
                let c = theta[k].cos();
                let sn = theta[k].sin();
    
                let dre_next = d_next[2 * k];
                let dim_next = d_next[2 * k + 1];
    
                // n_re = c*re - sn*im ; n_im = sn*re + c*im
                //
                // Partials wrt (re, im):
                //   ∂n_re/∂re = c   ; ∂n_re/∂im = -sn
                //   ∂n_im/∂re = sn  ; ∂n_im/∂im = c
                d_prev[2 * k]     += dre_next * c  + dim_next * sn;
                d_prev[2 * k + 1] += dre_next * (-sn) + dim_next * c;
    
                // Partials wrt θ (using dc/dθ = -sn, dsn/dθ = c):
                //   ∂n_re/∂θ = -sn*re - c*im
                //   ∂n_im/∂θ =  c*re - sn*im
                let dnre_dth = -sn * re - c * im;
                let dnim_dth =  c * re - sn * im;
                grads.theta[a_off + k] += dre_next * dnre_dth + dim_next * dnim_dth;
            }
        }

    fn forward_on_tape(
            &self,
            tape: &mut Tape,
            prev_nodes: &[usize],
            action: ActionId,
        ) -> Vec<usize> {
            let theta = self.theta_of(action.0 as usize);
            let mut out = Vec::with_capacity(2 * self.d);
            for k in 0..self.d {
                let th = tape.leaf(theta[k]);
                let (nre, nim) = rotate_by_theta(tape, prev_nodes[2 * k], prev_nodes[2 * k + 1], th);
                out.push(nre);
                out.push(nim);
            }
            out
        }

    fn new_grads(&self) -> Self::Grads {
            ComplexRotationGrads {
                theta: vec![0.0; self.n_actions * self.d],
            }
        }
}


// TODO Stage 2: FullUnitary — apply a unitary d×d complex matrix per action, not a
// diagonal rotation. Requires a unitary parameterization (Cayley, Householder, or
// exp of skew-Hermitian). Diagonal is enough for the femto cyclic task; the full
// version buys you cross-slot mixing that a torus product cannot express.

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn complex_rotation_grad_matches_tape() {
        let d = 4;
        let cell = ComplexRotation {
            d,
            n_actions: 3,
            theta: crate::test_util::seeded_uniform(30, 3 * d),
        };
        // Complex state: 2d reals
        let state = SemanticState::Complex(crate::test_util::seeded_uniform(31, 2 * d));

        let probe: Vec<f32> = (0..2 * d).map(|i| (i as f32) * 0.11 - 0.5).collect();
        let mut d_prev_hand = vec![0.0f32; 2 * d];
        let mut grads = cell.new_grads();
        cell.backward(&state, ActionId(1), &probe, &mut d_prev_hand, &mut grads);

        let mut tape = Tape::new();
        let prev_nodes: Vec<usize> = state.as_slice().iter().map(|&v| tape.leaf(v)).collect();
        let out_nodes = cell.forward_on_tape(&mut tape, &prev_nodes, ActionId(1));

        let mut l = tape.leaf(0.0);
        for i in 0..2 * d {
            let p = tape.leaf(probe[i]);
            let po = tape.mul(p, out_nodes[i]);
            l = tape.add(l, po);
        }
        let g = tape.backward(l);

        let mut worst = 0.0f32;
        for i in 0..2 * d {
            let a = d_prev_hand[i];
            let b = g[prev_nodes[i]];
            let scale = a.abs().max(b.abs());
            let e = if scale > 1e-3 { (a - b).abs() / scale } else { (a - b).abs() };
            if e > worst { worst = e; }
        }
        assert!(worst < 1e-4, "complex rotation state grad worst: {}", worst);
    }

    #[test]
    fn unitary_preserves_norm() {
        // The whole reason to use complex rotation: ||s_out|| = ||s_in|| exactly.
        let d = 8;
        let cell = ComplexRotation {
            d,
            n_actions: 1,
            theta: (0..d).map(|k| (k as f32) * 0.37).collect(),
        };
        let s_in = SemanticState::Complex(crate::test_util::seeded_uniform(40, 2 * d));
        let mut s_out = SemanticState::complex_zeros(d);
        cell.forward(&s_in, ActionId(0), &mut s_out);
        let norm_in = s_in.norm();
        let norm_out = s_out.norm();
        // Machine epsilon accumulates through rotations, but for a single step this
        // should be very tight.
        assert!((norm_in - norm_out).abs() < 1e-5, "in {} out {}", norm_in, norm_out);
    }

    #[test]
    fn norm_preserved_through_depth_256() {
        // The load-bearing property: at T=256, norm is still preserved to float precision.
        let d = 8;
        let cell = ComplexRotation {
            d,
            n_actions: 4,
            theta: crate::test_util::seeded_uniform(50, 4 * d),
        };
        let init = SemanticState::Complex(crate::test_util::seeded_uniform(51, 2 * d));
        let norm_in = init.norm();

        let mut s = init.clone();
        let mut buf = SemanticState::complex_zeros(d);
        for t in 0..256 {
            let a = ActionId((t % 4) as u32);
            cell.forward(&s, a, &mut buf);
            std::mem::swap(&mut s, &mut buf);
        }
        let norm_out = s.norm();
        // 256 rotations at f32 precision — allow a small relative drift.
        let rel = (norm_in - norm_out).abs() / norm_in.max(1e-8);
        assert!(rel < 1e-4, "norm drift over 256 rotations: rel {} (in {} out {})", rel, norm_in, norm_out);
    }
}
