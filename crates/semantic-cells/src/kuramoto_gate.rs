//! Kuramoto-style phase coupling: magnitude-respecting, nonlinear,
//! multilinear-in-the-lift, cross-slot phase interaction.
//!
//! ## Motivation
//!
//! The [`crate::radial_gate::RadialGate`] softplus modReLU has a compositional
//! defect: at depth, `‖∂L/∂s_0‖ / ‖probe‖` grows super-exponentially (see
//! `SCIENCE_results.md`, Experiment 1). Composition of unitary + softplus
//! modReLU is NOT gradient-stable through depth. The problem is that
//! `softplus(|z| + b) / |z| > 1` in the small-|z| regime, so the magnitude
//! scale factor compounds.
//!
//! `KuramotoGate` fixes this by construction:
//!
//! - **Nonlinear** — coupling term is `sin(p_j − p_k)`, genuinely nonlinear
//!   in each pair of arguments.
//! - **Magnitude-respecting** — each output slot's magnitude equals the
//!   input's magnitude exactly (only phase rotates, and `|exp(iθ)| = 1`).
//! - **Multilinear** in the lifted representation — `sin(p_j − p_k) =
//!   sin(p_j) cos(p_k) − cos(p_j) sin(p_k)` is bilinear in the (cos, sin)
//!   embedding. All computations stay polynomial in the lift.
//! - **Cross-slot interaction** — coupling matrix `W` mixes slots.
//! - **Physically principled** — this is exactly one Euler step of the
//!   Kuramoto model of coupled oscillators, one of the most-studied
//!   nonlinear dynamical systems in physics.
//!
//! ## Definition
//!
//! Per action `a`, parameters:
//!
//! - `omega_a ∈ ℝ^d`  — natural frequency per slot
//! - `W_a ∈ ℝ^{d × d}` — coupling matrix
//! - `log_eta_a ∈ ℝ`  — log step size (unconstrained; `eta = exp(log_eta)` is
//!   the actual step, guaranteed positive; log-scale reparam ensures
//!   scale-sensitive hyperparam has unit-scale gradient dynamics)
//!
//! Update:
//!
//!   `Δp_k = eta_a · [omega_a[k] + Σ_j W_a[k, j] · sin(p_j − p_k)]`
//!   `z_k' = z_k · exp(i · Δp_k)`
//!
//! In cartesian (no atan2 needed):
//!
//!   `sin(p_j − p_k) = (im_j · re_k − re_j · im_k) / (r_j · r_k)`
//!   `cos(p_j − p_k) = (re_j · re_k + im_j · im_k) / (r_j · r_k)`
//!
//! We eps-guard `r_j` and `r_k` in the denominators so the origin doesn't
//! blow up. As in `RadialGate`, near-origin states get a graceful degrade
//! rather than a nan.
//!
//! `|z_k'| = |z_k · exp(i Δp)| = |z_k|` **exactly** — this is the key
//! algebraic identity that makes the theorem work in Rust f32 the same
//! way it works on paper.

use crate::cell::{ActionId, Cell, TrainableCell};
use crate::state::{SemanticState, StateKind};
use crate::tape_ext::Tape;

/// Coupled-oscillator phase gate. One bank of parameters per action.
pub struct KuramotoGate {
    pub d: usize,
    pub n_actions: usize,
    /// Natural frequency per slot per action, `[n_actions][d]` row-major.
    pub omega: Vec<f32>,
    /// Coupling matrix per action, `[n_actions][d][d]` row-major.
    pub w: Vec<f32>,
    /// Log step size per action, length `n_actions`. Actual eta = exp(log_eta).
    /// Log-scale storage keeps positivity by construction and makes gradient
    /// dynamics scale-invariant (multiplying eta by 2× is a unit shift in log).
    pub log_eta: Vec<f32>,
    /// Denominator floor for `r_j · r_k` to prevent divide-by-zero at origin.
    pub eps: f32,
}

pub struct KuramotoGateGrads {
    pub omega: Vec<f32>,
    pub w: Vec<f32>,
    pub log_eta: Vec<f32>,
}

impl KuramotoGate {
    #[inline]
    fn omega_of(&self, action: usize) -> &[f32] {
        &self.omega[action * self.d..(action + 1) * self.d]
    }
    #[inline]
    fn w_of(&self, action: usize) -> &[f32] {
        &self.w[action * self.d * self.d..(action + 1) * self.d * self.d]
    }

    /// Zero-coupling initializer (baseline). log_eta = 0 → eta = 1.
    pub fn zero(d: usize, n_actions: usize) -> Self {
        Self {
            d,
            n_actions,
            omega: vec![0.0; d * n_actions],
            w: vec![0.0; d * d * n_actions],
            log_eta: vec![0.0; n_actions],
            eps: 1e-6,
        }
    }

    /// Compute eta = exp(log_eta) for a given action.
    #[inline]
    pub fn eta_of(&self, action: usize) -> f32 {
        self.log_eta[action].exp()
    }
}

impl Cell for KuramotoGate {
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
        let d = self.d;
        let omega = self.omega_of(a);
        let w = self.w_of(a);
        let eta = self.eta_of(a);

        // Precompute magnitudes.
        let mut r = vec![0f32; d];
        for k in 0..d {
            let re = s[2 * k];
            let im = s[2 * k + 1];
            r[k] = (re * re + im * im).sqrt();
        }

        // For each slot, compute Δp_k, then multiply z_k by exp(i · Δp_k).
        for k in 0..d {
            let mut coupling = 0f32;
            for j in 0..d {
                // sin(p_j - p_k) = (im_j · re_k - re_j · im_k) / (r_j · r_k)
                let num = s[2 * j + 1] * s[2 * k] - s[2 * j] * s[2 * k + 1];
                let denom = (r[j] * r[k]).max(self.eps);
                let sin_diff = num / denom;
                coupling += w[k * d + j] * sin_diff;
            }
            let delta_p = eta * (omega[k] + coupling);
            let cos_d = delta_p.cos();
            let sin_d = delta_p.sin();
            let re_in = s[2 * k];
            let im_in = s[2 * k + 1];
            // z_k' = z_k * (cos_d + i sin_d) = (re · cos_d − im · sin_d, re · sin_d + im · cos_d)
            n[2 * k] = re_in * cos_d - im_in * sin_d;
            n[2 * k + 1] = re_in * sin_d + im_in * cos_d;
        }
    }
}

impl TrainableCell for KuramotoGate {
    type Grads = KuramotoGateGrads;

    fn new_grads(&self) -> Self::Grads {
        KuramotoGateGrads {
            omega: vec![0.0; self.omega.len()],
            w: vec![0.0; self.w.len()],
            log_eta: vec![0.0; self.log_eta.len()],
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
        // Backward via tape mirror. Chosen for clarity — the forward has
        // enough moving parts (r's, sin_diffs, eta·(omega+coupling), exp
        // multiplication) that hand-VJP is tedious. Cost is a few thousand
        // tape ops per backward at typical d ≤ 32.
        let a = action.0 as usize;
        let d = self.d;
        let mut tape = Tape::new();

        // Materialize prev and parameters as leaves.
        // eta is log-space in storage; on the tape we leaf log_eta and take
        // eta = exp(log_eta) so the grad w.r.t. log_eta chains automatically.
        let s_nodes: Vec<usize> = prev.as_slice().iter().map(|&x| tape.leaf(x)).collect();
        let omega_nodes: Vec<usize> = self.omega_of(a).iter().map(|&x| tape.leaf(x)).collect();
        let w_nodes: Vec<usize> = self.w_of(a).iter().map(|&x| tape.leaf(x)).collect();
        let log_eta_node = tape.leaf(self.log_eta[a]);
        let eta_node = tape.exp(log_eta_node);
        let out_nodes = self.forward_on_tape_body(&mut tape, &s_nodes, &omega_nodes, &w_nodes, eta_node);

        // L = Σ d_next[i] · out[i]
        let mut l = tape.leaf(0.0);
        for i in 0..(2 * d) {
            let p = tape.leaf(d_next[i]);
            let po = tape.mul(p, out_nodes[i]);
            l = tape.add(l, po);
        }
        let g = tape.backward(l);

        for i in 0..(2 * d) {
            d_prev[i] += g[s_nodes[i]];
        }
        let omega_off = a * d;
        for k in 0..d {
            grads.omega[omega_off + k] += g[omega_nodes[k]];
        }
        let w_off = a * d * d;
        for i in 0..(d * d) {
            grads.w[w_off + i] += g[w_nodes[i]];
        }
        grads.log_eta[a] += g[log_eta_node];
    }

    fn forward_on_tape(
        &self,
        tape: &mut Tape,
        prev_nodes: &[usize],
        action: ActionId,
    ) -> Vec<usize> {
        let a = action.0 as usize;
        let omega_nodes: Vec<usize> = self.omega_of(a).iter().map(|&x| tape.leaf(x)).collect();
        let w_nodes: Vec<usize> = self.w_of(a).iter().map(|&x| tape.leaf(x)).collect();
        let log_eta_node = tape.leaf(self.log_eta[a]);
        let eta_node = tape.exp(log_eta_node);
        self.forward_on_tape_body(tape, prev_nodes, &omega_nodes, &w_nodes, eta_node)
    }
}

impl KuramotoGate {
    /// Shared tape-forward implementation. Takes already-lifted parameter
    /// nodes so `backward` and `forward_on_tape` can share the body.
    fn forward_on_tape_body(
        &self,
        tape: &mut Tape,
        s_nodes: &[usize],
        omega_nodes: &[usize],
        w_nodes: &[usize],
        eta_node: usize,
    ) -> Vec<usize> {
        let d = self.d;
        // Compute r_k = sqrt(re² + im² + tiny) per slot (with tiny for
        // sqrt-at-origin differentiability).
        let tiny = tape.leaf(1e-30);
        let mut r_nodes = Vec::with_capacity(d);
        for k in 0..d {
            let re = s_nodes[2 * k];
            let im = s_nodes[2 * k + 1];
            let re_sq = tape.mul(re, re);
            let im_sq = tape.mul(im, im);
            let sum = tape.add(re_sq, im_sq);
            let sum_safe = tape.add(sum, tiny);
            r_nodes.push(tape.sqrt(sum_safe));
        }

        // eps threshold for the sin denominator: use r_safe_kj = sqrt(r_j² · r_k² + eps²)
        // as a smooth over-estimate of max(r_j · r_k, eps). Matches the same discipline
        // as PhaseAttention.
        let eps_node = tape.leaf(self.eps);
        let eps_sq = tape.mul(eps_node, eps_node);

        // Δp_k = eta · (omega_k + Σ_j w[k,j] · sin(p_j − p_k))
        let mut delta_p_nodes = Vec::with_capacity(d);
        for k in 0..d {
            let mut coupling = tape.leaf(0.0);
            for j in 0..d {
                // sin(p_j - p_k) = (im_j re_k - re_j im_k) / (r_j r_k)
                let re_j = s_nodes[2 * j];
                let im_j = s_nodes[2 * j + 1];
                let re_k = s_nodes[2 * k];
                let im_k = s_nodes[2 * k + 1];
                let num1 = tape.mul(im_j, re_k);
                let num2 = tape.mul(re_j, im_k);
                let num = tape.sub(num1, num2);
                let rjrk = tape.mul(r_nodes[j], r_nodes[k]);
                let rjrk_sq = tape.mul(rjrk, rjrk);
                let rjrk_sq_safe = tape.add(rjrk_sq, eps_sq);
                let denom_safe = tape.sqrt(rjrk_sq_safe);
                let inv_denom = tape.recip(denom_safe);
                let sin_diff = tape.mul(num, inv_denom);

                let w_jk = w_nodes[k * d + j];
                let term = tape.mul(w_jk, sin_diff);
                coupling = tape.add(coupling, term);
            }
            let inner = tape.add(omega_nodes[k], coupling);
            let delta_p = tape.mul(eta_node, inner);
            delta_p_nodes.push(delta_p);
        }

        // z_k' = z_k · exp(i · Δp_k) via (cos, sin) computed on the tape:
        //   cos(Δp) via Euler-lite? Tape has exp but not cos/sin natively.
        // Compute cos and sin via a small Taylor series would be lossy.
        // Alternative: cos(x) = (exp(ix) + exp(-ix)) / 2, and exp(ix) = cos(x) + i sin(x).
        // Doesn't work without imaginary tape.
        // Simple approach: add `cos` and `sin` primitives to Tape (they're
        // exactly the same shape as exp — value + local derivative).
        //
        // Below we call tape.cos and tape.sin which we added to tape_ext.rs
        // in the same delivery as this file.
        let mut out = Vec::with_capacity(2 * d);
        for k in 0..d {
            let dp = delta_p_nodes[k];
            let c = tape.cos(dp);
            let s = tape.sin(dp);
            let re = s_nodes[2 * k];
            let im = s_nodes[2 * k + 1];
            // Real: re · c − im · s
            let re_c = tape.mul(re, c);
            let im_s = tape.mul(im, s);
            let out_re = tape.sub(re_c, im_s);
            // Imag: re · s + im · c
            let re_s = tape.mul(re, s);
            let im_c = tape.mul(im, c);
            let out_im = tape.add(re_s, im_c);
            out.push(out_re);
            out.push(out_im);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::seeded_uniform;

    #[test]
    fn zero_coupling_is_identity() {
        let d = 4;
        let cell = KuramotoGate::zero(d, 1);
        let s = SemanticState::Complex(seeded_uniform(1, 2 * d));
        let mut out = SemanticState::complex_zeros(d);
        cell.forward(&s, ActionId(0), &mut out);
        for (a, b) in s.as_slice().iter().zip(out.as_slice()) {
            assert!(
                (a - b).abs() < 1e-6,
                "zero coupling should be identity: {} vs {}",
                a, b,
            );
        }
    }

    #[test]
    fn preserves_per_slot_magnitude() {
        // The whole point: |z_k'| = |z_k| exactly for each slot.
        let d = 4;
        let cell = KuramotoGate {
            d,
            n_actions: 1,
            omega: seeded_uniform(2, d),
            w: seeded_uniform(3, d * d),
            log_eta: vec![0.5_f32.ln()],
            eps: 1e-6,
        };
        let s = SemanticState::Complex(seeded_uniform(4, 2 * d));
        let mut out = SemanticState::complex_zeros(d);
        cell.forward(&s, ActionId(0), &mut out);
        for k in 0..d {
            let mag_in = (s.as_slice()[2 * k].powi(2) + s.as_slice()[2 * k + 1].powi(2)).sqrt();
            let mag_out = (out.as_slice()[2 * k].powi(2) + out.as_slice()[2 * k + 1].powi(2)).sqrt();
            let rel = (mag_in - mag_out).abs() / mag_in.max(1e-8);
            assert!(
                rel < 1e-5,
                "slot {} magnitude drift: rel {} (in {} out {})",
                k, rel, mag_in, mag_out,
            );
        }
    }

    #[test]
    fn preserves_total_norm() {
        // Sum of per-slot magnitudes preserved ⇒ total ‖s‖ preserved too.
        let d = 5;
        let cell = KuramotoGate {
            d,
            n_actions: 1,
            omega: seeded_uniform(10, d),
            w: seeded_uniform(11, d * d),
            log_eta: vec![0.3_f32.ln()],
            eps: 1e-6,
        };
        let s = SemanticState::Complex(seeded_uniform(12, 2 * d));
        let mut out = SemanticState::complex_zeros(d);
        cell.forward(&s, ActionId(0), &mut out);
        let n_in = s.norm();
        let n_out = out.norm();
        assert!(
            (n_in - n_out).abs() < 1e-4,
            "norm drift: {} → {}",
            n_in, n_out,
        );
    }

    #[test]
    fn nonzero_coupling_actually_rotates() {
        // A sanity check that we're not accidentally computing identity.
        let d = 3;
        let cell = KuramotoGate {
            d,
            n_actions: 1,
            omega: vec![0.0; d],
            w: seeded_uniform(20, d * d), // nonzero coupling
            log_eta: vec![1.0_f32.ln()],
            eps: 1e-6,
        };
        let s = SemanticState::Complex(seeded_uniform(21, 2 * d));
        let mut out = SemanticState::complex_zeros(d);
        cell.forward(&s, ActionId(0), &mut out);
        let mut diff = 0f32;
        for (a, b) in s.as_slice().iter().zip(out.as_slice()) {
            diff += (a - b).powi(2);
        }
        assert!(diff.sqrt() > 1e-3, "expected nonzero rotation, got {}", diff.sqrt());
    }

    #[test]
    fn grad_matches_tape_oracle() {
        let d = 3;
        let cell = KuramotoGate {
            d,
            n_actions: 2,
            omega: seeded_uniform(30, 2 * d),
            w: seeded_uniform(31, 2 * d * d),
            log_eta: vec![0.4_f32.ln(), 0.6_f32.ln()],
            eps: 1e-6,
        };
        let state = SemanticState::Complex(seeded_uniform(32, 2 * d));
        let probe = seeded_uniform(33, 2 * d);
        let err = crate::cell::check_trainable_cell(&cell, &state, ActionId(1), &probe);
        assert!(err < 5e-3, "KuramotoGate grad worst {}", err);
    }

    #[test]
    fn norm_preservation_through_depth_128() {
        // The load-bearing property: composition through depth 128 keeps
        // ‖s‖ within tight relative tolerance. This is what RadialGate
        // Softplus fails; KuramotoGate should pass.
        let d = 6;
        let cell = KuramotoGate {
            d,
            n_actions: 4,
            omega: seeded_uniform(40, 4 * d),
            w: seeded_uniform(41, 4 * d * d),
            log_eta: vec![0.2_f32.ln(); 4],
            eps: 1e-6,
        };
        let init = SemanticState::Complex(seeded_uniform(42, 2 * d));
        let n_in = init.norm();

        let mut s = init.clone();
        let mut buf = SemanticState::complex_zeros(d);
        for t in 0..128 {
            let a = ActionId((t % 4) as u32);
            cell.forward(&s, a, &mut buf);
            std::mem::swap(&mut s, &mut buf);
        }
        let n_out = s.norm();
        let rel = (n_in - n_out).abs() / n_in.max(1e-8);
        assert!(
            rel < 5e-3,
            "KuramotoGate depth-128 norm drift: rel {} (in {} out {})",
            rel, n_in, n_out,
        );
    }

    #[test]
    fn contract_battery_passes() {
        use crate::cell_contract::{assert_cell_contract, CellContractOpts};
        assert_cell_contract(
            |seed| KuramotoGate {
                d: 4,
                n_actions: 2,
                omega: seeded_uniform(seed, 2 * 4),
                w: seeded_uniform(1000 + seed, 2 * 4 * 4),
                log_eta: vec![0.2_f32.ln(), 0.3_f32.ln()],
                eps: 1e-6,
            },
            &CellContractOpts {
                actions: Some(2),
                ..CellContractOpts::unitary()
            },
        );
    }
}
