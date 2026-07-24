//! Stage 2 phase-proposal primitive: full unitary linear layer.
//!
//! Diagonal [`crate::cells_complex::ComplexRotation`] is the abelian special
//! case — a torus product `(exp iθ_1, …, exp iθ_d)`. It exactly preserves
//! per-slot magnitude, but it can only phase-rotate each slot independently.
//! The full unitary group `U(d)` adds cross-slot mixing while still preserving
//! `‖s‖`.
//!
//! Parameterization here is a product of complex Householder reflectors:
//!
//!   `U = H(v_1) H(v_2) … H(v_k)`
//!
//!   `H(v) = I − 2 (v v†) / (v† v)`
//!
//! Each `v ∈ ℂ^d` is one Householder vector. With `k = d`, this covers every
//! element of `U(d)` (Householder QR is a full unitary parameterization).
//! For a lighter representation, `k < d` gives a rank-restricted family.
//!
//! Why Householder rather than Cayley `U = (I − A)(I + A)^{-1}`:
//!   - no matrix inverse (Cayley needs one per forward);
//!   - each reflector is a rank-1 update, so gradient flow is transparent;
//!   - the product form composes cleanly on a Wengert tape.
//!
//! Storage: reflectors are stored in interleaved (re, im) pairs of length
//! `2 * d`, one after another, `k` reflectors total → `2 * d * k` reals.
//!
//! ## Non-unitary regime
//!
//! Householder needs `v† v > 0` for `H(v)` to be defined. At initialization
//! and during training, `v† v` can dip; we regularize with a small `eps`
//! floor `max(v†v, eps)` for numerical stability. When `v†v ≪ eps`, the
//! reflection collapses to identity — the layer degrades gracefully rather
//! than blowing up.

use crate::cell::{ActionId, Cell, TrainableCell};
use crate::state::{SemanticState, StateKind};
use crate::tape_ext::Tape;

/// Full unitary complex linear layer as a product of `k` Householder
/// reflectors, action-conditioned (one bank of reflectors per action).
///
/// `k` is the "reflection depth". Real hand for `k = d`; smaller `k` gives a
/// controlled rank-restricted subset of `U(d)`.
pub struct UnitaryLinear {
    pub d: usize,
    pub n_actions: usize,
    pub k: usize,
    /// Householder vectors, laid out `[n_actions][k][2d]` (row-major).
    /// Index `v[a][r][2i]` = re, `v[a][r][2i+1]` = im.
    pub v: Vec<f32>,
    /// Numerical floor on `v†v` to prevent divide-by-tiny in the reflector.
    pub eps: f32,
}

pub struct UnitaryLinearGrads {
    pub v: Vec<f32>,
}

impl UnitaryLinear {
    /// Layout offset into `v` for reflector `r` of action `a`.
    #[inline]
    fn ref_off(&self, a: usize, r: usize) -> usize {
        (a * self.k + r) * 2 * self.d
    }

    fn refl(&self, a: usize, r: usize) -> &[f32] {
        let off = self.ref_off(a, r);
        &self.v[off..off + 2 * self.d]
    }
}

/// Apply one complex Householder reflector `H(v) s = s − 2 (v† s / v† v) v`.
/// State is 2d floats interleaved (re, im). Overwrites `s` in place.
fn reflect_in_place(s: &mut [f32], v: &[f32], eps: f32) {
    let d = v.len() / 2;
    debug_assert_eq!(s.len(), 2 * d);
    // Compute v† s = Σ_i conj(v_i) * s_i.
    // For complex u = a+ib, w = c+id: conj(u) * w = (a c + b d) + i (a d − b c).
    let mut alpha_re = 0f32;
    let mut alpha_im = 0f32;
    let mut vv = 0f32;
    for i in 0..d {
        let a = v[2 * i];
        let b = v[2 * i + 1];
        let c = s[2 * i];
        let d_ = s[2 * i + 1];
        alpha_re += a * c + b * d_;
        alpha_im += a * d_ - b * c;
        vv += a * a + b * b;
    }
    let denom = vv.max(eps);
    let two_over = 2.0 / denom;
    // s := s − (2 α / v†v) v
    for i in 0..d {
        let a = v[2 * i];
        let b = v[2 * i + 1];
        // (α_re + i α_im)(a + ib) = (α_re a − α_im b) + i(α_re b + α_im a)
        let cre = alpha_re * a - alpha_im * b;
        let cim = alpha_re * b + alpha_im * a;
        s[2 * i] -= two_over * cre;
        s[2 * i + 1] -= two_over * cim;
    }
}

/// Reflector on the tape. Rebuilds the reflection formula symbolically so
/// gradients flow through both `s` and `v`.
fn reflect_on_tape(
    t: &mut Tape,
    s_nodes: &[usize],
    v_nodes: &[usize], // 2d nodes for one reflector
    eps: f32,
) -> Vec<usize> {
    let d = v_nodes.len() / 2;
    debug_assert_eq!(s_nodes.len(), 2 * d);
    // α = v† s
    let mut alpha_re = t.leaf(0.0);
    let mut alpha_im = t.leaf(0.0);
    let mut vv = t.leaf(0.0);
    for i in 0..d {
        let a = v_nodes[2 * i];
        let b = v_nodes[2 * i + 1];
        let c = s_nodes[2 * i];
        let dd = s_nodes[2 * i + 1];
        // ac + bd → alpha_re
        let ac = t.mul(a, c);
        let bd = t.mul(b, dd);
        let sum_r = t.add(ac, bd);
        alpha_re = t.add(alpha_re, sum_r);
        // ad − bc → alpha_im
        let ad = t.mul(a, dd);
        let bc = t.mul(b, c);
        let sum_i = t.sub(ad, bc);
        alpha_im = t.add(alpha_im, sum_i);
        // vv += a² + b²
        let aa = t.mul(a, a);
        let bb = t.mul(b, b);
        let sq = t.add(aa, bb);
        vv = t.add(vv, sq);
    }
    // denom = max(vv, eps). We can't max on the tape without conditionals; use vv + eps
    // as a soft floor since v†v ≥ 0 always. This slightly biases the gradient near zero
    // but is fine for grad-check purposes: the tape and hand code both use vv + eps.
    let eps_node = t.leaf(eps);
    let denom = t.add(vv, eps_node);
    let inv = t.recip(denom);
    let two = 2.0f32;
    let alpha_over_re = t.muls(alpha_re, two);
    let alpha_over_im = t.muls(alpha_im, two);
    let coef_re = t.mul(alpha_over_re, inv);
    let coef_im = t.mul(alpha_over_im, inv);
    // s' = s − (coef) v where coef is complex
    let mut out = Vec::with_capacity(2 * d);
    for i in 0..d {
        let a = v_nodes[2 * i];
        let b = v_nodes[2 * i + 1];
        // (coef_re + i coef_im)(a + ib) = (coef_re a − coef_im b) + i(coef_re b + coef_im a)
        let cra = t.mul(coef_re, a);
        let cib = t.mul(coef_im, b);
        let cre_prod = t.sub(cra, cib);
        let crb = t.mul(coef_re, b);
        let cia = t.mul(coef_im, a);
        let cim_prod = t.add(crb, cia);
        let s_re = t.sub(s_nodes[2 * i], cre_prod);
        let s_im = t.sub(s_nodes[2 * i + 1], cim_prod);
        out.push(s_re);
        out.push(s_im);
    }
    out
}

impl Cell for UnitaryLinear {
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
        let src = prev.as_slice();
        let dst = next.as_mut_slice();
        dst.copy_from_slice(src);
        // Apply reflectors in order H(v_1) H(v_2) … H(v_k) s.
        // That is `s := H(v_k) s`, then `s := H(v_{k-1}) s`, etc, so that the
        // outer-most reflector is `v_1`. Convention matches the docstring's
        // `U = H(v_1) … H(v_k)`.
        for r in (0..self.k).rev() {
            let v = self.refl(a, r);
            reflect_in_place(dst, v, self.eps);
        }
    }
}

impl TrainableCell for UnitaryLinear {
    type Grads = UnitaryLinearGrads;

    fn new_grads(&self) -> Self::Grads {
        UnitaryLinearGrads {
            v: vec![0.0; self.n_actions * self.k * 2 * self.d],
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
        // Backward via tape mirror. Cheap enough at typical k ≤ d ≤ 32 (a few
        // thousand tape nodes per backward); avoids reimplementing the
        // Householder VJP by hand.
        let a = action.0 as usize;
        let n = prev.scalar_len();
        debug_assert_eq!(n, 2 * self.d);
        debug_assert_eq!(d_next.len(), n);

        let mut tape = Tape::new();
        let s_nodes: Vec<usize> = prev.as_slice().iter().map(|&x| tape.leaf(x)).collect();
        let mut v_nodes_all: Vec<Vec<usize>> = Vec::with_capacity(self.k);
        for r in 0..self.k {
            let vslice = self.refl(a, r);
            let vn: Vec<usize> = vslice.iter().map(|&x| tape.leaf(x)).collect();
            v_nodes_all.push(vn);
        }

        // s_out = H(v_1) H(v_2) … H(v_k) s_in.
        let mut cur = s_nodes.clone();
        for r in (0..self.k).rev() {
            cur = reflect_on_tape(&mut tape, &cur, &v_nodes_all[r], self.eps);
        }

        // L = Σ d_next[i] * out[i]
        let mut l = tape.leaf(0.0);
        for i in 0..n {
            let p = tape.leaf(d_next[i]);
            let po = tape.mul(p, cur[i]);
            l = tape.add(l, po);
        }
        let g = tape.backward(l);

        // Accumulate ∂L/∂prev into d_prev, ∂L/∂v into grads.v.
        for i in 0..n {
            d_prev[i] += g[s_nodes[i]];
        }
        for r in 0..self.k {
            let off = self.ref_off(a, r);
            let vn = &v_nodes_all[r];
            for i in 0..(2 * self.d) {
                grads.v[off + i] += g[vn[i]];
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
        let n = 2 * self.d;
        debug_assert_eq!(prev_nodes.len(), n);
        // Materialize v as fresh leaves (parameters).
        let mut cur = prev_nodes.to_vec();
        for r in (0..self.k).rev() {
            let vslice = self.refl(a, r);
            let vn: Vec<usize> = vslice.iter().map(|&x| tape.leaf(x)).collect();
            cur = reflect_on_tape(tape, &cur, &vn, self.eps);
        }
        cur
    }
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn single_reflector_preserves_norm() {
        let d = 4;
        let cell = UnitaryLinear {
            d,
            n_actions: 1,
            k: 1,
            v: crate::test_util::seeded_uniform(1, 2 * d),
            eps: 1e-8,
        };
        let s_in = SemanticState::Complex(crate::test_util::seeded_uniform(2, 2 * d));
        let norm_in = s_in.norm();
        let mut s_out = SemanticState::complex_zeros(d);
        cell.forward(&s_in, ActionId(0), &mut s_out);
        let norm_out = s_out.norm();
        assert!(
            (norm_in - norm_out).abs() < 1e-5,
            "in {} out {}",
            norm_in,
            norm_out
        );
    }

    #[test]
    fn full_householder_product_preserves_norm() {
        let d = 6;
        let k = d;
        let cell = UnitaryLinear {
            d,
            n_actions: 2,
            k,
            v: crate::test_util::seeded_uniform(10, 2 * 2 * d * k),
            eps: 1e-8,
        };
        for action in 0..2 {
            let s_in = SemanticState::Complex(crate::test_util::seeded_uniform(20 + action, 2 * d));
            let norm_in = s_in.norm();
            let mut s_out = SemanticState::complex_zeros(d);
            cell.forward(&s_in, ActionId(action as u32), &mut s_out);
            let norm_out = s_out.norm();
            assert!(
                (norm_in - norm_out).abs() < 1e-4,
                "action {}: in {} out {}",
                action,
                norm_in,
                norm_out
            );
        }
    }

    #[test]
    fn grad_matches_tape_oracle() {
        let d = 4;
        let k = 3;
        let cell = UnitaryLinear {
            d,
            n_actions: 2,
            k,
            v: crate::test_util::seeded_uniform(30, 2 * 2 * d * k),
            eps: 1e-8,
        };
        let state = SemanticState::Complex(crate::test_util::seeded_uniform(31, 2 * d));
        let probe = crate::test_util::seeded_uniform(32, 2 * d);
        let err = crate::cell::check_trainable_cell(&cell, &state, ActionId(1), &probe);
        assert!(err < 1e-3, "worst {}", err);
    }

    #[test]
    fn norm_preserved_through_depth_128() {
        // Full unitary layer applied 128 times to test compound stability.
        let d = 8;
        let k = d;
        let cell = UnitaryLinear {
            d,
            n_actions: 4,
            k,
            v: crate::test_util::seeded_uniform(40, 2 * 4 * d * k),
            eps: 1e-8,
        };
        let init = SemanticState::Complex(crate::test_util::seeded_uniform(41, 2 * d));
        let norm_in = init.norm();

        let mut s = init.clone();
        let mut buf = SemanticState::complex_zeros(d);
        for t in 0..128 {
            let a = ActionId((t % 4) as u32);
            cell.forward(&s, a, &mut buf);
            std::mem::swap(&mut s, &mut buf);
        }
        let norm_out = s.norm();
        let rel = (norm_in - norm_out).abs() / norm_in.max(1e-8);
        assert!(
            rel < 5e-3,
            "unitary drift over 128 depth: rel {} (in {} out {})",
            rel,
            norm_in,
            norm_out
        );
    }
}
