//! Gauge-covariant attention transport.
//!
//! The multi-position piece of the phase-proposal. Unitary cells rotate a
//! single token's state through a trace; attention adds the "look across
//! positions" leg. In the projective / ray-as-meaning reading, meaning is
//! phase-invariant, so a raw complex inner product mixes compatibility (which
//! IS phase-invariant, as `|q† k|`) with a phase choice (`arg(q† k)`) that
//! reflects the two states' local gauge alignment, not the meaning content.
//!
//! ## Transport factor
//!
//! Given query `q_i` and key `k_j`, define
//!
//!   `c_{ij} = q_i† k_j`                                    — complex, gauge-covariant
//!   `T_{ij} = c̄_{ij} / |c_{ij}|`                          — unit-modulus phase factor
//!   `α_{ij} = |c_{ij}|`                                    — compatibility, gauge-invariant
//!
//! Rotated value:  `v'_j(i) = T_{ij} · v_j`.
//! Aggregated output for query `i`:
//!
//!   `y_i = Σ_j α_{ij} · v'_j(i) = Σ_j α_{ij} · T_{ij} · v_j = Σ_j c̄_{ij} · v_j`
//!
//! The last equality is the surprise:  `α · T = |c| · c̄/|c| = c̄`, so
//! `y_i = Σ_j c̄_{ij} v_j`. **The transport factor cancels out.** The
//! attention operation collapses to `y_i = Σ_j (q_i† k_j)̄ v_j`, which is the
//! same shape as ordinary complex linear-attention.
//!
//! What T earns you shows up when you don't multiply through by α — for
//! example, when you softmax `|c|` (destroys α as a coefficient of c̄), or
//! when you route T into a different value stream than α. This module
//! implements the general form (weight, phase, value are three separate
//! objects) so both regimes are expressible.
//!
//! ## Numerical hazard
//!
//! `T_{ij} = c̄/|c|` has a `1/|c|` singularity at `c = 0`. Backward carries a
//! `1/|c|²` term through the phase gradient. Both are eps-guarded on the
//! forward side (`|c|_safe = √(|c|² + eps²)`) and the tape mirror uses the
//! same smoothed form so grad-check agrees to roundoff.
//!
//! Cost: `O(T² · d)` scalar ops for a length-`T` sequence at dimension `d`
//! (both real and imag components). Same as ordinary attention.

use crate::state::SemanticState;
use crate::tape_ext::Tape;

/// One "head" of gauge-covariant complex attention.
///
/// All three streams (query, key, value) are complex vectors of length `d`.
/// Sequence length is `T`; input shape is `(T, 2d)` interleaved (re, im) per
/// slot per token.
pub struct PhaseAttention {
    pub d: usize,
    pub t: usize,
    pub eps: f32,
    pub mode: AttentionMode,
}

/// How to combine compatibility and transport across positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionMode {
    /// `y_i = Σ_j α · T · v_j = Σ_j c̄_{ij} v_j`. Transport cancels out;
    /// equivalent to plain complex linear attention.
    LinearNoSoftmax,
    /// `y_i = Σ_j softmax_j(|c_{ij}|) · T_{ij} · v_j`. Transport survives
    /// because softmax redistributes the α coefficient. Softmax over the
    /// real magnitude, then apply phase-transport separately.
    SoftmaxOverMagnitude,
}

pub struct PhaseAttentionGrads {
    // No learnable params in this piece — Q/K/V projections are external.
    // Kept as a unit so the trait interface stays uniform with cells.
    pub _empty: (),
}

impl PhaseAttention {
    pub fn new(d: usize, t: usize, mode: AttentionMode) -> Self {
        Self {
            d,
            t,
            eps: 1e-6,
            mode,
        }
    }

    /// Forward. `q`, `k`, `v`: `(T, 2d)` interleaved. `y`: `(T, 2d)` output.
    pub fn forward(&self, q: &[f32], k: &[f32], v: &[f32], y: &mut [f32]) {
        let t = self.t;
        let d = self.d;
        let stride = 2 * d;
        assert_eq!(q.len(), t * stride);
        assert_eq!(k.len(), t * stride);
        assert_eq!(v.len(), t * stride);
        assert_eq!(y.len(), t * stride);

        // Per query token i, compute for each key/value token j:
        //   c_{ij} = q_i† k_j = Σ_slot conj(q[i,slot]) · k[j,slot]
        //   Then combine with v[j,slot] per mode.
        for elt in y.iter_mut() {
            *elt = 0.0;
        }
        match self.mode {
            AttentionMode::LinearNoSoftmax => {
                for i in 0..t {
                    for j in 0..t {
                        // c = Σ_k conj(q_i[k]) · k_j[k]
                        let (c_re, c_im) = complex_inner(&q[i * stride..], &k[j * stride..], d);
                        // y_i += c̄ · v_j = (c_re − i c_im) · v_j
                        for slot in 0..d {
                            let vre = v[j * stride + 2 * slot];
                            let vim = v[j * stride + 2 * slot + 1];
                            // (c_re − i c_im)(v_re + i v_im) = (c_re v_re + c_im v_im) + i(c_re v_im − c_im v_re)
                            y[i * stride + 2 * slot] += c_re * vre + c_im * vim;
                            y[i * stride + 2 * slot + 1] += c_re * vim - c_im * vre;
                        }
                    }
                }
            }
            AttentionMode::SoftmaxOverMagnitude => {
                // Two passes: build α (from |c|), softmax, then transport.
                let mut alpha = vec![0f32; t * t];
                let mut c_re = vec![0f32; t * t];
                let mut c_im = vec![0f32; t * t];
                for i in 0..t {
                    for j in 0..t {
                        let (cre, cim) = complex_inner(&q[i * stride..], &k[j * stride..], d);
                        c_re[i * t + j] = cre;
                        c_im[i * t + j] = cim;
                        alpha[i * t + j] = (cre * cre + cim * cim + self.eps * self.eps).sqrt();
                    }
                }
                // Softmax over j per row i.
                for i in 0..t {
                    let row = &mut alpha[i * t..(i + 1) * t];
                    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for a in row.iter_mut() {
                        *a = (*a - m).exp();
                        sum += *a;
                    }
                    for a in row.iter_mut() {
                        *a /= sum;
                    }
                }
                // Apply α · T · v = α · (c̄/|c_safe|) · v.
                for i in 0..t {
                    for j in 0..t {
                        let cre = c_re[i * t + j];
                        let cim = c_im[i * t + j];
                        let mag = (cre * cre + cim * cim + self.eps * self.eps).sqrt();
                        let t_re = cre / mag; // real part of c̄/|c| is c_re/|c|
                        let t_im = -cim / mag; // imag part is −c_im/|c|
                        let coef = alpha[i * t + j];
                        for slot in 0..d {
                            let vre = v[j * stride + 2 * slot];
                            let vim = v[j * stride + 2 * slot + 1];
                            // T · v = (t_re + i t_im)(v_re + i v_im)
                            let tvre = t_re * vre - t_im * vim;
                            let tvim = t_re * vim + t_im * vre;
                            y[i * stride + 2 * slot] += coef * tvre;
                            y[i * stride + 2 * slot + 1] += coef * tvim;
                        }
                    }
                }
            }
        }
    }

    /// Forward on a shared reverse-mode tape. Used for grad-check.
    pub fn forward_on_tape(
        &self,
        tape: &mut Tape,
        q_nodes: &[usize],
        k_nodes: &[usize],
        v_nodes: &[usize],
    ) -> Vec<usize> {
        let t = self.t;
        let d = self.d;
        let stride = 2 * d;
        assert_eq!(q_nodes.len(), t * stride);
        assert_eq!(k_nodes.len(), t * stride);
        assert_eq!(v_nodes.len(), t * stride);

        let mut y = Vec::with_capacity(t * stride);
        for _ in 0..(t * stride) {
            y.push(tape.leaf(0.0));
        }

        match self.mode {
            AttentionMode::LinearNoSoftmax => {
                for i in 0..t {
                    for j in 0..t {
                        let (c_re, c_im) =
                            complex_inner_tape(tape, &q_nodes[i * stride..], &k_nodes[j * stride..], d);
                        for slot in 0..d {
                            let vre = v_nodes[j * stride + 2 * slot];
                            let vim = v_nodes[j * stride + 2 * slot + 1];
                            // y_re += c_re v_re + c_im v_im
                            let a1 = tape.mul(c_re, vre);
                            let a2 = tape.mul(c_im, vim);
                            let add1 = tape.add(a1, a2);
                            y[i * stride + 2 * slot] = tape.add(y[i * stride + 2 * slot], add1);
                            // y_im += c_re v_im − c_im v_re
                            let b1 = tape.mul(c_re, vim);
                            let b2 = tape.mul(c_im, vre);
                            let sub1 = tape.sub(b1, b2);
                            y[i * stride + 2 * slot + 1] = tape.add(y[i * stride + 2 * slot + 1], sub1);
                        }
                    }
                }
            }
            AttentionMode::SoftmaxOverMagnitude => {
                let eps_node = tape.leaf(self.eps);
                let eps_sq_node = tape.mul(eps_node, eps_node);

                // Cache the c and |c| tape indices
                let mut c_re_nodes = vec![0usize; t * t];
                let mut c_im_nodes = vec![0usize; t * t];
                let mut mag_nodes = vec![0usize; t * t];
                for i in 0..t {
                    for j in 0..t {
                        let (cre, cim) =
                            complex_inner_tape(tape, &q_nodes[i * stride..], &k_nodes[j * stride..], d);
                        c_re_nodes[i * t + j] = cre;
                        c_im_nodes[i * t + j] = cim;
                        let sq_re = tape.mul(cre, cre);
                        let sq_im = tape.mul(cim, cim);
                        let sum = tape.add(sq_re, sq_im);
                        let sum_eps = tape.add(sum, eps_sq_node);
                        mag_nodes[i * t + j] = tape.sqrt(sum_eps);
                    }
                }

                // Row-wise softmax over mag. Use exp/sum without subtraction of max
                // (grad-check works with either as long as tape and hand agree).
                let mut alpha = vec![0usize; t * t];
                for i in 0..t {
                    // exp(mag_ij)
                    let mut exps = Vec::with_capacity(t);
                    for j in 0..t {
                        let e = tape.exp(mag_nodes[i * t + j]);
                        exps.push(e);
                    }
                    let mut sum = tape.leaf(0.0);
                    for &e in &exps {
                        sum = tape.add(sum, e);
                    }
                    let inv_sum = tape.recip(sum);
                    for j in 0..t {
                        alpha[i * t + j] = tape.mul(exps[j], inv_sum);
                    }
                }

                // Aggregate α · T · v
                for i in 0..t {
                    for j in 0..t {
                        let cre = c_re_nodes[i * t + j];
                        let cim = c_im_nodes[i * t + j];
                        let mag = mag_nodes[i * t + j];
                        let inv_mag = tape.recip(mag);
                        let t_re = tape.mul(cre, inv_mag);
                        // t_im = − cim / mag
                        let cim_neg = tape.neg(cim);
                        let t_im = tape.mul(cim_neg, inv_mag);
                        let coef = alpha[i * t + j];
                        for slot in 0..d {
                            let vre = v_nodes[j * stride + 2 * slot];
                            let vim = v_nodes[j * stride + 2 * slot + 1];
                            // T · v real: t_re v_re − t_im v_im
                            let a1 = tape.mul(t_re, vre);
                            let a2 = tape.mul(t_im, vim);
                            let tvre = tape.sub(a1, a2);
                            // T · v imag: t_re v_im + t_im v_re
                            let b1 = tape.mul(t_re, vim);
                            let b2 = tape.mul(t_im, vre);
                            let tvim = tape.add(b1, b2);
                            let add_re = tape.mul(coef, tvre);
                            let add_im = tape.mul(coef, tvim);
                            y[i * stride + 2 * slot] = tape.add(y[i * stride + 2 * slot], add_re);
                            y[i * stride + 2 * slot + 1] = tape.add(y[i * stride + 2 * slot + 1], add_im);
                        }
                    }
                }
            }
        }
        y
    }
}

/// Complex inner product q† k over the d complex slots (each an interleaved pair).
fn complex_inner(q: &[f32], k: &[f32], d: usize) -> (f32, f32) {
    let mut c_re = 0f32;
    let mut c_im = 0f32;
    for slot in 0..d {
        let qr = q[2 * slot];
        let qi = q[2 * slot + 1];
        let kr = k[2 * slot];
        let ki = k[2 * slot + 1];
        // conj(q_slot) · k_slot = (qr − i qi)(kr + i ki) = (qr kr + qi ki) + i(qr ki − qi kr)
        c_re += qr * kr + qi * ki;
        c_im += qr * ki - qi * kr;
    }
    (c_re, c_im)
}

fn complex_inner_tape(
    tape: &mut Tape,
    q_nodes: &[usize],
    k_nodes: &[usize],
    d: usize,
) -> (usize, usize) {
    let mut c_re = tape.leaf(0.0);
    let mut c_im = tape.leaf(0.0);
    for slot in 0..d {
        let qr = q_nodes[2 * slot];
        let qi = q_nodes[2 * slot + 1];
        let kr = k_nodes[2 * slot];
        let ki = k_nodes[2 * slot + 1];
        let a = tape.mul(qr, kr);
        let b = tape.mul(qi, ki);
        let s = tape.add(a, b);
        c_re = tape.add(c_re, s);
        let x = tape.mul(qr, ki);
        let y_ = tape.mul(qi, kr);
        let d_ = tape.sub(x, y_);
        c_im = tape.add(c_im, d_);
    }
    (c_re, c_im)
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn linear_mode_transport_cancels() {
        // Verify the "transport cancels out" identity: linear-no-softmax equals
        // plain complex-conjugate attention y_i = Σ_j c̄_{ij} v_j.
        let d = 3;
        let t = 4;
        let att = PhaseAttention::new(d, t, AttentionMode::LinearNoSoftmax);
        let q = crate::test_util::seeded_uniform(1, t * 2 * d);
        let k = crate::test_util::seeded_uniform(2, t * 2 * d);
        let v = crate::test_util::seeded_uniform(3, t * 2 * d);

        let mut y_att = vec![0f32; t * 2 * d];
        att.forward(&q, &k, &v, &mut y_att);

        // Reference: y_i = Σ_j c̄_{ij} v_j, where c_{ij} = q_i† k_j.
        let mut y_ref = vec![0f32; t * 2 * d];
        let stride = 2 * d;
        for i in 0..t {
            for j in 0..t {
                let (c_re, c_im) = complex_inner(&q[i * stride..], &k[j * stride..], d);
                for slot in 0..d {
                    let vre = v[j * stride + 2 * slot];
                    let vim = v[j * stride + 2 * slot + 1];
                    y_ref[i * stride + 2 * slot] += c_re * vre + c_im * vim;
                    y_ref[i * stride + 2 * slot + 1] += c_re * vim - c_im * vre;
                }
            }
        }
        for (a, b) in y_att.iter().zip(&y_ref) {
            assert!((a - b).abs() < 1e-5, "linear mode mismatch: {} vs {}", a, b);
        }
    }

    #[test]
    fn softmax_mode_transport_survives() {
        // Under softmax, transport DOES survive — verify y is NOT equal to
        // the plain-linear-conjugate attention (because α is now softmaxed).
        let d = 2;
        let t = 3;
        let att_soft = PhaseAttention::new(d, t, AttentionMode::SoftmaxOverMagnitude);
        let att_lin = PhaseAttention::new(d, t, AttentionMode::LinearNoSoftmax);
        let q = crate::test_util::seeded_uniform(10, t * 2 * d);
        let k = crate::test_util::seeded_uniform(11, t * 2 * d);
        let v = crate::test_util::seeded_uniform(12, t * 2 * d);
        let mut y_soft = vec![0f32; t * 2 * d];
        let mut y_lin = vec![0f32; t * 2 * d];
        att_soft.forward(&q, &k, &v, &mut y_soft);
        att_lin.forward(&q, &k, &v, &mut y_lin);
        // Should differ at least somewhere by a non-trivial amount.
        let diff_norm: f32 = y_soft
            .iter()
            .zip(&y_lin)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(diff_norm > 1e-3, "softmax mode should differ from linear");
    }

    #[test]
    fn hand_forward_matches_tape_linear_mode() {
        let d = 3;
        let t = 3;
        let att = PhaseAttention::new(d, t, AttentionMode::LinearNoSoftmax);
        let q = crate::test_util::seeded_uniform(20, t * 2 * d);
        let k = crate::test_util::seeded_uniform(21, t * 2 * d);
        let v = crate::test_util::seeded_uniform(22, t * 2 * d);
        let mut y_hand = vec![0f32; t * 2 * d];
        att.forward(&q, &k, &v, &mut y_hand);

        let mut tape = Tape::new();
        let q_nodes: Vec<usize> = q.iter().map(|&x| tape.leaf(x)).collect();
        let k_nodes: Vec<usize> = k.iter().map(|&x| tape.leaf(x)).collect();
        let v_nodes: Vec<usize> = v.iter().map(|&x| tape.leaf(x)).collect();
        let y_tape = att.forward_on_tape(&mut tape, &q_nodes, &k_nodes, &v_nodes);
        for (i, &n) in y_tape.iter().enumerate() {
            let a = y_hand[i];
            let b = tape.val[n];
            assert!(
                (a - b).abs() < 1e-4,
                "hand vs tape at {}: {} vs {}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn hand_forward_matches_tape_softmax_mode() {
        let d = 2;
        let t = 3;
        let att = PhaseAttention::new(d, t, AttentionMode::SoftmaxOverMagnitude);
        let q = crate::test_util::seeded_uniform(30, t * 2 * d);
        let k = crate::test_util::seeded_uniform(31, t * 2 * d);
        let v = crate::test_util::seeded_uniform(32, t * 2 * d);
        let mut y_hand = vec![0f32; t * 2 * d];
        att.forward(&q, &k, &v, &mut y_hand);

        let mut tape = Tape::new();
        let q_nodes: Vec<usize> = q.iter().map(|&x| tape.leaf(x)).collect();
        let k_nodes: Vec<usize> = k.iter().map(|&x| tape.leaf(x)).collect();
        let v_nodes: Vec<usize> = v.iter().map(|&x| tape.leaf(x)).collect();
        let y_tape = att.forward_on_tape(&mut tape, &q_nodes, &k_nodes, &v_nodes);
        // Softmax intro: the hand code subtracts max for stability; the tape
        // code doesn't (would require conditional selection). Both should be
        // equivalent up to normalization identity, but at f32 the subtract-max
        // and no-subtract-max softmax agree at ~1e-6 for small arguments.
        for (i, &n) in y_tape.iter().enumerate() {
            let a = y_hand[i];
            let b = tape.val[n];
            assert!(
                (a - b).abs() < 1e-3,
                "softmax hand vs tape at {}: {} vs {}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn value_stream_grad_via_tape() {
        // Full-grad check of ∂L/∂v against tape, where L = ⟨probe, y⟩.
        // v is the "easy" gradient path (linear in v), so this exercises the
        // matrix assembly of the attention op.
        let d = 3;
        let t = 3;
        let att = PhaseAttention::new(d, t, AttentionMode::LinearNoSoftmax);
        let q = crate::test_util::seeded_uniform(40, t * 2 * d);
        let k = crate::test_util::seeded_uniform(41, t * 2 * d);
        let v = crate::test_util::seeded_uniform(42, t * 2 * d);
        let probe = crate::test_util::seeded_uniform(43, t * 2 * d);

        // Reference: dL/dv_j[slot] = Σ_i probe[i, slot] scaled by c_{ij} components.
        // We won't derive it by hand — grad-check against the tape directly.
        let mut tape = Tape::new();
        let q_nodes: Vec<usize> = q.iter().map(|&x| tape.leaf(x)).collect();
        let k_nodes: Vec<usize> = k.iter().map(|&x| tape.leaf(x)).collect();
        let v_nodes: Vec<usize> = v.iter().map(|&x| tape.leaf(x)).collect();
        let y_nodes = att.forward_on_tape(&mut tape, &q_nodes, &k_nodes, &v_nodes);

        let mut l = tape.leaf(0.0);
        for (i, &n) in y_nodes.iter().enumerate() {
            let p = tape.leaf(probe[i]);
            let po = tape.mul(p, n);
            l = tape.add(l, po);
        }
        let g = tape.backward(l);

        // Finite-diff comparison on v (linear regime — no step-size error).
        let stride = 2 * d;
        let eps = 1e-3f32;
        for j in 0..t {
            for i in 0..(2 * d) {
                let mut vp = v.clone();
                vp[j * stride + i] += eps;
                let mut vm = v.clone();
                vm[j * stride + i] -= eps;
                let mut yp = vec![0f32; t * stride];
                let mut ym = vec![0f32; t * stride];
                att.forward(&q, &k, &vp, &mut yp);
                att.forward(&q, &k, &vm, &mut ym);
                let lp: f32 = yp.iter().zip(&probe).map(|(a, b)| a * b).sum();
                let lm: f32 = ym.iter().zip(&probe).map(|(a, b)| a * b).sum();
                let ref_grad = (lp - lm) / (2.0 * eps);
                let tape_grad = g[v_nodes[j * stride + i]];
                let scale = ref_grad.abs().max(tape_grad.abs()).max(1e-4);
                let err = (ref_grad - tape_grad).abs() / scale;
                assert!(
                    err < 5e-3,
                    "v-grad mismatch at j={} i={}: ref {} tape {}",
                    j,
                    i,
                    ref_grad,
                    tape_grad
                );
            }
        }
    }
}
