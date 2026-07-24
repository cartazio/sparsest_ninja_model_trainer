//! Commutator relation channel: directional (order-sensitive) compatibility.
//!
//! Where [`crate::phase_attention::PhaseAttention`] measures how compatible
//! two states are in an *undirected* sense (via `α = |q† k|`), and where
//! `Re(q† k)` is the phase-invariant scalar overlap, the commutator relation
//! captures **directional** relations — asymmetries that flip sign when the
//! arguments are swapped.
//!
//! ## Definition
//!
//! Given a Hermitian relation matrix `H_R ∈ ℂ^{d×d}` and two complex states
//! `a, b ∈ ℂ^d`, the commutator relation scalar is
//!
//!   `s_R(a, b) = 2 · Im( a† H_R b )`.
//!
//! Properties:
//!
//! - **Real-valued.** `Im(a† H_R b)` is always real; the factor of 2 makes
//!   the scaling comparable to `Re(a† H_R b)`.
//! - **Antisymmetric under argument swap.**
//!   `s_R(b, a) = 2·Im(b† H_R a) = 2·Im( conj(a† H_R b) ) = -2·Im(a† H_R b) = −s_R(a, b)`
//!   (using Hermiticity `H_R† = H_R`). Antisymmetry is the defining property
//!   — it's what makes this a *directional* signal.
//! - **Gauge-covariant in a controllable way.** Under a global phase
//!   rotation `a → e^{iθ} a, b → e^{iθ} b` the scalar is invariant (the
//!   phases cancel in `a† H_R b`). Under independent rotations
//!   `a → e^{iθ_a} a, b → e^{iθ_b} b` the imaginary part rotates by
//!   `θ_b − θ_a`, so `s_R` reflects the phase difference. This is the
//!   directional analog of the phase-transport signal.
//!
//! ## Where it lives
//!
//! Not a `Cell` — it's a multi-position scalar, more like an attention
//! coefficient. Naturally used as one channel of a relation head: alongside
//! `α = |q† k|` (compatibility) and `Re(q† k)` (aligned overlap), `s_R`
//! provides an antisymmetric term the model can route into asymmetric
//! updates (e.g., "a is *before* b" vs "b is *before* a").
//!
//! ## Parameterization
//!
//! `H_R` is stored as its full `2d × d` real representation (Hermitian
//! constraint enforced via `symmetrize()`). Alternatives (low-rank
//! `H_R = V V†`, or a small basis) are staged for later — this file has
//! the general dense form so the primitive works standalone and the tape
//! oracle stays simple.

use crate::tape_ext::Tape;

/// A dense Hermitian relation matrix, `d × d` complex, stored row-major
/// interleaved `(re, im)`.
///
/// Hermiticity: `H[i, j] = conj(H[j, i])`. Diagonal entries have zero imag
/// part. Enforced at construction via `symmetrize` and re-checked in tests.
pub struct CommutatorRelation {
    pub d: usize,
    /// Row-major, `2 * d * d` floats. `H[i, j]` at offset `2 * (i * d + j)`.
    pub h: Vec<f32>,
}

pub struct CommutatorRelationGrads {
    /// Gradient of L w.r.t. the raw storage. Not necessarily Hermitian —
    /// the caller should call `symmetrize_grads` after minibatch accumulation
    /// if enforcing the constraint mid-optimization.
    pub h: Vec<f32>,
}

impl CommutatorRelation {
    pub fn new(d: usize, raw_h: Vec<f32>) -> Self {
        assert_eq!(raw_h.len(), 2 * d * d);
        let mut s = Self { d, h: raw_h };
        s.symmetrize();
        s
    }

    pub fn zeros(d: usize) -> Self {
        Self {
            d,
            h: vec![0.0; 2 * d * d],
        }
    }

    /// Enforce `H[i, j] = conj(H[j, i])` in place, and force diagonal
    /// imaginary parts to zero.
    pub fn symmetrize(&mut self) {
        let d = self.d;
        for i in 0..d {
            for j in (i + 1)..d {
                let idx_ij = 2 * (i * d + j);
                let idx_ji = 2 * (j * d + i);
                let re = 0.5 * (self.h[idx_ij] + self.h[idx_ji]);
                let im = 0.5 * (self.h[idx_ij + 1] - self.h[idx_ji + 1]);
                self.h[idx_ij] = re;
                self.h[idx_ij + 1] = im;
                self.h[idx_ji] = re;
                self.h[idx_ji + 1] = -im;
            }
            // Diagonal: real, force imag to zero.
            let idx_ii = 2 * (i * d + i);
            self.h[idx_ii + 1] = 0.0;
        }
    }

    /// Compute `s_R(a, b) = 2 · Im(a† H b)` for complex vectors `a, b`
    /// (interleaved re/im, length `2d`).
    pub fn scalar(&self, a: &[f32], b: &[f32]) -> f32 {
        let d = self.d;
        assert_eq!(a.len(), 2 * d);
        assert_eq!(b.len(), 2 * d);
        // Compute a† H b:
        //   Σ_i conj(a_i) · Σ_j H[i, j] · b_j
        // = Σ_{i, j} conj(a_i) · H[i, j] · b_j
        let mut re = 0f32;
        let mut im = 0f32;
        for i in 0..d {
            let ar = a[2 * i];
            let ai = a[2 * i + 1];
            for j in 0..d {
                let hr = self.h[2 * (i * d + j)];
                let hi = self.h[2 * (i * d + j) + 1];
                let br = b[2 * j];
                let bi = b[2 * j + 1];
                // conj(a_i) · H[i,j] = (ar − i ai)(hr + i hi) = (ar hr + ai hi) + i(ar hi − ai hr)
                let ahr = ar * hr + ai * hi;
                let ahi = ar * hi - ai * hr;
                // (ahr + i ahi) · (br + i bi) = (ahr br − ahi bi) + i(ahr bi + ahi br)
                re += ahr * br - ahi * bi;
                im += ahr * bi + ahi * br;
            }
        }
        2.0 * im
    }

    /// Backward: given upstream gradient `dl_ds` (a single scalar), ADD
    /// contributions into `d_a`, `d_b`, and `grads.h`.
    ///
    /// Derivation: `s = 2 Im(a† H b)`.
    ///   Let `u_i = Σ_j H[i,j] b_j` (complex).
    ///   Then `a† H b = Σ_i conj(a_i) · u_i`, and
    ///   `s = 2 Im(Σ_i (a_r_i - i a_i_i)(u_r_i + i u_i_i)) = 2 · Σ_i (a_r_i u_i_i − a_i_i u_r_i)`.
    ///
    ///   `∂s/∂a_r_i = 2 · u_i_i,   ∂s/∂a_i_i = −2 · u_r_i`.
    ///
    ///   Let `w_j = Σ_i H[i,j]^conj · a_i` (i.e. `w = H† a = H a` since
    ///     Hermitian). Wait — H^T conj = H conj^T ≠ H unless real. But
    ///     Hermitian gives H[j,i] = conj(H[i,j]). Then:
    ///   `∂s/∂b_r_j = 2 · (H^T a)_i_j`, worked below by symmetry.
    ///
    /// For efficiency of implementation and clarity of the tape-oracle
    /// alternative, we build the tape once and delegate to the tape's
    /// reverse sweep. This is the same choice `unitary::UnitaryLinear`
    /// makes — cheap enough at grad-check scales, and avoids re-deriving
    /// the Hermitian VJP by hand.
    pub fn backward(
        &self,
        a: &[f32],
        b: &[f32],
        dl_ds: f32,
        d_a: &mut [f32],
        d_b: &mut [f32],
        grads: &mut CommutatorRelationGrads,
    ) {
        let d = self.d;
        assert_eq!(d_a.len(), 2 * d);
        assert_eq!(d_b.len(), 2 * d);

        let mut tape = Tape::new();
        let a_nodes: Vec<usize> = a.iter().map(|&x| tape.leaf(x)).collect();
        let b_nodes: Vec<usize> = b.iter().map(|&x| tape.leaf(x)).collect();
        let h_nodes: Vec<usize> = self.h.iter().map(|&x| tape.leaf(x)).collect();

        let s_node = self.scalar_on_tape(&mut tape, &a_nodes, &b_nodes, Some(&h_nodes));
        // L is dl_ds · s(a, b, H). We backward from L = dl_ds · s.
        let coef = tape.leaf(dl_ds);
        let l = tape.mul(coef, s_node);
        let g = tape.backward(l);

        for i in 0..(2 * d) {
            d_a[i] += g[a_nodes[i]];
            d_b[i] += g[b_nodes[i]];
        }
        for i in 0..(2 * d * d) {
            grads.h[i] += g[h_nodes[i]];
        }
    }

    /// Same as `scalar`, but built on a shared tape. Uses caller-provided
    /// H nodes if given, otherwise materializes fresh leaves for the H entries.
    /// Returns the tape index of the scalar `s`.
    pub fn scalar_on_tape(
        &self,
        tape: &mut Tape,
        a_nodes: &[usize],
        b_nodes: &[usize],
        h_nodes: Option<&[usize]>,
    ) -> usize {
        let d = self.d;
        let owned_h;
        let h_ref: &[usize] = if let Some(hn) = h_nodes {
            hn
        } else {
            owned_h = self.h.iter().map(|&x| tape.leaf(x)).collect::<Vec<_>>();
            &*Box::leak(owned_h.into_boxed_slice()) as &[usize]
        };
        // Build a† H b in two nested loops on the tape.
        let mut acc_re = tape.leaf(0.0);
        let mut acc_im = tape.leaf(0.0);
        for i in 0..d {
            let ar = a_nodes[2 * i];
            let ai = a_nodes[2 * i + 1];
            for j in 0..d {
                let hr = h_ref[2 * (i * d + j)];
                let hi = h_ref[2 * (i * d + j) + 1];
                let br = b_nodes[2 * j];
                let bi = b_nodes[2 * j + 1];

                // conj(a_i) · H[i,j] = (ar hr + ai hi) + i(ar hi − ai hr)
                let ahr_1 = tape.mul(ar, hr);
                let ahr_2 = tape.mul(ai, hi);
                let ahr = tape.add(ahr_1, ahr_2);
                let ahi_1 = tape.mul(ar, hi);
                let ahi_2 = tape.mul(ai, hr);
                let ahi = tape.sub(ahi_1, ahi_2);

                // (ahr + i ahi) · (br + i bi):
                //   re = ahr br − ahi bi
                //   im = ahr bi + ahi br
                let r1 = tape.mul(ahr, br);
                let r2 = tape.mul(ahi, bi);
                let re_term = tape.sub(r1, r2);
                let i1 = tape.mul(ahr, bi);
                let i2 = tape.mul(ahi, br);
                let im_term = tape.add(i1, i2);

                acc_re = tape.add(acc_re, re_term);
                acc_im = tape.add(acc_im, im_term);
            }
        }
        // s = 2 · acc_im
        tape.muls(acc_im, 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::seeded_uniform;

    fn hermitian_from_seed(d: usize, seed: u64) -> CommutatorRelation {
        let raw = seeded_uniform(seed, 2 * d * d);
        CommutatorRelation::new(d, raw)
    }

    #[test]
    fn symmetrize_yields_hermitian() {
        let d = 4;
        let rel = hermitian_from_seed(d, 1);
        // Check H[i, j] = conj(H[j, i])
        for i in 0..d {
            for j in 0..d {
                let hij_re = rel.h[2 * (i * d + j)];
                let hij_im = rel.h[2 * (i * d + j) + 1];
                let hji_re = rel.h[2 * (j * d + i)];
                let hji_im = rel.h[2 * (j * d + i) + 1];
                assert!(
                    (hij_re - hji_re).abs() < 1e-6,
                    "not Hermitian: re[{},{}] {} vs re[{},{}] {}",
                    i, j, hij_re, j, i, hji_re,
                );
                assert!(
                    (hij_im + hji_im).abs() < 1e-6,
                    "not Hermitian: im[{},{}] {} vs im[{},{}] {}",
                    i, j, hij_im, j, i, hji_im,
                );
            }
            // Diagonal imag part zero
            assert_eq!(rel.h[2 * (i * d + i) + 1], 0.0);
        }
    }

    #[test]
    fn scalar_is_antisymmetric_under_argument_swap() {
        let d = 3;
        let rel = hermitian_from_seed(d, 5);
        let a = seeded_uniform(10, 2 * d);
        let b = seeded_uniform(11, 2 * d);
        let s_ab = rel.scalar(&a, &b);
        let s_ba = rel.scalar(&b, &a);
        assert!(
            (s_ab + s_ba).abs() < 1e-4,
            "not antisymmetric: s(a,b) = {}, s(b,a) = {} (sum {})",
            s_ab, s_ba, s_ab + s_ba,
        );
    }

    #[test]
    fn scalar_zero_when_arguments_equal() {
        // s_R(a, a) = 2 Im(a† H_R a) = 0 for Hermitian H_R (real quadratic form).
        let d = 4;
        let rel = hermitian_from_seed(d, 7);
        let a = seeded_uniform(20, 2 * d);
        let s = rel.scalar(&a, &a);
        assert!(s.abs() < 1e-4, "s(a,a) = {} should be zero", s);
    }

    #[test]
    fn global_phase_invariance() {
        // Rotating both a and b by the same phase leaves s invariant.
        let d = 3;
        let rel = hermitian_from_seed(d, 9);
        let a = seeded_uniform(30, 2 * d);
        let b = seeded_uniform(31, 2 * d);
        let theta = 0.7f32;
        let (c, s) = (theta.cos(), theta.sin());
        // Rotate a and b: (re, im) → (c re − s im, s re + c im)
        let rot = |v: &[f32]| -> Vec<f32> {
            let mut out = Vec::with_capacity(v.len());
            for slot in 0..(v.len() / 2) {
                let re = v[2 * slot];
                let im = v[2 * slot + 1];
                out.push(c * re - s * im);
                out.push(s * re + c * im);
            }
            out
        };
        let a_rot = rot(&a);
        let b_rot = rot(&b);
        let s_original = rel.scalar(&a, &b);
        let s_rotated = rel.scalar(&a_rot, &b_rot);
        assert!(
            (s_original - s_rotated).abs() < 1e-4,
            "phase invariance failed: original {} rotated {}",
            s_original, s_rotated,
        );
    }

    #[test]
    fn a_grad_matches_finite_diff() {
        // Verify backward: hand-VJP should match FD.
        let d = 3;
        let rel = hermitian_from_seed(d, 11);
        let a = seeded_uniform(40, 2 * d);
        let b = seeded_uniform(41, 2 * d);

        // Hand path — backward with dl_ds = 1.
        let mut d_a = vec![0f32; 2 * d];
        let mut d_b = vec![0f32; 2 * d];
        let mut grads = CommutatorRelationGrads { h: vec![0.0; rel.h.len()] };
        rel.backward(&a, &b, 1.0, &mut d_a, &mut d_b, &mut grads);

        // FD reference on a.
        let eps = 1e-3f32;
        for i in 0..(2 * d) {
            let mut ap = a.clone();
            let mut am = a.clone();
            ap[i] += eps;
            am[i] -= eps;
            let sp = rel.scalar(&ap, &b);
            let sm = rel.scalar(&am, &b);
            let fd = (sp - sm) / (2.0 * eps);
            let scale = fd.abs().max(d_a[i].abs()).max(1e-4);
            let err = (fd - d_a[i]).abs() / scale;
            assert!(err < 5e-3, "a[{}]: hand {} fd {} rel {}", i, d_a[i], fd, err);
        }
    }

    #[test]
    fn h_grad_matches_finite_diff() {
        // Parameter grads (dense Hermitian matrix).
        let d = 3;
        let rel = hermitian_from_seed(d, 12);
        let a = seeded_uniform(50, 2 * d);
        let b = seeded_uniform(51, 2 * d);

        let mut d_a = vec![0f32; 2 * d];
        let mut d_b = vec![0f32; 2 * d];
        let mut grads = CommutatorRelationGrads { h: vec![0.0; rel.h.len()] };
        rel.backward(&a, &b, 1.0, &mut d_a, &mut d_b, &mut grads);

        // FD on each H entry. Note the constraint: symmetrize is applied at
        // construction, so FD-perturbing a raw H entry AND symmetrizing again
        // changes multiple entries. We compare against the derivative of the
        // pre-symmetrize storage, which is what `grads.h` accumulates through
        // the tape (the tape sees only the values after symmetrize was
        // applied at construction time — perturbing a stored entry only
        // moves that stored entry).
        //
        // So we sidestep the constraint here: build a fresh CommutatorRelation
        // WITHOUT re-symmetrizing (post-hoc field mutation).
        let eps = 1e-3f32;
        for i in 0..(2 * d * d) {
            let mut hp = rel.h.clone();
            let mut hm = rel.h.clone();
            hp[i] += eps;
            hm[i] -= eps;
            let rel_p = CommutatorRelation { d, h: hp };
            let rel_m = CommutatorRelation { d, h: hm };
            let sp = rel_p.scalar(&a, &b);
            let sm = rel_m.scalar(&a, &b);
            let fd = (sp - sm) / (2.0 * eps);
            let scale = fd.abs().max(grads.h[i].abs()).max(1e-4);
            let err = (fd - grads.h[i]).abs() / scale;
            assert!(
                err < 5e-3,
                "h[{}]: hand {} fd {} rel {}",
                i, grads.h[i], fd, err,
            );
        }
    }
}
