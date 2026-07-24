//! Wirtinger calculus + holomorphy certification.
//!
//! Reverse mode never needed holomorphicity: the tape differentiates
//! real coordinates. Wirtinger derivatives are a *view* on those real
//! gradients:
//!
//! ```text
//!   ∂f/∂z  = ½ (∂f/∂re − i ∂f/∂im)
//!   ∂f/∂z̄ = ½ (∂f/∂re + i ∂f/∂im)
//! ```
//!
//! `f` is holomorphic at a point iff ∂f/∂z̄ = 0 there (Cauchy–Riemann).
//! Canonical facts encoded in the tests below:
//!
//! - `f(z) = c·z` (complex constant c):  ∂f/∂z = c,  ∂f/∂z̄ = 0.
//! - `f(z) = z̄` (conjugation):          ∂f/∂z = 0,  ∂f/∂z̄ = 1.
//! - `f(z) = |z|² = z·z̄`:               ∂f/∂z = z̄,  ∂f/∂z̄ = z.
//!
//! ## Two tiers of certification
//!
//! **Numerical (property testing).** [`zbar_residual`] evaluates
//! |∂f/∂z̄| at sample points. Random samples can miss violations — this
//! is a sanity check, not a proof.
//!
//! **Structural (certificate).** For LINEAR maps we can do better. A
//! real-linear map `M : ℝ^{2d} → ℝ^{2d}` on interleaved (re, im)
//! coordinates is complex-linear **iff it commutes with J**, the
//! multiplication-by-i operator (per-slot block [[0, −1], [1, 0]]):
//!
//! ```text
//!   M complex-linear  ⟺  M J = J M       (certificate: ‖MJ − JM‖ = 0)
//!   M anti-linear     ⟺  M J = −J M      (e.g. conjugation)
//! ```
//!
//! This checks the WHOLE map, not samples, and is closed under
//! composition: if `MJ = JM` and `NJ = JN` then `(MN)J = J(MN)` — so a
//! pipeline of certified ops is certified for free (tested below).
//! Nonlinear known-classes (conjugation, magnitude, radial gates) are
//! statically non-holomorphic; unknown/custom ops get the numerical
//! check.

/// Wirtinger pair (∂f/∂z, ∂f/∂z̄) for ONE complex input slot of a
/// function with a real scalar output, given the real gradients
/// (∂f/∂re, ∂f/∂im) at that slot. Returned as (re, im) pairs.
#[inline]
pub fn wirtinger_from_real(d_re: f32, d_im: f32) -> ((f32, f32), (f32, f32)) {
    let dz = (0.5 * d_re, -0.5 * d_im);
    let dzbar = (0.5 * d_re, 0.5 * d_im);
    (dz, dzbar)
}

/// For a complex-output function f = u + i·v with real Jacobian entries
/// (∂u/∂re, ∂u/∂im, ∂v/∂re, ∂v/∂im) at one input slot, the Wirtinger
/// derivatives as complex numbers:
///
///   ∂f/∂z  = ½[(u_re + v_im) + i(v_re − u_im)]
///   ∂f/∂z̄ = ½[(u_re − v_im) + i(v_re + u_im)]
#[inline]
pub fn wirtinger_complex(
    u_re: f32,
    u_im: f32,
    v_re: f32,
    v_im: f32,
) -> ((f32, f32), (f32, f32)) {
    let dz = (0.5 * (u_re + v_im), 0.5 * (v_re - u_im));
    let dzbar = (0.5 * (u_re - v_im), 0.5 * (v_re + u_im));
    (dz, dzbar)
}

/// Numerical z̄-residual of a complex→complex map at a point, via
/// central differences on the real coordinates. `f` maps interleaved
/// (re, im) → interleaved (re, im). Returns max over (output slot,
/// input slot) of |∂f_o/∂z̄_i|. Holomorphic maps ⇒ ~0.
pub fn zbar_residual(
    f: &dyn Fn(&[f32]) -> Vec<f32>,
    at: &[f32],
    h: f32,
) -> f32 {
    let n = at.len();
    assert_eq!(n % 2, 0);
    let d = n / 2;
    let base_out_len = f(at).len();
    assert_eq!(base_out_len % 2, 0);
    let d_out = base_out_len / 2;

    let mut worst = 0.0f32;
    for i in 0..d {
        // Jacobian columns wrt re_i and im_i.
        let mut p = at.to_vec();
        p[2 * i] += h;
        let f_re_p = f(&p);
        p[2 * i] -= 2.0 * h;
        let f_re_m = f(&p);
        let mut q = at.to_vec();
        q[2 * i + 1] += h;
        let f_im_p = f(&q);
        q[2 * i + 1] -= 2.0 * h;
        let f_im_m = f(&q);
        for o in 0..d_out {
            let u_re = (f_re_p[2 * o] - f_re_m[2 * o]) / (2.0 * h);
            let v_re = (f_re_p[2 * o + 1] - f_re_m[2 * o + 1]) / (2.0 * h);
            let u_im = (f_im_p[2 * o] - f_im_m[2 * o]) / (2.0 * h);
            let v_im = (f_im_p[2 * o + 1] - f_im_m[2 * o + 1]) / (2.0 * h);
            let (_dz, dzbar) = wirtinger_complex(u_re, u_im, v_re, v_im);
            let mag = (dzbar.0 * dzbar.0 + dzbar.1 * dzbar.1).sqrt();
            worst = worst.max(mag);
        }
    }
    worst
}

/// STRUCTURAL certificate for a real-linear map on interleaved (re, im)
/// coordinates, given as a row-major `2d × 2d` matrix: the commutator
/// defect `‖MJ − JM‖_max`. Zero ⟺ complex-linear ⟺ (if f is this
/// linear map) holomorphic. Checks the whole operator, not samples.
pub fn complex_linearity_defect(m: &[f32], d: usize) -> f32 {
    let n = 2 * d;
    assert_eq!(m.len(), n * n);
    // (J x): per slot i, (re, im) -> (−im, re).
    // (M J)[r][c] = Σ_k M[r][k] J[k][c]; J has J[2i][2i+1] = −1, J[2i+1][2i] = 1.
    // Column c of J: if c = 2i then J[·][c] has +1 at row 2i+1;
    //                if c = 2i+1 then J[·][c] has −1 at row 2i.
    let mut worst = 0.0f32;
    for r in 0..n {
        for c in 0..n {
            // (M J)[r][c]
            let mj = if c % 2 == 0 {
                m[r * n + (c + 1)] // J column 2i has +1 at row 2i+1
            } else {
                -m[r * n + (c - 1)] // J column 2i+1 has −1 at row 2i
            };
            // (J M)[r][c]: row r of J: if r = 2i, J[r][2i+1] = −1;
            //              if r = 2i+1, J[r][2i] = +1.
            let jm = if r % 2 == 0 {
                -m[(r + 1) * n + c]
            } else {
                m[(r - 1) * n + c]
            };
            worst = worst.max((mj - jm).abs());
        }
    }
    worst
}

/// Anti-linearity defect `‖MJ + JM‖_max`. Zero ⟺ conjugate-linear
/// (e.g. conjugation composed with any complex-linear map).
pub fn anti_linearity_defect(m: &[f32], d: usize) -> f32 {
    let n = 2 * d;
    assert_eq!(m.len(), n * n);
    let mut worst = 0.0f32;
    for r in 0..n {
        for c in 0..n {
            let mj = if c % 2 == 0 {
                m[r * n + (c + 1)]
            } else {
                -m[r * n + (c - 1)]
            };
            let jm = if r % 2 == 0 {
                -m[(r + 1) * n + c]
            } else {
                m[(r - 1) * n + c]
            };
            worst = worst.max((mj + jm).abs());
        }
    }
    worst
}

/// Materialize the real `2d × 2d` matrix of a linear map given as a
/// closure on interleaved coordinates, by applying it to basis vectors.
/// (For certifying maps whose matrix isn't stored explicitly, like a
/// Householder chain.) Caller asserts linearity; this just samples the
/// basis.
pub fn materialize_real_matrix(f: &dyn Fn(&[f32]) -> Vec<f32>, d: usize) -> Vec<f32> {
    let n = 2 * d;
    let mut m = vec![0.0f32; n * n];
    for c in 0..n {
        let mut e = vec![0.0f32; n];
        e[c] = 1.0;
        let col = f(&e);
        assert_eq!(col.len(), n);
        for r in 0..n {
            m[r * n + c] = col[r];
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Complex multiply by constant (a + ib) as the constrained real
    /// block [[a, −b], [b, a]] per slot.
    fn cmul_const(a: f32, b: f32, z: &[f32]) -> Vec<f32> {
        let d = z.len() / 2;
        let mut out = vec![0.0f32; 2 * d];
        for i in 0..d {
            let re = z[2 * i];
            let im = z[2 * i + 1];
            out[2 * i] = a * re - b * im;
            out[2 * i + 1] = b * re + a * im;
        }
        out
    }

    fn conj(z: &[f32]) -> Vec<f32> {
        let d = z.len() / 2;
        let mut out = z.to_vec();
        for i in 0..d {
            out[2 * i + 1] = -out[2 * i + 1];
        }
        out
    }

    #[test]
    fn wirtinger_of_conjugation_is_exactly_dz_zero_dzbar_one() {
        // f(z) = z̄: u = re, v = −im.
        // u_re = 1, u_im = 0, v_re = 0, v_im = −1.
        let (dz, dzbar) = wirtinger_complex(1.0, 0.0, 0.0, -1.0);
        assert_eq!(dz, (0.0, 0.0));
        assert_eq!(dzbar, (1.0, 0.0));
    }

    #[test]
    fn wirtinger_of_abs_squared_matches_zbar_and_z() {
        // f(z) = |z|² (real output). ∂f/∂re = 2re, ∂f/∂im = 2im.
        // ∂f/∂z = ½(2re − i·2im) = re − i·im = z̄. ∂f/∂z̄ = re + i·im = z.
        let (re, im) = (0.7f32, -0.3f32);
        let (dz, dzbar) = wirtinger_from_real(2.0 * re, 2.0 * im);
        assert!((dz.0 - re).abs() < 1e-6 && (dz.1 + im).abs() < 1e-6); // z̄
        assert!((dzbar.0 - re).abs() < 1e-6 && (dzbar.1 - im).abs() < 1e-6); // z
    }

    #[test]
    fn numerical_residual_separates_holomorphic_from_not() {
        let at = vec![0.4f32, -0.2, 0.9, 0.5];
        let h = 1e-3;
        // Constrained block (complex mul): holomorphic.
        let f_holo = |z: &[f32]| cmul_const(1.3, -0.8, z);
        assert!(zbar_residual(&f_holo, &at, h) < 1e-3);
        // Conjugation: maximally non-holomorphic, residual ≈ 1.
        let f_conj = |z: &[f32]| conj(z);
        let r = zbar_residual(&f_conj, &at, h);
        assert!((r - 1.0).abs() < 1e-2, "conj residual {}", r);
        // Generic real 2×2 per slot that is NOT the constrained block:
        // scale re and im differently. Non-holomorphic.
        let f_generic = |z: &[f32]| {
            let mut out = z.to_vec();
            let d = z.len() / 2;
            for i in 0..d {
                out[2 * i] *= 2.0; // re × 2
                out[2 * i + 1] *= 0.5; // im × ½ — breaks CR
            }
            out
        };
        assert!(zbar_residual(&f_generic, &at, h) > 0.5);
    }

    #[test]
    fn structural_certificate_agrees_with_class() {
        let d = 2;
        // Complex-linear: some product of constrained blocks + slot mixing
        // done as a genuine complex matrix — build via cmul on basis.
        let m_holo = materialize_real_matrix(&|z| cmul_const(0.6, 1.1, z), d);
        assert!(complex_linearity_defect(&m_holo, d) < 1e-6);

        // Conjugation: anti-linear, NOT complex-linear.
        let m_conj = materialize_real_matrix(&|z| conj(z), d);
        assert!(complex_linearity_defect(&m_conj, d) > 1.9); // ‖MJ − JM‖ = 2
        assert!(anti_linearity_defect(&m_conj, d) < 1e-6);

        // Generic diagonal real scaling: neither.
        let m_gen = materialize_real_matrix(
            &|z| {
                let mut out = z.to_vec();
                for i in 0..z.len() / 2 {
                    out[2 * i] *= 2.0;
                    out[2 * i + 1] *= 0.5;
                }
                out
            },
            d,
        );
        assert!(complex_linearity_defect(&m_gen, d) > 1.0);
        assert!(anti_linearity_defect(&m_gen, d) > 1.0);
    }

    #[test]
    fn certificate_closed_under_composition() {
        let d = 2;
        let f1 = |z: &[f32]| cmul_const(0.3, 0.7, z);
        let f2 = |z: &[f32]| cmul_const(-1.2, 0.4, z);
        let composed = |z: &[f32]| f2(&f1(z));
        let m = materialize_real_matrix(&composed, d);
        assert!(complex_linearity_defect(&m, d) < 1e-6);
    }

    #[test]
    fn unitary_linear_state_map_is_certified_complex_linear() {
        // The Householder chain H(v_1)…H(v_k) applied to the STATE is a
        // complex-linear map. Materialize its real matrix by applying
        // the cell to basis vectors; certify with the J-commutator.
        // (As a function of the PARAMETERS v it involves conj(v) and is
        // NOT holomorphic — the advertisement is about the state map.)
        use crate::cell::{ActionId, Cell};
        use crate::state::SemanticState;
        use crate::unitary::UnitaryLinear;

        let d = 3;
        let k = 2;
        // Deterministic nontrivial reflectors.
        let mut v = vec![0.0f32; 1 * k * 2 * d];
        for (i, x) in v.iter_mut().enumerate() {
            *x = ((i as f32) * 0.37 + 0.11).sin();
        }
        let cell = UnitaryLinear {
            d,
            n_actions: 1,
            k,
            v,
            eps: 1e-9,
        };
        let apply = |z: &[f32]| -> Vec<f32> {
            let prev = SemanticState::Complex(z.to_vec());
            let mut next = SemanticState::complex_zeros(d);
            cell.forward(&prev, ActionId(0), &mut next);
            next.as_slice().to_vec()
        };
        let m = materialize_real_matrix(&apply, d);
        let defect = complex_linearity_defect(&m, d);
        assert!(
            defect < 1e-5,
            "UnitaryLinear state map should certify complex-linear; defect {}",
            defect
        );
    }
}
