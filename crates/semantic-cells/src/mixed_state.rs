//! Stage 3 seed: mixed-state (density-matrix) representation.
//!
//! Beyond the Stage-2 phase-proposal cells, this module seeds the density-matrix
//! reframe from our earlier conversation: state is `ρ ∈ ℂ^{d×d}`, Hermitian
//! positive semi-definite, `tr(ρ) = 1`. Mixed states dissolve the gauge
//! transport problem — the choice of ray representative disappears when the
//! primary object is ρ, and phase-invariant compatibility is just `tr(ρ_i ρ_j)`.
//!
//! ## Low-rank factorization
//!
//! Materializing full `d × d` ρ is wasteful when the effective rank is
//! low. We factor:
//!
//!   `ρ = U D U†`   with `U ∈ ℂ^{d×k}`, `D ∈ ℝ^k`, `D_i ≥ 0`, `Σ D_i = 1`
//!
//! - Storage: `2·d·k` reals for U (interleaved), `k` reals for D → `2dk + k`
//!   floats total. Compare: full ρ is `2d²` reals (Hermitian, but store all
//!   for now); at `k ≪ d`, big savings.
//! - Unitary conjugation `ρ → W ρ W†` reduces to `U → W U` — just a matrix
//!   multiply on the left factor. Cheap.
//! - Overlap `tr(ρ_1 ρ_2)`: expands via traces and is computable in
//!   `O(k_1 k_2 d)` when both are rank-factored, without materializing
//!   either ρ.
//!
//! ## What's here vs what's staged
//!
//! **Implemented (this file):**
//!   - `LowRankRho` — the storage type
//!   - Basic constructors: pure state, uniform mixture, from full ρ
//!   - Norm, trace, and simple sanity checks
//!   - `apply_unitary`: `ρ → W ρ W†` via `U → W U`
//!   - `overlap`: `tr(ρ_1 ρ_2)` in the factored form
//!
//! **Staged (next iteration):**
//!   - `SemanticState::Mixed(LowRankRho)` variant on the state enum — will
//!     require touching the `SemanticState` enum + updating the cell trait
//!     dispatch; today's cells are complex-vector only, so gating Mixed
//!     behind a separate cell family is safer.
//!   - Rank-truncation primitives (SVD-like projection to rank-k manifold)
//!   - Cell impls that consume `LowRankRho` (e.g., `MixedUnitary`)
//!   - `MixedAttention`: `tr(ρ_i ρ_j)` as the phase-invariant attention
//!     compatibility (dissolves the gauge transport problem).

/// A density matrix in low-rank factored form: `ρ = U D U†`.
///
/// - `d`: ambient Hilbert dimension.
/// - `k`: number of components (rank at most k).
/// - `u`: interleaved `(re, im)` layout, `2 * d * k` floats total, column-major
///        by k (component index is outermost). Component `c` at offset
///        `c * 2 * d`.
/// - `d_diag`: nonnegative weights, length `k`. Should sum to `≈ 1` for a
///        proper density matrix.
#[derive(Clone, Debug)]
pub struct LowRankRho {
    pub d: usize,
    pub k: usize,
    pub u: Vec<f32>,
    pub d_diag: Vec<f32>,
}

/// A conceptual full density matrix `d × d`, Hermitian. Stored row-major,
/// interleaved (re, im). Used for tests and reference implementations.
#[derive(Clone, Debug)]
pub struct DensityMatrix {
    pub d: usize,
    /// `2 * d * d` floats, row-major: `ρ[i, j]` at index `2 * (i * d + j)` (re)
    /// and `+1` (im).
    pub data: Vec<f32>,
}

impl DensityMatrix {
    pub fn zeros(d: usize) -> Self {
        Self {
            d,
            data: vec![0.0; 2 * d * d],
        }
    }

    /// Pure state ρ = |ψ⟩⟨ψ| from a complex vector ψ (interleaved).
    pub fn from_pure(psi: &[f32]) -> Self {
        let d = psi.len() / 2;
        let mut m = Self::zeros(d);
        for i in 0..d {
            let ai = psi[2 * i];
            let bi = psi[2 * i + 1];
            for j in 0..d {
                let aj = psi[2 * j];
                let bj = psi[2 * j + 1];
                // ρ[i, j] = ψ_i · conj(ψ_j) = (ai + i bi)(aj − i bj)
                //        = (ai aj + bi bj) + i (bi aj − ai bj)
                let idx = 2 * (i * d + j);
                m.data[idx] = ai * aj + bi * bj;
                m.data[idx + 1] = bi * aj - ai * bj;
            }
        }
        m
    }

    /// Trace of ρ: sum of diagonal real parts.
    pub fn trace(&self) -> f32 {
        (0..self.d).map(|i| self.data[2 * (i * self.d + i)]).sum()
    }
}

impl LowRankRho {
    /// A pure state `ρ = |ψ⟩⟨ψ|` in rank-1 form.
    pub fn from_pure(psi: &[f32]) -> Self {
        let d = psi.len() / 2;
        // Normalize ψ so tr(ρ) = ⟨ψ|ψ⟩ = 1.
        let sq: f32 = psi.iter().map(|x| x * x).sum();
        let norm = sq.sqrt().max(1e-30);
        let u: Vec<f32> = psi.iter().map(|&x| x / norm).collect();
        Self {
            d,
            k: 1,
            u,
            d_diag: vec![1.0],
        }
    }

    /// A uniform mixture over `k` given pure states (rank ≤ k).
    /// Each column of U is one normalized ψ_c.
    pub fn uniform_mixture(d: usize, pures: &[Vec<f32>]) -> Self {
        let k = pures.len();
        assert!(k > 0);
        let mut u = Vec::with_capacity(2 * d * k);
        for psi in pures {
            assert_eq!(psi.len(), 2 * d);
            let sq: f32 = psi.iter().map(|x| x * x).sum();
            let n = sq.sqrt().max(1e-30);
            for x in psi {
                u.push(x / n);
            }
        }
        let w = 1.0 / (k as f32);
        Self {
            d,
            k,
            u,
            d_diag: vec![w; k],
        }
    }

    #[inline]
    fn component(&self, c: usize) -> &[f32] {
        let off = c * 2 * self.d;
        &self.u[off..off + 2 * self.d]
    }

    /// Materialize the full ρ from the factored form. `O(k d²)` reals output.
    pub fn to_full(&self) -> DensityMatrix {
        let d = self.d;
        let mut out = DensityMatrix::zeros(d);
        for c in 0..self.k {
            let weight = self.d_diag[c];
            let uc = self.component(c);
            for i in 0..d {
                let ai = uc[2 * i];
                let bi = uc[2 * i + 1];
                for j in 0..d {
                    let aj = uc[2 * j];
                    let bj = uc[2 * j + 1];
                    // component contribution: |u_c⟩⟨u_c| entry (i, j)
                    //   = u_c[i] · conj(u_c[j])
                    let re = ai * aj + bi * bj;
                    let im = bi * aj - ai * bj;
                    let idx = 2 * (i * d + j);
                    out.data[idx] += weight * re;
                    out.data[idx + 1] += weight * im;
                }
            }
        }
        out
    }

    /// Trace: `Σ_c D_c ⟨u_c|u_c⟩`. If `u_c` are normalized, equals `Σ_c D_c`.
    pub fn trace(&self) -> f32 {
        (0..self.k)
            .map(|c| {
                let uc = self.component(c);
                let inner_sq: f32 = uc.iter().map(|x| x * x).sum();
                self.d_diag[c] * inner_sq
            })
            .sum()
    }

    /// Apply a unitary conjugation `ρ → W ρ W†`. Only the left factor U is
    /// affected: `U → W U`.
    ///
    /// `w` is a complex `d × d` matrix in interleaved row-major layout
    /// (`2 * d * d` floats). No unitarity check; passing a non-unitary `w`
    /// is allowed and simply corresponds to a non-unitary evolution.
    pub fn apply_unitary(&mut self, w: &[f32]) {
        assert_eq!(w.len(), 2 * self.d * self.d);
        let d = self.d;
        let mut new_u = vec![0.0f32; 2 * d * self.k];
        for c in 0..self.k {
            let uc = self.component(c);
            for i in 0..d {
                // (Wu)_i = Σ_j W[i, j] · u[j]  (complex)
                let mut acc_re = 0f32;
                let mut acc_im = 0f32;
                for j in 0..d {
                    let wr = w[2 * (i * d + j)];
                    let wi = w[2 * (i * d + j) + 1];
                    let ur = uc[2 * j];
                    let ui = uc[2 * j + 1];
                    // (wr + i wi)(ur + i ui) = (wr ur − wi ui) + i(wr ui + wi ur)
                    acc_re += wr * ur - wi * ui;
                    acc_im += wr * ui + wi * ur;
                }
                let off = c * 2 * d;
                new_u[off + 2 * i] = acc_re;
                new_u[off + 2 * i + 1] = acc_im;
            }
        }
        self.u = new_u;
    }

    /// Overlap `tr(ρ_1 ρ_2)` computed in the factored form, without
    /// materializing either ρ.
    ///
    /// Expansion: `tr(ρ_1 ρ_2) = Σ_{c1, c2} D1_{c1} D2_{c2} |⟨u_{c1}|u_{c2}⟩|²`.
    /// Runtime `O(k_1 · k_2 · d)`.
    pub fn overlap(&self, other: &LowRankRho) -> f32 {
        assert_eq!(self.d, other.d);
        let d = self.d;
        let mut acc = 0f32;
        for c1 in 0..self.k {
            let u1 = self.component(c1);
            for c2 in 0..other.k {
                let u2 = other.component(c2);
                // ⟨u_1|u_2⟩ = Σ_i conj(u_1[i]) · u_2[i]
                let mut ip_re = 0f32;
                let mut ip_im = 0f32;
                for i in 0..d {
                    let ar = u1[2 * i];
                    let ai = u1[2 * i + 1];
                    let br = u2[2 * i];
                    let bi = u2[2 * i + 1];
                    // conj(a) · b = (ar − i ai)(br + i bi) = (ar br + ai bi) + i(ar bi − ai br)
                    ip_re += ar * br + ai * bi;
                    ip_im += ar * bi - ai * br;
                }
                let mag_sq = ip_re * ip_re + ip_im * ip_im;
                acc += self.d_diag[c1] * other.d_diag[c2] * mag_sq;
            }
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn pure_state_has_unit_trace() {
        let d = 5;
        let psi = crate::test_util::seeded_uniform(1, 2 * d);
        let rho = LowRankRho::from_pure(&psi);
        assert!((rho.trace() - 1.0).abs() < 1e-5, "trace {}", rho.trace());
    }

    #[test]
    fn uniform_mixture_has_unit_trace() {
        let d = 4;
        let pures = vec![crate::test_util::seeded_uniform(2, 2 * d), crate::test_util::seeded_uniform(3, 2 * d), crate::test_util::seeded_uniform(4, 2 * d)];
        let rho = LowRankRho::uniform_mixture(d, &pures);
        assert!((rho.trace() - 1.0).abs() < 1e-5, "trace {}", rho.trace());
    }

    #[test]
    fn low_rank_matches_full_pure() {
        // For a pure state, low-rank ρ and DensityMatrix::from_pure must agree.
        let d = 4;
        let psi = crate::test_util::seeded_uniform(10, 2 * d);
        let sq: f32 = psi.iter().map(|x| x * x).sum();
        let norm = sq.sqrt();
        let psi_n: Vec<f32> = psi.iter().map(|x| x / norm).collect();

        let low = LowRankRho::from_pure(&psi_n);
        let full_from_low = low.to_full();
        let full_from_pure = DensityMatrix::from_pure(&psi_n);

        for (a, b) in full_from_low.data.iter().zip(&full_from_pure.data) {
            assert!(
                (a - b).abs() < 1e-4,
                "mismatch: low-rank {} vs pure {}",
                a,
                b
            );
        }
    }

    #[test]
    fn overlap_pure_states_matches_squared_inner_product() {
        // For pure |ψ_1⟩⟨ψ_1| and |ψ_2⟩⟨ψ_2|, tr(ρ_1 ρ_2) = |⟨ψ_1|ψ_2⟩|².
        let d = 3;
        let psi1 = crate::test_util::seeded_uniform(20, 2 * d);
        let psi2 = crate::test_util::seeded_uniform(21, 2 * d);
        let sq1: f32 = psi1.iter().map(|x| x * x).sum();
        let sq2: f32 = psi2.iter().map(|x| x * x).sum();
        let n1 = sq1.sqrt();
        let n2 = sq2.sqrt();
        let p1: Vec<f32> = psi1.iter().map(|x| x / n1).collect();
        let p2: Vec<f32> = psi2.iter().map(|x| x / n2).collect();

        let rho1 = LowRankRho::from_pure(&p1);
        let rho2 = LowRankRho::from_pure(&p2);
        let ov = rho1.overlap(&rho2);

        // Reference: |⟨ψ_1|ψ_2⟩|²
        let mut ip_re = 0f32;
        let mut ip_im = 0f32;
        for i in 0..d {
            let ar = p1[2 * i];
            let ai = p1[2 * i + 1];
            let br = p2[2 * i];
            let bi = p2[2 * i + 1];
            ip_re += ar * br + ai * bi;
            ip_im += ar * bi - ai * br;
        }
        let mag_sq = ip_re * ip_re + ip_im * ip_im;

        assert!((ov - mag_sq).abs() < 1e-4, "overlap {} vs {}", ov, mag_sq);
    }

    #[test]
    fn unitary_conjugation_preserves_trace() {
        // ρ → W ρ W† preserves trace for any W (regardless of unitarity).
        // Wait — it does NOT preserve trace unless W is unitary. Use an actual
        // unitary here.
        let d = 3;
        let psi = crate::test_util::seeded_uniform(30, 2 * d);
        let sq: f32 = psi.iter().map(|x| x * x).sum();
        let norm = sq.sqrt();
        let psi_n: Vec<f32> = psi.iter().map(|x| x / norm).collect();
        let mut rho = LowRankRho::from_pure(&psi_n);
        let tr_before = rho.trace();

        // Construct an actual unitary via ComplexRotation on the diagonal:
        // W = diag(e^{i θ_1}, …, e^{i θ_d}) in row-major (2d²) layout.
        let thetas = [0.1_f32, -0.7, 1.4];
        let mut w = vec![0f32; 2 * d * d];
        for i in 0..d {
            let c = thetas[i].cos();
            let s = thetas[i].sin();
            let idx = 2 * (i * d + i);
            w[idx] = c;
            w[idx + 1] = s;
        }
        rho.apply_unitary(&w);
        let tr_after = rho.trace();
        assert!(
            (tr_before - tr_after).abs() < 1e-4,
            "trace changed: {} → {}",
            tr_before,
            tr_after
        );
    }

    #[test]
    fn overlap_preserved_under_shared_unitary() {
        // If both ρ_1 and ρ_2 are conjugated by the SAME unitary W, their
        // overlap is preserved: tr(W ρ_1 W† W ρ_2 W†) = tr(W ρ_1 ρ_2 W†) = tr(ρ_1 ρ_2).
        // This is a physically load-bearing property.
        let d = 4;
        let p1 = {
            let x = crate::test_util::seeded_uniform(40, 2 * d);
            let n = x.iter().map(|q| q * q).sum::<f32>().sqrt();
            x.iter().map(|q| q / n).collect::<Vec<_>>()
        };
        let p2 = {
            let x = crate::test_util::seeded_uniform(41, 2 * d);
            let n = x.iter().map(|q| q * q).sum::<f32>().sqrt();
            x.iter().map(|q| q / n).collect::<Vec<_>>()
        };
        let rho1 = LowRankRho::from_pure(&p1);
        let rho2 = LowRankRho::from_pure(&p2);
        let ov_before = rho1.overlap(&rho2);

        // Same diagonal unitary as above
        let thetas: [f32; 4] = [0.31, -0.55, 0.9, 1.23];
        let mut w = vec![0f32; 2 * d * d];
        for i in 0..d {
            let c = thetas[i].cos();
            let s = thetas[i].sin();
            let idx = 2 * (i * d + i);
            w[idx] = c;
            w[idx + 1] = s;
        }
        let mut rho1p = rho1.clone();
        let mut rho2p = rho2.clone();
        rho1p.apply_unitary(&w);
        rho2p.apply_unitary(&w);
        let ov_after = rho1p.overlap(&rho2p);

        assert!(
            (ov_before - ov_after).abs() < 1e-4,
            "overlap not preserved: {} → {}",
            ov_before,
            ov_after
        );
    }
}

// -----------------------------------------------------------------------------
// MixedUnitary — Cell that operates on `SemanticState::Mixed`.
//
// Update: ρ → W_a ρ W_a†, where W_a is a per-action complex unitary. Because
// `LowRankRho` stores ρ = U D U†, the operation reduces to U → W_a U — just a
// left-multiply on the U factor. D is untouched, so trace and rank are
// preserved.
//
// Storage: per action, a full `d × d` complex matrix laid out row-major with
// interleaved (re, im). No unitarity constraint is enforced at storage
// time — the caller can initialize W_a from a Householder product, an SVD,
// or (for tests) any invertible matrix. The action space is implicit in the
// caller — MixedUnitary just multiplies by the currently-selected W_a.
//
// Backward: derivatives with respect to the U factor and to W_a. Handled via
// the tape for both parts; the operation is `U_new[c, i] = Σ_j W_a[i, j] U[c, j]`
// per component c, which is straightforward to lay out.
// -----------------------------------------------------------------------------

use crate::cell::{ActionId, Cell, TrainableCell};
use crate::state::{SemanticState, StateKind};
use crate::tape_ext::Tape;

/// Cell operating on `SemanticState::Mixed`: applies a per-action unitary
/// conjugation to the density matrix.
pub struct MixedUnitary {
    pub d: usize,
    pub n_actions: usize,
    /// Per-action `d × d` complex matrix, row-major interleaved (re, im).
    /// Layout: `[n_actions][d][d][2]`; total size `2 * n_actions * d * d`.
    /// Entry `W_a[i, j]` lives at offset `a * 2 * d * d + 2 * (i * d + j)`.
    pub w: Vec<f32>,
}

pub struct MixedUnitaryGrads {
    pub w: Vec<f32>,
}

impl MixedUnitary {
    #[inline]
    fn w_of(&self, action: usize) -> &[f32] {
        let off = action * 2 * self.d * self.d;
        &self.w[off..off + 2 * self.d * self.d]
    }
}

impl Cell for MixedUnitary {
    fn state_kind(&self) -> StateKind {
        StateKind::Mixed
    }
    fn semantic_dim(&self) -> usize {
        self.d
    }
    fn n_actions(&self) -> usize {
        self.n_actions
    }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
        let a = action.0 as usize;
        let rho_prev = prev.as_mixed().expect("MixedUnitary::forward: prev must be Mixed");
        let rho_next = next
            .as_mixed_mut()
            .expect("MixedUnitary::forward: next must be Mixed");
        // Copy structure (rank, weights) to next, then U ← W U component-wise.
        rho_next.d = rho_prev.d;
        rho_next.k = rho_prev.k;
        rho_next.d_diag = rho_prev.d_diag.clone();
        rho_next.u = vec![0.0f32; 2 * self.d * rho_prev.k];
        let w = self.w_of(a);
        for c in 0..rho_prev.k {
            let src_off = c * 2 * self.d;
            let dst_off = c * 2 * self.d;
            for i in 0..self.d {
                let mut acc_re = 0f32;
                let mut acc_im = 0f32;
                for j in 0..self.d {
                    let wr = w[2 * (i * self.d + j)];
                    let wi = w[2 * (i * self.d + j) + 1];
                    let ur = rho_prev.u[src_off + 2 * j];
                    let ui = rho_prev.u[src_off + 2 * j + 1];
                    acc_re += wr * ur - wi * ui;
                    acc_im += wr * ui + wi * ur;
                }
                rho_next.u[dst_off + 2 * i] = acc_re;
                rho_next.u[dst_off + 2 * i + 1] = acc_im;
            }
        }
    }
}

impl TrainableCell for MixedUnitary {
    type Grads = MixedUnitaryGrads;

    fn new_grads(&self) -> Self::Grads {
        MixedUnitaryGrads {
            w: vec![0.0; self.w.len()],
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
        // Backward via tape mirror. Same discipline as UnitaryLinear.
        let a = action.0 as usize;
        let rho_prev = prev.as_mixed().expect("MixedUnitary::backward: prev must be Mixed");
        let k = rho_prev.k;
        let d = self.d;
        assert_eq!(d_next.len(), 2 * d * k);
        assert_eq!(d_prev.len(), 2 * d * k);

        let mut tape = Tape::new();
        let u_nodes: Vec<usize> = rho_prev.u.iter().map(|&x| tape.leaf(x)).collect();
        let w_nodes: Vec<usize> = self.w_of(a).iter().map(|&x| tape.leaf(x)).collect();

        let mut out_nodes = Vec::with_capacity(2 * d * k);
        for c in 0..k {
            let src_off = c * 2 * d;
            for i in 0..d {
                let mut acc_re = tape.leaf(0.0);
                let mut acc_im = tape.leaf(0.0);
                for j in 0..d {
                    let wr = w_nodes[2 * (i * d + j)];
                    let wi = w_nodes[2 * (i * d + j) + 1];
                    let ur = u_nodes[src_off + 2 * j];
                    let ui = u_nodes[src_off + 2 * j + 1];
                    // (wr + i wi)(ur + i ui) = (wr ur − wi ui) + i(wr ui + wi ur)
                    let p1 = tape.mul(wr, ur);
                    let p2 = tape.mul(wi, ui);
                    let re_term = tape.sub(p1, p2);
                    let p3 = tape.mul(wr, ui);
                    let p4 = tape.mul(wi, ur);
                    let im_term = tape.add(p3, p4);
                    acc_re = tape.add(acc_re, re_term);
                    acc_im = tape.add(acc_im, im_term);
                }
                out_nodes.push(acc_re);
                out_nodes.push(acc_im);
            }
        }
        // L = Σ_i d_next[i] · out[i]
        let mut l = tape.leaf(0.0);
        for i in 0..(2 * d * k) {
            let p = tape.leaf(d_next[i]);
            let po = tape.mul(p, out_nodes[i]);
            l = tape.add(l, po);
        }
        let g = tape.backward(l);

        for i in 0..(2 * d * k) {
            d_prev[i] += g[u_nodes[i]];
        }
        let w_off = a * 2 * d * d;
        for i in 0..(2 * d * d) {
            grads.w[w_off + i] += g[w_nodes[i]];
        }
    }

    fn forward_on_tape(
        &self,
        tape: &mut Tape,
        prev_nodes: &[usize],
        action: ActionId,
    ) -> Vec<usize> {
        // prev_nodes are the U factor (2dk floats); MixedUnitary produces
        // 2dk output nodes. The tape doesn't see rank explicitly, but it can
        // be inferred as prev_nodes.len() / (2 * d).
        let a = action.0 as usize;
        let d = self.d;
        let k = prev_nodes.len() / (2 * d);
        let w_nodes: Vec<usize> = self.w_of(a).iter().map(|&x| tape.leaf(x)).collect();

        let mut out_nodes = Vec::with_capacity(2 * d * k);
        for c in 0..k {
            let src_off = c * 2 * d;
            for i in 0..d {
                let mut acc_re = tape.leaf(0.0);
                let mut acc_im = tape.leaf(0.0);
                for j in 0..d {
                    let wr = w_nodes[2 * (i * d + j)];
                    let wi = w_nodes[2 * (i * d + j) + 1];
                    let ur = prev_nodes[src_off + 2 * j];
                    let ui = prev_nodes[src_off + 2 * j + 1];
                    let p1 = tape.mul(wr, ur);
                    let p2 = tape.mul(wi, ui);
                    let re_term = tape.sub(p1, p2);
                    let p3 = tape.mul(wr, ui);
                    let p4 = tape.mul(wi, ur);
                    let im_term = tape.add(p3, p4);
                    acc_re = tape.add(acc_re, re_term);
                    acc_im = tape.add(acc_im, im_term);
                }
                out_nodes.push(acc_re);
                out_nodes.push(acc_im);
            }
        }
        out_nodes
    }
}

#[cfg(test)]
mod mixed_unitary_tests {
    use super::*;
    use crate::test_util::seeded_uniform;

    /// Build a unit-diagonal complex matrix (rotates each dim by a phase).
    fn diag_phase_w(d: usize, thetas: &[f32]) -> Vec<f32> {
        let mut w = vec![0f32; 2 * d * d];
        for i in 0..d {
            let c = thetas[i].cos();
            let s = thetas[i].sin();
            let idx = 2 * (i * d + i);
            w[idx] = c;
            w[idx + 1] = s;
        }
        w
    }

    #[test]
    fn diag_unitary_preserves_trace() {
        let d = 3;
        let thetas = [0.1f32, -0.7, 1.4];
        let w_single = diag_phase_w(d, &thetas);
        let cell = MixedUnitary {
            d,
            n_actions: 1,
            w: w_single,
        };

        let psi = seeded_uniform(1, 2 * d);
        let prev = SemanticState::mixed_pure(&psi);
        let mut next = prev.clone(); // scratch of same shape
        let tr_before = prev.norm();
        cell.forward(&prev, ActionId(0), &mut next);
        let tr_after = next.norm();
        assert!(
            (tr_before - tr_after).abs() < 1e-4,
            "trace drift: {} → {}",
            tr_before,
            tr_after,
        );
    }

    #[test]
    fn shared_unitary_preserves_overlap() {
        // Same W applied to two ρ's preserves tr(ρ_1 ρ_2). This is the load-
        // bearing property; MixedUnitary must maintain it exactly.
        let d = 3;
        let thetas = [0.31f32, -0.55, 0.9];
        let w = diag_phase_w(d, &thetas);
        let cell = MixedUnitary { d, n_actions: 1, w };

        let p1 = crate::test_util::normalized(seeded_uniform(10, 2 * d));
        let p2 = crate::test_util::normalized(seeded_uniform(11, 2 * d));
        let rho1_state = SemanticState::mixed_pure(&p1);
        let rho2_state = SemanticState::mixed_pure(&p2);
        let ov_before = rho1_state
            .as_mixed()
            .unwrap()
            .overlap(rho2_state.as_mixed().unwrap());

        let mut rho1p = rho1_state.clone();
        let mut rho2p = rho2_state.clone();
        cell.forward(&rho1_state, ActionId(0), &mut rho1p);
        cell.forward(&rho2_state, ActionId(0), &mut rho2p);
        let ov_after = rho1p.as_mixed().unwrap().overlap(rho2p.as_mixed().unwrap());

        assert!(
            (ov_before - ov_after).abs() < 1e-4,
            "overlap not preserved: {} → {}",
            ov_before,
            ov_after,
        );
    }

    #[test]
    fn grad_matches_tape_oracle() {
        // check_trainable_cell against the tape mirror. State is a rank-1
        // pure ψ, cell has one action with a random (not necessarily
        // unitary) W.
        let d = 3;
        let cell = MixedUnitary {
            d,
            n_actions: 2,
            w: seeded_uniform(20, 2 * 2 * d * d),
        };
        let psi = seeded_uniform(21, 2 * d);
        let state = SemanticState::mixed_pure(&psi);
        let probe = seeded_uniform(22, 2 * d); // rank-1: 2dk = 2d
        let err = crate::cell::check_trainable_cell(&cell, &state, ActionId(1), &probe);
        assert!(err < 5e-3, "MixedUnitary grad worst {}", err);
    }
}
