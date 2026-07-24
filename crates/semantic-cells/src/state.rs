//! Semantic state representations.
//!
//! Two families:
//!
//! - **Vector states** — `Real(Vec<f32>)` and `Complex(Vec<f32>)`. Complex is
//!   stored as interleaved (re, im, re, im, ...), so a Real state of length
//!   2d can be reinterpreted as a Complex state of dim d without moving data.
//! - **Mixed state** — `Mixed(LowRankRho)` for density-matrix representation.
//!   ρ = U D U† with U ∈ ℂ^{d×k}, k ≪ d for tractable storage.

use crate::mixed_state::LowRankRho;

/// The concrete state a cell carries between paired positions.
#[derive(Clone, Debug)]
pub enum SemanticState {
    /// Real vector of dimension d.
    Real(Vec<f32>),
    /// Complex vector of dimension d, stored as 2d interleaved (re, im) pairs.
    /// Total .len() = 2 * complex_dim.
    Complex(Vec<f32>),
    /// Density matrix ρ in low-rank factored form.
    Mixed(LowRankRho),
}

impl SemanticState {
    pub fn real_zeros(d: usize) -> Self {
        SemanticState::Real(vec![0.0; d])
    }

    pub fn complex_zeros(d: usize) -> Self {
        SemanticState::Complex(vec![0.0; 2 * d])
    }

    /// A pure Mixed state `ρ = |ψ⟩⟨ψ|` from a Complex `ψ`.
    pub fn mixed_pure(psi: &[f32]) -> Self {
        SemanticState::Mixed(LowRankRho::from_pure(psi))
    }

    /// Physical scalar count. For `Real`/`Complex`, the vector length. For
    /// `Mixed`, the size of the U factor (`2dk`) — the D weights are carried
    /// separately and don't participate in the flat-slice gradient path.
    pub fn scalar_len(&self) -> usize {
        match self {
            SemanticState::Real(v) => v.len(),
            SemanticState::Complex(v) => v.len(),
            SemanticState::Mixed(rho) => 2 * rho.d * rho.k,
        }
    }

    /// Semantic dimension: real scalars if Real, complex slots if Complex,
    /// Hilbert dimension if Mixed.
    pub fn semantic_dim(&self) -> usize {
        match self {
            SemanticState::Real(v) => v.len(),
            SemanticState::Complex(v) => v.len() / 2,
            SemanticState::Mixed(rho) => rho.d,
        }
    }

    /// Borrow the underlying flat float buffer. For `Mixed` this is the U
    /// factor only (2dk floats); D weights are inspected separately via the
    /// contained `LowRankRho`.
    pub fn as_slice(&self) -> &[f32] {
        match self {
            SemanticState::Real(v) => v.as_slice(),
            SemanticState::Complex(v) => v.as_slice(),
            SemanticState::Mixed(rho) => rho.u.as_slice(),
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        match self {
            SemanticState::Real(v) => v.as_mut_slice(),
            SemanticState::Complex(v) => v.as_mut_slice(),
            SemanticState::Mixed(rho) => rho.u.as_mut_slice(),
        }
    }

    /// Access the contained `LowRankRho` if this is a `Mixed` state.
    pub fn as_mixed(&self) -> Option<&LowRankRho> {
        match self {
            SemanticState::Mixed(rho) => Some(rho),
            _ => None,
        }
    }

    pub fn as_mixed_mut(&mut self) -> Option<&mut LowRankRho> {
        match self {
            SemanticState::Mixed(rho) => Some(rho),
            _ => None,
        }
    }

    /// Euclidean norm for vector states; for Mixed, `tr(ρ)` (which is the
    /// natural norm — should be ≈ 1 for a proper density matrix).
    ///
    /// Note the semantic difference: for Real/Complex, `norm()` measures
    /// state magnitude that unitary evolution preserves; for Mixed, `tr(ρ)`
    /// is what's preserved under unitary conjugation. Both are the correct
    /// invariant for their respective state kind.
    pub fn norm(&self) -> f32 {
        match self {
            SemanticState::Real(v) | SemanticState::Complex(v) => {
                v.iter().map(|x| x * x).sum::<f32>().sqrt()
            }
            SemanticState::Mixed(rho) => rho.trace(),
        }
    }
}

/// Kind marker independent of dimension, useful for cell / bake-off dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateKind {
    Real,
    Complex,
    Mixed,
}

impl SemanticState {
    pub fn kind(&self) -> StateKind {
        match self {
            SemanticState::Real(_) => StateKind::Real,
            SemanticState::Complex(_) => StateKind::Complex,
            SemanticState::Mixed(_) => StateKind::Mixed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_matches_between_kinds() {
        // A Real state [a, b] and a Complex state a+ib should have equal norms.
        let r = SemanticState::Real(vec![0.6, 0.8]);
        let c = SemanticState::Complex(vec![0.6, 0.8]);
        assert!((r.norm() - c.norm()).abs() < 1e-6);
        assert!((r.norm() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn dimension_bookkeeping() {
        let r = SemanticState::real_zeros(16);
        assert_eq!(r.semantic_dim(), 16);
        assert_eq!(r.scalar_len(), 16);

        let c = SemanticState::complex_zeros(16);
        assert_eq!(c.semantic_dim(), 16);
        assert_eq!(c.scalar_len(), 32);
    }

    #[test]
    fn mixed_state_has_unit_trace_norm() {
        // norm() for Mixed returns trace, which is 1 for a properly normalized ρ.
        let d = 4;
        let psi = crate::test_util::seeded_uniform(1, 2 * d);
        let mixed = SemanticState::mixed_pure(&psi);
        assert_eq!(mixed.kind(), StateKind::Mixed);
        assert_eq!(mixed.semantic_dim(), d);
        assert!(
            (mixed.norm() - 1.0).abs() < 1e-5,
            "trace {} not 1",
            mixed.norm()
        );
    }

    #[test]
    fn mixed_as_slice_returns_u_factor() {
        let d = 3;
        let psi = crate::test_util::seeded_uniform(2, 2 * d);
        let mixed = SemanticState::mixed_pure(&psi);
        // For rank-1, U is a single column of length 2d.
        assert_eq!(mixed.as_slice().len(), 2 * d);
    }
}
