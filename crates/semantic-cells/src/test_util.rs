//! Deterministic pseudo-random helpers shared across the cell tests and
//! bake-off. Extracted so every new cell test uses the SAME seed convention,
//! and the seed → data mapping never drifts across modules.
//!
//! The generator is a plain LCG — not statistical-grade, but stable across
//! runs, platforms, and Rust versions, which is exactly what test
//! reproducibility needs. For real training or evaluation, use the
//! kit's `rng::Rng` (ChaCha-based).

/// A vector of `n` deterministic reals in `[-0.5, 0.5)`, keyed on `seed`.
///
/// This is the ONE convention. Every cell test uses `seeded_uniform` (or its
/// helpers) so the "state at seed 10" is the same across `cells_real`,
/// `cells_complex`, `unitary`, `radial_gate`, and beyond.
pub fn seeded_uniform(seed: u64, n: usize) -> Vec<f32> {
    let mut st = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (st >> 32) as u32;
        let x = (bits as f32) / (u32::MAX as f32) - 0.5;
        out.push(x);
    }
    out
}

/// A vector of `n` deterministic reals approximately standard-normal, via
/// Box-Muller on `seeded_uniform`. Same seed convention.
pub fn seeded_normal(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    let mut lcg = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 32) as u32 as f32) / (u32::MAX as f32)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = lcg().max(1e-9);
        let u2 = lcg();
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * std::f32::consts::PI * u2;
        out.push(r * a.cos());
        if out.len() < n {
            out.push(r * a.sin());
        }
    }
    out
}

/// L2-normalize a vector (safe when norm ≈ 0). Handy for constructing pure
/// states with `LowRankRho::from_pure`.
pub fn normalized(mut v: Vec<f32>) -> Vec<f32> {
    let sq: f32 = v.iter().map(|x| x * x).sum();
    let n = sq.sqrt().max(1e-30);
    for x in v.iter_mut() {
        *x /= n;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_uniform_is_stable() {
        let a = seeded_uniform(42, 8);
        let b = seeded_uniform(42, 8);
        assert_eq!(a, b);
    }

    #[test]
    fn seeded_normal_is_stable() {
        let a = seeded_normal(7, 8);
        let b = seeded_normal(7, 8);
        assert_eq!(a, b);
    }

    #[test]
    fn different_seeds_disagree() {
        let a = seeded_uniform(1, 4);
        let b = seeded_uniform(2, 4);
        assert!(a != b);
    }
}
