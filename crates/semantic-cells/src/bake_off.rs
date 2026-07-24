//! Gradient-transport bake-off (femto Experiment 1 reproduced in Rust).
//!
//! Runs each cell for T ∈ {1, 4, 16, 64, 256} steps from a random initial state, computes
//! ‖∂L/∂s_0‖ / ‖probe‖ for a random probe L = ⟨probe, s_T⟩, over `n_seeds` seeds. Reports
//! median, p10, p90.
//!
//! Expected numbers (from GPT's Python run in float64):
//!     T=1     T=4     T=16    T=64    T=256
//!   plain   .706   .427   .236   .117   .056
//!   leaky.1 .902   .692   .395   .184   .075
//!   leaky.01.990   .961   .856   .601   .311
//!   resid.1 1.00   1.04   1.47   3.93  15.4
//!   rmsres.11.03   1.04   1.06   1.02   1.05     (p10/p90: .54/2.4 at T=256)
//!   c_rot   1.00   1.00   1.00   1.00   1.00     (zero variance)
//!
//! Our f32 reproduction should track these to ~1 sigfig on the medians; the
//! complex-rotation median should still be exactly 1.0 with zero variance.

use crate::cell::{probe_gradient, ActionId, TrainableCell};
use crate::cells_complex::ComplexRotation;
use crate::cells_real::{Leaky, PlainTanh, Residual, RmsResidual};
use crate::state::{SemanticState, StateKind};
use crate::unitary::UnitaryLinear;

/// A single row in the bake-off table.
#[derive(Clone, Debug)]
pub struct BakeOffRow {
    pub variant: String,
    pub results_by_depth: Vec<DepthStats>,
}

#[derive(Clone, Debug)]
pub struct DepthStats {
    pub depth: usize,
    pub median: f32,
    pub p10: f32,
    pub p90: f32,
    pub n_seeds: usize,
}

/// Run one variant at one depth over multiple seeds.
fn run_variant_depth<C, F>(
    cell_of_seed: F,
    make_state: fn(usize) -> SemanticState,
    depth: usize,
    n_seeds: usize,
    d: usize,
) -> DepthStats
where
    C: TrainableCell,
    F: Fn(u64) -> C,
{
    let mut ratios: Vec<f32> = Vec::with_capacity(n_seeds);
    for seed in 0..n_seeds as u64 {
        let cell = cell_of_seed(seed);
        let init = make_state(d);
        let ratio = run_one_probe(&cell, init, depth, seed);
        ratios.push(ratio);
    }
    depth_stats(ratios, depth)
}

/// One (cell, initial-state, depth, seed) → gradient norm ratio, using the
/// bake-off's fixed generator conventions (seeds 10_000+seed for init,
/// 20_000+seed for probe).
///
/// Callers must supply the initial-state container of the right kind; the
/// contents get overwritten with a seeded random draw.
fn run_one_probe<C: TrainableCell>(
    cell: &C,
    init: SemanticState,
    depth: usize,
    seed: u64,
) -> f32 {
    let init = fill_random(init, 10_000 + seed);
    let actions: Vec<ActionId> = (0..depth).map(|_| ActionId(0)).collect();
    let probe = randn(init.scalar_len(), 20_000 + seed);
    let probe_norm = probe.iter().map(|x| x * x).sum::<f32>().sqrt();
    let d_s0 = probe_gradient(cell, &init, &actions, &probe);
    let g_norm = d_s0.iter().map(|x| x * x).sum::<f32>().sqrt();
    g_norm / probe_norm
}

/// Take a list of per-seed ratios and produce a DepthStats. Extracted so both
/// the closure-based `run_variant_depth` and the trait-based
/// `run_factory_depth` collapse to the same tabulation.
fn depth_stats(mut ratios: Vec<f32>, depth: usize) -> DepthStats {
    let n_seeds = ratios.len();
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = ratios[n_seeds / 2];
    let p10 = ratios[(n_seeds as f32 * 0.10) as usize];
    let p90 = ratios[((n_seeds - 1) as f32 * 0.90) as usize];
    DepthStats { depth, median, p10, p90, n_seeds }
}

/// Simple deterministic normal-ish sequence, seeded, for reproducibility across runs.
/// Box-Muller from a linear-congruential uniform stream — not statistical-grade, but
/// enough to give real seed variation for the bake-off.
fn randn(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    let mut lcg = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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

fn fill_random(mut s: SemanticState, seed: u64) -> SemanticState {
    let n = s.scalar_len();
    let vs = randn(n, seed);
    s.as_mut_slice().copy_from_slice(&vs);
    s
}

/// Generate an orthogonal d×d matrix from a QR of random data. Sign-canonicalized so
/// seeded reflections don't randomize the sign convention. Matches femto_grad.py's
/// `orthogonal(d, seed)` function.
fn seeded_orthogonal(d: usize, seed: u64) -> Vec<f32> {
    let a = randn(d * d, seed);
    let (q, _r) = qr_householder(&a, d);
    q
}

/// Numerically-stable Householder QR of a d×d matrix stored row-major.
/// Returns (Q, R) with Q d×d orthogonal, R d×d upper triangular. Both row-major.
///
/// Straightforward implementation — not tuned. Sufficient for d ≤ 128 in the bake-off.
fn qr_householder(a_in: &[f32], d: usize) -> (Vec<f32>, Vec<f32>) {
    let mut a = a_in.to_vec();
    // Q as identity, then multiply by Householder reflectors on the right.
    let mut q = vec![0.0f32; d * d];
    for i in 0..d { q[i*d + i] = 1.0; }

    for k in 0..d - 1 {
        // x = a[k..d, k]
        let mut norm_x2 = 0.0f32;
        for i in k..d {
            let v = a[i * d + k];
            norm_x2 += v * v;
        }
        let norm_x = norm_x2.sqrt();
        if norm_x < 1e-12 {
            continue;
        }
        // v = x - sign(x[0]) * ||x|| e_0 restricted to (k..d)
        let sign = if a[k * d + k] >= 0.0 { 1.0 } else { -1.0 };
        let mut v = vec![0.0f32; d - k];
        for i in 0..d - k {
            v[i] = a[(k + i) * d + k];
        }
        v[0] += sign * norm_x;
        let v_norm2: f32 = v.iter().map(|x| x * x).sum();
        if v_norm2 < 1e-18 { continue; }
        let two_over = 2.0 / v_norm2;

        // Apply H = I - 2 v v^T / (v^T v) to A[k.., k..] and to Q[.., k..].
        for j in k..d {
            let mut dot = 0.0f32;
            for i in 0..d - k {
                dot += v[i] * a[(k + i) * d + j];
            }
            let coef = two_over * dot;
            for i in 0..d - k {
                a[(k + i) * d + j] -= coef * v[i];
            }
        }
        for j in 0..d {
            let mut dot = 0.0f32;
            for i in 0..d - k {
                dot += v[i] * q[j * d + (k + i)];
            }
            let coef = two_over * dot;
            for i in 0..d - k {
                q[j * d + (k + i)] -= coef * v[i];
            }
        }
    }

    // Sign canonicalization: multiply each column of Q by sign(diag(R)) so seed-dependent
    // reflection is removed (matches femto_grad.py's `signs = torch.sign(torch.diag(r))`).
    for k in 0..d {
        let s = if a[k * d + k] >= 0.0 { 1.0 } else { -1.0 };
        if s < 0.0 {
            for i in 0..d {
                q[i * d + k] = -q[i * d + k];
            }
            for j in 0..d {
                a[k * d + j] = -a[k * d + j];
            }
        }
    }

    (q, a)
}

/// Run the full bake-off table using the default factory list.
pub fn run_bake_off(d: usize, n_seeds: usize, depths: &[usize]) -> Vec<BakeOffRow> {
    run_bake_off_via_factories(&default_factories(), d, n_seeds, depths)
}


/// Format the bake-off table as text (mirrors femto_grad.py's print layout).
pub fn format_table(rows: &[BakeOffRow]) -> String {
    let mut out = String::new();
    out.push_str("gradient norm ratio ||dL/ds0|| / ||probe|| (median [p10,p90])\n");
    let variant_col = 22;
    let cell_col = 25;
    out.push_str(&format!("{:width$}", "variant", width = variant_col));
    if let Some(row) = rows.first() {
        for stat in &row.results_by_depth {
            let header = format!("T={}", stat.depth);
            out.push_str(&format!("{:>width$}", header, width = cell_col));
        }
    }
    out.push('\n');
    for row in rows {
        out.push_str(&format!("{:width$}", row.variant, width = variant_col));
        for stat in &row.results_by_depth {
            let cell = format!("{:>8.2e} [{:>6.1e},{:>6.1e}]",
                stat.median, stat.p10, stat.p90);
            out.push_str(&format!("{:>width$}", cell, width = cell_col));
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_orthogonal_is_orthogonal() {
        let d = 8;
        let q = seeded_orthogonal(d, 42);
        // Check Q Q^T = I
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0f32;
                for k in 0..d {
                    acc += q[i * d + k] * q[j * d + k];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((acc - expected).abs() < 1e-4, "Q Q^T at ({},{}) = {}", i, j, acc);
            }
        }
    }

    #[test]
    fn complex_rotation_bake_off_row_is_flat_at_one() {
        // The load-bearing check: at all depths, complex_rotation should give exactly 1.0.
        let d = 8;
        let depths = [1, 4, 16, 64];
        let n_seeds = 8;
        let row = BakeOffRow {
            variant: "complex_rotation".into(),
            results_by_depth: depths.iter().map(|&depth| {
                run_variant_depth(
                    |seed| {
                        let u = randn(d, 30_000 + seed);
                        let theta: Vec<f32> = u.iter().map(|x| {
                            let two_pi = 2.0 * std::f32::consts::PI;
                            let mut w = x.rem_euclid(two_pi);
                            if w > std::f32::consts::PI { w -= two_pi; }
                            w
                        }).collect();
                        ComplexRotation { d, n_actions: 1, theta }
                    },
                    SemanticState::complex_zeros,
                    depth,
                    n_seeds,
                    d,
                )
            }).collect(),
        };
        for s in &row.results_by_depth {
            // Allow tiny float slop, not much
            assert!((s.median - 1.0).abs() < 1e-4,
                "depth {} median {} not 1.0", s.depth, s.median);
            assert!((s.p10 - s.p90).abs() < 1e-4,
                "depth {} p10-p90 spread {} nonzero", s.depth, (s.p10 - s.p90).abs());
        }
    }

    #[test]
    fn plain_tanh_bake_off_row_decays() {
        // plain should decay through depth.
        let d = 8;
        let depths = [1, 4, 16];
        let n_seeds = 8;
        let row = BakeOffRow {
            variant: "plain".into(),
            results_by_depth: depths.iter().map(|&depth| {
                run_variant_depth(
                    |seed| PlainTanh {
                        d,
                        n_actions: 1,
                        w: seeded_orthogonal(d, seed),
                    },
                    SemanticState::real_zeros,
                    depth,
                    n_seeds,
                    d,
                )
            }).collect(),
        };
        let m1 = row.results_by_depth[0].median;
        let m4 = row.results_by_depth[1].median;
        let m16 = row.results_by_depth[2].median;
        assert!(m4 < m1, "plain T=4 median {} should be < T=1 median {}", m4, m1);
        assert!(m16 < m4, "plain T=16 median {} should be < T=4 median {}", m16, m4);
    }
}

// -----------------------------------------------------------------------------
// CellFactory pattern: adding a new bake-off row is one small struct + one
// line in a factory list, rather than a 20-line row block.
//
// The trait boundary is object-safe (returns a scalar), so a heterogeneous
// `Vec<Box<dyn CellFactory>>` fold works and the trait doesn't need to leak
// the associated `Grads` type.
// -----------------------------------------------------------------------------

/// Build + run one bake-off probe. One impl per bake-off row.
pub trait CellFactory {
    /// Row label. Free-form string, printed in the table.
    fn name(&self) -> &str;

    /// Run one probe: build a cell keyed on `seed`, roll it out for `depth`
    /// steps from a seeded initial state, and return the gradient-norm
    /// ratio `‖∂L/∂s_0‖ / ‖probe‖`.
    ///
    /// Contract: this method OWNS the seeding convention. It must call
    /// `run_one_probe` with an initial-state container of the right kind so
    /// the state is drawn from the shared random stream.
    fn one_probe(&self, d: usize, depth: usize, seed: u64) -> f32;
}

/// Run one row via a factory across `n_seeds` seeds and one depth.
fn run_factory_depth(fac: &dyn CellFactory, d: usize, depth: usize, n_seeds: usize) -> DepthStats {
    let ratios: Vec<f32> = (0..n_seeds as u64).map(|seed| fac.one_probe(d, depth, seed)).collect();
    depth_stats(ratios, depth)
}

/// Run the bake-off table using a heterogeneous factory list.
pub fn run_bake_off_via_factories(
    factories: &[Box<dyn CellFactory>],
    d: usize,
    n_seeds: usize,
    depths: &[usize],
) -> Vec<BakeOffRow> {
    factories
        .iter()
        .map(|fac| BakeOffRow {
            variant: fac.name().into(),
            results_by_depth: depths
                .iter()
                .map(|&depth| run_factory_depth(fac.as_ref(), d, depth, n_seeds))
                .collect(),
        })
        .collect()
}

// -----------------------------------------------------------------------------
// Per-cell factories.
//
// Each is a small struct that owns any per-row config (like `g` for leaky, or
// `alpha` for residual). Adding a new row = adding a struct like these plus
// one line in the `default_factories` list below.
// -----------------------------------------------------------------------------

pub struct PlainTanhFactory;
impl CellFactory for PlainTanhFactory {
    fn name(&self) -> &str { "plain" }
    fn one_probe(&self, d: usize, depth: usize, seed: u64) -> f32 {
        let cell = PlainTanh {
            d,
            n_actions: 1,
            w: seeded_orthogonal(d, seed),
        };
        run_one_probe(&cell, SemanticState::real_zeros(d), depth, seed)
    }
}

pub struct LeakyFactory {
    pub g: f32,
}
impl CellFactory for LeakyFactory {
    fn name(&self) -> &str {
        // Row labels are stored by value on BakeOffRow; use a static-safe form.
        match self.g {
            g if (g - 0.1).abs() < 1e-6 => "leaky g=0.1",
            g if (g - 0.01).abs() < 1e-6 => "leaky g=0.01",
            _ => "leaky",
        }
    }
    fn one_probe(&self, d: usize, depth: usize, seed: u64) -> f32 {
        let cell = Leaky {
            d,
            n_actions: 1,
            w: seeded_orthogonal(d, seed),
            g: self.g,
        };
        run_one_probe(&cell, SemanticState::real_zeros(d), depth, seed)
    }
}

pub struct ResidualFactory {
    pub alpha: f32,
}
impl CellFactory for ResidualFactory {
    fn name(&self) -> &str { "residual a=0.1" }
    fn one_probe(&self, d: usize, depth: usize, seed: u64) -> f32 {
        let cell = Residual {
            d,
            n_actions: 1,
            w: seeded_orthogonal(d, seed),
            alpha: self.alpha,
            eps: 1e-8,
        };
        run_one_probe(&cell, SemanticState::real_zeros(d), depth, seed)
    }
}

pub struct RmsResidualFactory {
    pub alpha: f32,
}
impl CellFactory for RmsResidualFactory {
    fn name(&self) -> &str { "rms_residual a=0.1" }
    fn one_probe(&self, d: usize, depth: usize, seed: u64) -> f32 {
        let cell = RmsResidual {
            d,
            n_actions: 1,
            w: seeded_orthogonal(d, seed),
            alpha: self.alpha,
            eps: 1e-8,
        };
        run_one_probe(&cell, SemanticState::real_zeros(d), depth, seed)
    }
}

pub struct ComplexRotationFactory;
impl CellFactory for ComplexRotationFactory {
    fn name(&self) -> &str { "complex_rotation" }
    fn one_probe(&self, d: usize, depth: usize, seed: u64) -> f32 {
        // Angles uniform in [-π, π), one per complex slot.
        let u = randn(d, 30_000 + seed);
        let two_pi = 2.0 * std::f32::consts::PI;
        let theta: Vec<f32> = u.iter().map(|x| {
            let mut wrapped = x.rem_euclid(two_pi);
            if wrapped > std::f32::consts::PI { wrapped -= two_pi; }
            wrapped
        }).collect();
        let cell = ComplexRotation { d, n_actions: 1, theta };
        run_one_probe(&cell, SemanticState::complex_zeros(d), depth, seed)
    }
}

pub struct UnitaryHouseholderFactory;
impl CellFactory for UnitaryHouseholderFactory {
    fn name(&self) -> &str { "unitary_householder" }
    fn one_probe(&self, d: usize, depth: usize, seed: u64) -> f32 {
        let k = d;
        let cell = UnitaryLinear {
            d,
            n_actions: 1,
            k,
            v: randn(2 * d * k, 40_000 + seed),
            eps: 1e-8,
        };
        run_one_probe(&cell, SemanticState::complex_zeros(d), depth, seed)
    }
}

/// The default factory list used by `run_bake_off`. Adding a new row is one
/// `Box::new(...)` in this list plus a factory struct above.
pub fn default_factories() -> Vec<Box<dyn CellFactory>> {
    vec![
        Box::new(PlainTanhFactory),
        Box::new(LeakyFactory { g: 0.1 }),
        Box::new(LeakyFactory { g: 0.01 }),
        Box::new(ResidualFactory { alpha: 0.1 }),
        Box::new(RmsResidualFactory { alpha: 0.1 }),
        Box::new(ComplexRotationFactory),
        Box::new(UnitaryHouseholderFactory),
    ]
}
