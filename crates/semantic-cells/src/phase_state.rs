//! Phase-native (polar) semantic state — the phase lens.
//!
//! "the ray is the meaning, the scale is just the volume."
//!
//! A slot is stored as `(log_mag, phase)` instead of `(re, im)`:
//!
//! - **`log_mag ∈ ℝ`** — log-scale magnitude. Scale-sensitive quantities
//!   live in log space (same discipline as `KuramotoGate::log_eta`), so a
//!   pure volume change is an `Add` on this channel and multiplicative
//!   dynamics get unit-scale gradients.
//! - **`phase ∈ ℝ`, UNWRAPPED** — a point on the universal cover of S¹,
//!   not on S¹ itself. Rotation is an `Add` on this channel — exact, no
//!   trig in the update. Because phase is never reduced mod 2π, the
//!   **winding number is tracked for free**: `winding = round(phase / 2π)`.
//!   The cartesian `(re, im)` rep fundamentally cannot represent winding
//!   (atan2 collapses the cover to (−π, π]); this rep never loses it.
//!
//! ## Why this changes the needed discretization
//!
//! In cartesian coordinates the Kuramoto coupling term is
//!
//! ```text
//!   sin(p_j − p_k) = (im_j·re_k − re_j·im_k) / (r_j·r_k)
//! ```
//!
//! — a division with an origin singularity that forces an `eps` guard,
//! which biases gradients in the small-magnitude regime. In the phase
//! rep it is `sin(phase_j − phase_k)`: a `Sub` and a `Sin`. Both already
//! in the scalar primitive alphabet. **The exotic ops become the boring
//! ops**; no new machinery, no guard, no singularity, and magnitude
//! preservation is *by construction* (phase dynamics never touch
//! `log_mag` at all — bit-for-bit equality, not `≈` within tolerance).
//!
//! ## Semantic ambiguity is a measurement here
//!
//! The circular variance `1 − |⟨e^{iφ}⟩|` of the phase channel is the
//! natural ambiguity score: aligned phases (a committed meaning) score
//! ~0; spread phases (superposed / ambiguous meaning) score ~1. In
//! cartesian coordinates this quantity is buried under magnitude; in the
//! phase rep it is one pass over one channel.

/// Polar state for `d` slots. Channels are separate planes because their
/// dynamics are disjoint (phase ops never read log_mag and vice versa).
///
/// **Domain-reduced phase + signed winding.** The phase channel is ALWAYS
/// kept in the principal branch (−π, π]; the accumulated full turns live
/// losslessly in a signed integer. Mathematically the total phase is
/// `phase + TAU·winding`, but that sum is never materialized in f32 —
/// which is the point: at winding ≈ 1000 an unwrapped f32 phase spends
/// its mantissa on the integer part and the *fractional* phase (the part
/// that actually steers cos/sin and the embedding) degrades to ~5e-4
/// resolution. Branch-reduced, the fractional phase keeps full f32
/// precision at any turn count and the winding is exact forever.
///
/// Gradient note: branch reduction is a shift by a constant `2πk`, so it
/// is gradient-transparent (derivative 1 a.e.); `winding` is integer
/// state and does not participate in differentiation.
#[derive(Clone, Debug, PartialEq)]
pub struct PolarState {
    pub log_mag: Vec<f32>,
    /// Branch-reduced phase in (−π, π].
    pub phase: Vec<f32>,
    /// Signed full-turn count per slot.
    pub winding: Vec<i32>,
}

/// Reduce an f64 angle into (−π, π], returning `(reduced_f32, carry)`
/// where `carry` is the (signed) number of full turns removed.
#[inline]
fn branch_reduce(total: f64) -> (f32, i32) {
    use std::f64::consts::{PI, TAU};
    // carry = number of turns to remove so the remainder lands in (−π, π].
    let carry = ((total + PI) / TAU).floor();
    let reduced = total - carry * TAU;
    // Guard the half-open boundary: floor puts −π at reduced = −π exactly
    // in rare rounding cases; nudge to +π branch.
    let (reduced, carry) = if reduced <= -PI {
        (reduced + TAU, carry - 1.0)
    } else {
        (reduced, carry)
    };
    (reduced as f32, carry as i32)
}

impl PolarState {
    pub fn d(&self) -> usize {
        self.log_mag.len()
    }

    /// All slots at unit magnitude (log_mag = 0), zero phase, zero winding.
    pub fn unit(d: usize) -> Self {
        Self {
            log_mag: vec![0.0; d],
            phase: vec![0.0; d],
            winding: vec![0; d],
        }
    }

    /// Add `delta` to slot `k`'s phase with domain reduction: the reduced
    /// remainder stays in (−π, π], full turns carry into `winding`.
    /// Reduction arithmetic runs in f64 so the carry decision itself
    /// doesn't wobble.
    pub fn phase_add(&mut self, k: usize, delta: f32) {
        let total = self.phase[k] as f64 + delta as f64;
        let (reduced, carry) = branch_reduce(total);
        self.phase[k] = reduced;
        self.winding[k] += carry;
    }

    /// Total (unreduced) phase in f64 — for measurement/diagnostics only;
    /// never feed this back into f32 state.
    pub fn total_phase_f64(&self, k: usize) -> f64 {
        self.phase[k] as f64 + std::f64::consts::TAU * self.winding[k] as f64
    }

    /// Convert from interleaved cartesian `(re, im)` pairs. atan2 lands in
    /// the principal branch already; winding starts at 0 — cartesian input
    /// carries no winding to preserve.
    ///
    /// Slots at the exact origin get `log_mag = NEG_INFINITY` and phase 0.
    pub fn from_cartesian(interleaved: &[f32]) -> Self {
        assert_eq!(interleaved.len() % 2, 0);
        let d = interleaved.len() / 2;
        let mut log_mag = Vec::with_capacity(d);
        let mut phase = Vec::with_capacity(d);
        for k in 0..d {
            let re = interleaved[2 * k];
            let im = interleaved[2 * k + 1];
            let r2 = re * re + im * im;
            if r2 == 0.0 {
                log_mag.push(f32::NEG_INFINITY);
                phase.push(0.0);
            } else {
                log_mag.push(0.5 * r2.ln());
                phase.push(im.atan2(re));
            }
        }
        Self {
            log_mag,
            phase,
            winding: vec![0; d],
        }
    }

    /// Convert to interleaved cartesian `(re, im)` pairs. Winding is
    /// (necessarily) invisible to the embedding — `exp(iφ)` only sees the
    /// reduced phase, which is exactly why keeping it reduced preserves
    /// precision at any turn count.
    pub fn to_cartesian(&self) -> Vec<f32> {
        let d = self.d();
        let mut out = Vec::with_capacity(2 * d);
        for k in 0..d {
            let r = self.log_mag[k].exp();
            out.push(r * self.phase[k].cos());
            out.push(r * self.phase[k].sin());
        }
        out
    }

    /// Semantic ambiguity: circular variance of the phase channel,
    /// `1 − |mean resultant vector|` ∈ [0, 1]. 0 = aligned (committed);
    /// → 1 = spread (ambiguous). Winding-independent by periodicity.
    pub fn ambiguity(&self) -> f32 {
        let d = self.d();
        if d == 0 {
            return 0.0;
        }
        let (mut c, mut s) = (0.0f64, 0.0f64);
        for k in 0..d {
            c += (self.phase[k] as f64).cos();
            s += (self.phase[k] as f64).sin();
        }
        let r = (c * c + s * s).sqrt() / d as f64;
        (1.0 - r) as f32
    }

    /// Magnitude-weighted circular variance: slots vote with weight
    /// `exp(log_mag)` — high-volume slots dominate the verdict.
    pub fn ambiguity_weighted(&self) -> f32 {
        let d = self.d();
        if d == 0 {
            return 0.0;
        }
        let (mut c, mut s, mut w_total) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..d {
            let w = (self.log_mag[k] as f64).exp();
            c += w * (self.phase[k] as f64).cos();
            s += w * (self.phase[k] as f64).sin();
            w_total += w;
        }
        if w_total == 0.0 {
            return 0.0;
        }
        let r = (c * c + s * s).sqrt() / w_total;
        (1.0 - r) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::f64::consts::TAU as TAU64;

    #[test]
    fn cartesian_roundtrip_preserves_values() {
        let cart = vec![1.0f32, 0.0, 0.0, 2.0, -0.5, -0.5];
        let polar = PolarState::from_cartesian(&cart);
        let back = polar.to_cartesian();
        for (a, b) in cart.iter().zip(&back) {
            assert!((a - b).abs() < 1e-5, "{} vs {}", a, b);
        }
    }

    #[test]
    fn origin_slot_gets_neg_infinity_log_mag() {
        let polar = PolarState::from_cartesian(&[0.0, 0.0, 1.0, 0.0]);
        assert_eq!(polar.log_mag[0], f32::NEG_INFINITY);
        assert_eq!(polar.log_mag[1], 0.0);
        let back = polar.to_cartesian();
        assert_eq!(back[0], 0.0);
        assert_eq!(back[1], 0.0);
    }

    #[test]
    fn phase_add_carries_into_winding_and_stays_in_branch() {
        let mut p = PolarState::unit(1);
        // 5 quarter turns = 1.25 turns.
        for _ in 0..5 {
            p.phase_add(0, PI / 2.0);
        }
        assert_eq!(p.winding[0], 1);
        assert!(p.phase[0] > -PI && p.phase[0] <= PI);
        // total = 2.5π
        assert!((p.total_phase_f64(0) - 2.5 * std::f64::consts::PI).abs() < 1e-6);
        // Cartesian roundtrip forgets winding but keeps direction.
        let forgot = PolarState::from_cartesian(&p.to_cartesian());
        assert_eq!(forgot.winding[0], 0);
        assert!((forgot.phase[0] - p.phase[0]).abs() < 1e-5);
    }

    #[test]
    fn negative_rotation_carries_negative_winding() {
        let mut p = PolarState::unit(1);
        p.phase_add(0, -3.0 * PI); // −1.5 turns → winding −2 or −1 dep. on branch
        assert!(p.phase[0] > -PI && p.phase[0] <= PI);
        assert!((p.total_phase_f64(0) + 3.0 * std::f64::consts::PI).abs() < 1e-6);
        // −3π reduced: −3π + 2·2π? total/TAU = −1.5 → carry = floor((−3π+π)/2π) = −1
        // reduced = −3π + 2π = −π → boundary nudge → +π, carry −2.
        assert_eq!(p.winding[0], -2);
        assert!((p.phase[0] - PI).abs() < 1e-6);
    }

    #[test]
    fn rotation_never_touches_log_mag_bits() {
        let mut p = PolarState {
            log_mag: vec![0.3, -1.2, 2.7],
            phase: vec![0.1, 0.2, 0.3],
            winding: vec![0; 3],
        };
        let before = p.log_mag.clone();
        p.phase_add(0, 1.7);
        p.phase_add(1, -42.0);
        p.phase_add(2, 1000.0 * (TAU64 as f32));
        assert_eq!(p.log_mag, before);
    }

    #[test]
    fn pair_rep_keeps_fractional_precision_where_unwrapped_f32_degrades() {
        // Accumulate 10_000 small increments summing to ~1234 turns + 0.3.
        // Ground truth in f64. Compare the pair rep's reduced phase against
        // ground truth reduced, and against what an unwrapped f32
        // accumulator would report.
        let n = 10_000usize;
        let step_f64: f64 = (1234.0 * TAU64 + 0.3) / n as f64;
        let step = step_f64 as f32;

        let mut pair = PolarState::unit(1);
        let mut unwrapped_f32: f32 = 0.0;
        let mut truth_f64: f64 = 0.0;
        for _ in 0..n {
            pair.phase_add(0, step);
            unwrapped_f32 += step;
            truth_f64 += step as f64; // same quantized steps — isolate ACCUMULATOR error
        }
        let (truth_reduced, truth_wind) = branch_reduce(truth_f64);

        // Pair rep: winding exact, fractional phase tight.
        assert_eq!(pair.winding[0], truth_wind);
        let pair_err = (pair.phase[0] - truth_reduced).abs();
        assert!(pair_err < 2e-4, "pair err {}", pair_err);

        // Unwrapped f32: at ~7754 rad, ulp ≈ 4.9e-4; accumulated rounding
        // across 10k adds is far worse. Reduce it after the fact and
        // measure the damage.
        let (unw_reduced, _w) = branch_reduce(unwrapped_f32 as f64);
        let unw_err = (unw_reduced - truth_reduced).abs();
        assert!(
            unw_err > 10.0 * pair_err.max(1e-6),
            "expected unwrapped f32 to degrade: unwrapped err {} vs pair err {}",
            unw_err,
            pair_err
        );
    }

    #[test]
    fn ambiguity_zero_when_aligned_high_when_spread() {
        let aligned = PolarState {
            log_mag: vec![0.0; 4],
            phase: vec![0.7; 4],
            winding: vec![0, 5, -3, 100], // windings must not matter
        };
        assert!(aligned.ambiguity() < 1e-6);

        let spread = PolarState {
            log_mag: vec![0.0; 4],
            phase: vec![-PI / 2.0, 0.0, PI / 2.0, PI],
            winding: vec![0; 4],
        };
        assert!(spread.ambiguity() > 1.0 - 1e-5);
    }

    #[test]
    fn weighted_ambiguity_lets_volume_dominate() {
        let p = PolarState {
            log_mag: vec![2.0, 2.0, -6.0, -6.0],
            phase: vec![0.0, 0.0, PI, PI],
            winding: vec![0; 4],
        };
        assert!(p.ambiguity() > 0.5);
        assert!(p.ambiguity_weighted() < 0.01);
    }
}
