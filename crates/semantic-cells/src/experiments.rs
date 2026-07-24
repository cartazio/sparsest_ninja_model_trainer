//! Empirical studies using the Stage-2 phase-proposal primitives.
//!
//! Not tests — actual experiments that emit numerical results the caller
//! can dump to markdown or CSV. Each `run_*` returns a `Vec<Row>` of
//! measured values; `format_*` renders it into a table.
//!
//! ## Experiments
//!
//! - **[`run_composition_depth`]** — grad-norm ratio through deep stacks
//!   mixing UnitaryLinear and RadialGate. Does the nonlinearity break the
//!   phase family's perfect gradient transport at depth?
//!
//! - **[`run_mixed_state_overlap_preservation`]** — for two pure states
//!   with initial overlap `~0.5`, applies shared unitary evolution at
//!   increasing depths and measures overlap drift.
//!
//! - **[`run_radial_gate_eps_sensitivity`]** — sweeps initial state norm
//!   through the `|z|/eps` transition and measures where the eps-guarded
//!   gradient starts to disagree with finite differences.
//!
//! Each experiment is self-contained and prints numbers you can paste
//! into a writeup.

use crate::cell::{probe_gradient, ActionId, Cell, TrainableCell};
use crate::mixed_state::LowRankRho;
use crate::radial_gate::{RadialFn, RadialGate};
use crate::state::SemanticState;
use crate::test_util::{normalized, seeded_uniform};
use crate::unitary::UnitaryLinear;

/// One row of a summary table.
#[derive(Clone, Debug)]
pub struct StatRow {
    pub depth: usize,
    pub median: f32,
    pub p10: f32,
    pub p90: f32,
    pub n_seeds: usize,
}

fn stats_from_ratios(mut ratios: Vec<f32>, depth: usize) -> StatRow {
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = ratios.len();
    let median = ratios[n / 2];
    let p10 = ratios[((n as f32) * 0.10) as usize];
    let p90 = ratios[(((n - 1) as f32) * 0.90) as usize];
    StatRow {
        depth,
        median,
        p10,
        p90,
        n_seeds: n,
    }
}

// -----------------------------------------------------------------------------
// Experiment 1 — Composition depth: unitary + nonlinearity
//
// Question: The bake-off shows `unitary_householder` at median 1.0 with zero
// variance through T=256. That's a unitary linear composition — no
// nonlinearity, no cross-slot mixing beyond the reflectors. Does composing
// with `RadialGate` (softplus modReLU) preserve the gradient-transport
// property, or does the nonlinearity introduce depth-decay like plain tanh?
//
// Setup: A "phase block" is `UnitaryLinear(k=d) → RadialGate(softplus)`. At
// depth T we apply T such blocks in sequence. Report gradient-norm ratio
// ‖∂L/∂s_0‖ / ‖probe‖.
//
// Comparison points:
//   (a) unitary_only     — just UnitaryLinear at each step (bake-off baseline)
//   (b) unitary+identity — UnitaryLinear then RadialGate(Identity) at each
//                          step; Identity RadialGate is *almost* passthrough
//                          but goes through the eps-guarded r/r_safe scaling
//   (c) unitary+softplus — UnitaryLinear then softplus modReLU
// -----------------------------------------------------------------------------

/// A composite cell that runs `unitary` then `gate` in one step.
struct UnitaryPlusGate {
    unitary: UnitaryLinear,
    gate: RadialGate,
}

impl Cell for UnitaryPlusGate {
    fn state_kind(&self) -> crate::state::StateKind {
        self.unitary.state_kind()
    }
    fn semantic_dim(&self) -> usize {
        self.unitary.d
    }
    fn n_actions(&self) -> usize {
        self.unitary.n_actions
    }
    fn forward(
        &self,
        prev: &SemanticState,
        action: ActionId,
        next: &mut SemanticState,
    ) {
        let d = self.unitary.d;
        let mut mid = SemanticState::complex_zeros(d);
        self.unitary.forward(prev, action, &mut mid);
        self.gate.forward(&mid, action, next);
    }
}

impl TrainableCell for UnitaryPlusGate {
    type Grads = (
        <UnitaryLinear as TrainableCell>::Grads,
        <RadialGate as TrainableCell>::Grads,
    );

    fn new_grads(&self) -> Self::Grads {
        (self.unitary.new_grads(), self.gate.new_grads())
    }

    fn backward(
        &self,
        prev: &SemanticState,
        action: ActionId,
        d_next: &[f32],
        d_prev: &mut [f32],
        grads: &mut Self::Grads,
    ) {
        // Re-run forward to get the intermediate state (mid). We could stash
        // it in the composite's state, but for an experiment probe it's
        // cheaper to recompute than to plumb.
        let d = self.unitary.d;
        let mut mid = SemanticState::complex_zeros(d);
        self.unitary.forward(prev, action, &mut mid);

        // dL/d(mid) via gate.backward.
        let mut d_mid = vec![0f32; 2 * d];
        self.gate
            .backward(&mid, action, d_next, &mut d_mid, &mut grads.1);
        // dL/d(prev) via unitary.backward.
        self.unitary
            .backward(prev, action, &d_mid, d_prev, &mut grads.0);
    }

    fn forward_on_tape(
        &self,
        tape: &mut crate::tape_ext::Tape,
        prev_nodes: &[usize],
        action: ActionId,
    ) -> Vec<usize> {
        let mid_nodes = self.unitary.forward_on_tape(tape, prev_nodes, action);
        self.gate.forward_on_tape(tape, &mid_nodes, action)
    }
}

/// Composite: `UnitaryLinear → KuramotoGate`. The magnitude-respecting,
/// multilinear-in-lift phase interaction proposed in the design writeup.
struct UnitaryPlusKuramoto {
    unitary: UnitaryLinear,
    gate: crate::kuramoto_gate::KuramotoGate,
}

impl Cell for UnitaryPlusKuramoto {
    fn state_kind(&self) -> crate::state::StateKind {
        self.unitary.state_kind()
    }
    fn semantic_dim(&self) -> usize {
        self.unitary.d
    }
    fn n_actions(&self) -> usize {
        self.unitary.n_actions
    }
    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
        let d = self.unitary.d;
        let mut mid = SemanticState::complex_zeros(d);
        self.unitary.forward(prev, action, &mut mid);
        self.gate.forward(&mid, action, next);
    }
}

impl TrainableCell for UnitaryPlusKuramoto {
    type Grads = (
        <UnitaryLinear as TrainableCell>::Grads,
        <crate::kuramoto_gate::KuramotoGate as TrainableCell>::Grads,
    );

    fn new_grads(&self) -> Self::Grads {
        (self.unitary.new_grads(), self.gate.new_grads())
    }

    fn backward(
        &self,
        prev: &SemanticState,
        action: ActionId,
        d_next: &[f32],
        d_prev: &mut [f32],
        grads: &mut Self::Grads,
    ) {
        let d = self.unitary.d;
        let mut mid = SemanticState::complex_zeros(d);
        self.unitary.forward(prev, action, &mut mid);
        let mut d_mid = vec![0f32; 2 * d];
        self.gate
            .backward(&mid, action, d_next, &mut d_mid, &mut grads.1);
        self.unitary
            .backward(prev, action, &d_mid, d_prev, &mut grads.0);
    }

    fn forward_on_tape(
        &self,
        tape: &mut crate::tape_ext::Tape,
        prev_nodes: &[usize],
        action: ActionId,
    ) -> Vec<usize> {
        let mid_nodes = self.unitary.forward_on_tape(tape, prev_nodes, action);
        self.gate.forward_on_tape(tape, &mid_nodes, action)
    }
}

pub fn run_composition_depth(d: usize, depths: &[usize], n_seeds: usize) -> Vec<(String, Vec<StatRow>)> {
    let variants: Vec<&str> = vec![
        "unitary_only",
        "unitary+identity_gate",
        "unitary+softplus_gate",
        "unitary+kuramoto_small",
        "unitary+kuramoto_med",
    ];

    let mut out = Vec::new();
    for variant in &variants {
        let mut rows = Vec::with_capacity(depths.len());
        for &depth in depths {
            let mut ratios = Vec::with_capacity(n_seeds);
            for seed in 0..n_seeds as u64 {
                let unitary = UnitaryLinear {
                    d,
                    n_actions: 1,
                    k: d,
                    v: seeded_uniform(seed, 2 * d * d),
                    eps: 1e-8,
                };
                let ratio = match *variant {
                    "unitary_only" => {
                        let init_vec = seeded_uniform(1000 + seed, 2 * d);
                        let init = SemanticState::Complex(init_vec);
                        let actions: Vec<ActionId> =
                            (0..depth).map(|_| ActionId(0)).collect();
                        let probe = seeded_uniform(2000 + seed, 2 * d);
                        let d_s0 = probe_gradient(&unitary, &init, &actions, &probe);
                        norm(&d_s0) / norm(&probe)
                    }
                    "unitary+identity_gate" => {
                        let gate = RadialGate {
                            d,
                            n_actions: 1,
                            b: vec![0.0; d],
                            eps: 1e-6,
                            kind: RadialFn::Identity,
                        };
                        let cell = UnitaryPlusGate { unitary, gate };
                        let init = SemanticState::Complex(seeded_uniform(1000 + seed, 2 * d));
                        let actions: Vec<ActionId> =
                            (0..depth).map(|_| ActionId(0)).collect();
                        let probe = seeded_uniform(2000 + seed, 2 * d);
                        let d_s0 = probe_gradient(&cell, &init, &actions, &probe);
                        norm(&d_s0) / norm(&probe)
                    }
                    "unitary+softplus_gate" => {
                        let gate = RadialGate {
                            d,
                            n_actions: 1,
                            b: vec![0.1; d], // small positive bias
                            eps: 1e-6,
                            kind: RadialFn::Softplus,
                        };
                        let cell = UnitaryPlusGate { unitary, gate };
                        let init = SemanticState::Complex(seeded_uniform(1000 + seed, 2 * d));
                        let actions: Vec<ActionId> =
                            (0..depth).map(|_| ActionId(0)).collect();
                        let probe = seeded_uniform(2000 + seed, 2 * d);
                        let d_s0 = probe_gradient(&cell, &init, &actions, &probe);
                        norm(&d_s0) / norm(&probe)
                    }
                    "unitary+kuramoto_small" => {
                        let gate = crate::kuramoto_gate::KuramotoGate {
                            d,
                            n_actions: 1,
                            omega: seeded_uniform(5000 + seed, d),
                            w: seeded_uniform(6000 + seed, d * d),
                            log_eta: vec![0.05_f32.ln()],
                            eps: 1e-6,
                        };
                        let cell = UnitaryPlusKuramoto { unitary, gate };
                        let init = SemanticState::Complex(seeded_uniform(1000 + seed, 2 * d));
                        let actions: Vec<ActionId> =
                            (0..depth).map(|_| ActionId(0)).collect();
                        let probe = seeded_uniform(2000 + seed, 2 * d);
                        let d_s0 = probe_gradient(&cell, &init, &actions, &probe);
                        norm(&d_s0) / norm(&probe)
                    }
                    "unitary+kuramoto_med" => {
                        let gate = crate::kuramoto_gate::KuramotoGate {
                            d,
                            n_actions: 1,
                            omega: seeded_uniform(5000 + seed, d),
                            w: seeded_uniform(6000 + seed, d * d),
                            log_eta: vec![0.3_f32.ln()],
                            eps: 1e-6,
                        };
                        let cell = UnitaryPlusKuramoto { unitary, gate };
                        let init = SemanticState::Complex(seeded_uniform(1000 + seed, 2 * d));
                        let actions: Vec<ActionId> =
                            (0..depth).map(|_| ActionId(0)).collect();
                        let probe = seeded_uniform(2000 + seed, 2 * d);
                        let d_s0 = probe_gradient(&cell, &init, &actions, &probe);
                        norm(&d_s0) / norm(&probe)
                    }
                    _ => unreachable!(),
                };
                ratios.push(ratio);
            }
            rows.push(stats_from_ratios(ratios, depth));
        }
        out.push((variant.to_string(), rows));
    }
    out
}

// -----------------------------------------------------------------------------
// Experiment 2 — Mixed-state overlap preservation under shared unitary
// evolution.
//
// Question: The one-shot test `overlap_preserved_under_shared_unitary` checks
// tr(W ρ_1 W† · W ρ_2 W†) = tr(ρ_1 ρ_2) for a single W. What happens at
// DEPTH — apply the SAME UnitaryLinear T times and see if overlap stays
// pinned to its initial value.
//
// Setup: two pure states with initial overlap ~0.5 (constructed by mixing
// a common ψ with an orthogonal direction). Apply shared UnitaryLinear at
// increasing depth. Report |overlap(t) − overlap(0)|.
// -----------------------------------------------------------------------------

pub fn run_mixed_state_overlap_preservation(
    d: usize,
    depths: &[usize],
    n_seeds: usize,
) -> Vec<StatRow> {
    let mut rows = Vec::with_capacity(depths.len());
    for &depth in depths {
        let mut drifts = Vec::with_capacity(n_seeds);
        for seed in 0..n_seeds as u64 {
            // Build two pure states with controlled initial overlap.
            let mut a_vec = normalized(seeded_uniform(seed, 2 * d));
            let orth = normalized(seeded_uniform(1000 + seed, 2 * d));
            // Take b = 0.7 a + 0.7 orth, then normalize. Overlap depends on
            // the seed but typically lies in [0.3, 0.9].
            let mut b_vec: Vec<f32> = a_vec
                .iter()
                .zip(&orth)
                .map(|(av, ov)| 0.7 * av + 0.7 * ov)
                .collect();
            let norm_b: f32 = b_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in b_vec.iter_mut() {
                *x /= norm_b.max(1e-30);
            }

            let mut rho_a = LowRankRho::from_pure(&a_vec);
            let mut rho_b = LowRankRho::from_pure(&b_vec);
            let ov_initial = rho_a.overlap(&rho_b);

            // Build a shared unitary from a UnitaryLinear cell (materialize
            // its action on a rank-1 U column by conjugating).
            //
            // The cell's action is on complex vectors: ψ → U ψ. For a
            // rank-factored ρ = U D U†, the update ρ → W ρ W† is U → W U on
            // each column. So we can just apply the cell's forward to each
            // U column separately.
            let cell = UnitaryLinear {
                d,
                n_actions: 1,
                k: d,
                v: seeded_uniform(30_000 + seed, 2 * d * d),
                eps: 1e-8,
            };

            for _t in 0..depth {
                apply_cell_to_rho(&cell, &mut rho_a);
                apply_cell_to_rho(&cell, &mut rho_b);
            }

            let ov_final = rho_a.overlap(&rho_b);
            let drift = (ov_final - ov_initial).abs();
            drifts.push(drift);

            // Silence the unused-mut warnings
            let _ = &mut a_vec;
        }
        rows.push(stats_from_ratios(drifts, depth));
    }
    rows
}

/// Apply a `UnitaryLinear` cell to each column of a `LowRankRho`'s U factor.
/// Equivalent to `ρ → W ρ W†` when the cell is unitary.
fn apply_cell_to_rho(cell: &UnitaryLinear, rho: &mut LowRankRho) {
    let d = rho.d;
    for c in 0..rho.k {
        let src_off = c * 2 * d;
        let src = SemanticState::Complex(rho.u[src_off..src_off + 2 * d].to_vec());
        let mut dst = SemanticState::complex_zeros(d);
        cell.forward(&src, ActionId(0), &mut dst);
        rho.u[src_off..src_off + 2 * d].copy_from_slice(dst.as_slice());
    }
}

// -----------------------------------------------------------------------------
// Experiment 3 — Radial gate eps sensitivity.
//
// Question: `RadialGate` uses `max(|z|, eps)` in the forward, and its
// backward has a two-regime handling based on the same threshold. At what
// state magnitude does the eps regularization visibly bias the gradient?
//
// Setup: Fixed cell (softplus, per-slot bias b=0.1, eps=1e-6). Sweep initial
// state magnitude by scaling a fixed direction: r = alpha · eps for
// alpha ∈ {0.01, 0.1, 1, 10, 100}. Compare hand-VJP to central finite
// difference at each alpha. Report max relative error over slots.
// -----------------------------------------------------------------------------

pub fn run_radial_gate_eps_sensitivity(d: usize, alphas: &[f32]) -> Vec<(f32, f32)> {
    let cell = RadialGate {
        d,
        n_actions: 1,
        b: vec![0.1; d],
        eps: 1e-6,
        kind: RadialFn::Softplus,
    };

    let mut out = Vec::with_capacity(alphas.len());
    for &alpha in alphas {
        // Fixed direction (independent of alpha), scaled to magnitude alpha * eps.
        let direction = normalized(seeded_uniform(7, 2 * d));
        let mag = alpha * cell.eps;
        let state_vec: Vec<f32> = direction.iter().map(|x| x * mag).collect();
        let state = SemanticState::Complex(state_vec.clone());
        let probe = seeded_uniform(8, 2 * d);

        // Hand backward.
        let mut grads = cell.new_grads();
        let mut d_hand = vec![0f32; 2 * d];
        cell.backward(&state, ActionId(0), &probe, &mut d_hand, &mut grads);

        // Central FD (use a small step, but not so small that eps dominates).
        let step = mag * 1e-2 + 1e-9;
        let mut worst_rel = 0f32;
        for i in 0..(2 * d) {
            let mut sp = state_vec.clone();
            let mut sm = state_vec.clone();
            sp[i] += step;
            sm[i] -= step;
            let state_p = SemanticState::Complex(sp);
            let state_m = SemanticState::Complex(sm);
            let mut out_p = SemanticState::complex_zeros(d);
            let mut out_m = SemanticState::complex_zeros(d);
            cell.forward(&state_p, ActionId(0), &mut out_p);
            cell.forward(&state_m, ActionId(0), &mut out_m);
            let lp: f32 = out_p.as_slice().iter().zip(&probe).map(|(a, b)| a * b).sum();
            let lm: f32 = out_m.as_slice().iter().zip(&probe).map(|(a, b)| a * b).sum();
            let fd = (lp - lm) / (2.0 * step);
            let hand = d_hand[i];
            let scale = fd.abs().max(hand.abs()).max(1e-6);
            let rel = (fd - hand).abs() / scale;
            if rel > worst_rel {
                worst_rel = rel;
            }
        }
        out.push((alpha, worst_rel));
    }
    out
}

// -----------------------------------------------------------------------------
// Formatting helpers.
// -----------------------------------------------------------------------------

pub fn format_composition_depth_table(results: &[(String, Vec<StatRow>)]) -> String {
    let mut out = String::new();
    out.push_str("Composition depth: gradient norm ratio ‖∂L/∂s_0‖ / ‖probe‖ (median [p10, p90], n_seeds seeds)\n\n");
    out.push_str(&format!("{:<28}", "variant"));
    if let Some((_, rows)) = results.first() {
        for row in rows {
            out.push_str(&format!("{:>24}", format!("T={}", row.depth)));
        }
    }
    out.push('\n');
    for (name, rows) in results {
        out.push_str(&format!("{:<28}", name));
        for row in rows {
            out.push_str(&format!(
                "{:>24}",
                format!("{:.3e} [{:.1e},{:.1e}]", row.median, row.p10, row.p90),
            ));
        }
        out.push('\n');
    }
    out
}

pub fn format_overlap_table(rows: &[StatRow]) -> String {
    let mut out = String::new();
    out.push_str("Mixed-state overlap drift under shared unitary evolution\n");
    out.push_str("(|overlap(T) − overlap(0)|, median [p10, p90])\n\n");
    out.push_str(&format!("{:<10}{:>28}\n", "depth", "|Δ overlap|"));
    for row in rows {
        out.push_str(&format!(
            "T={:<8}{:>28}\n",
            row.depth,
            format!("{:.3e} [{:.1e},{:.1e}]", row.median, row.p10, row.p90),
        ));
    }
    out
}

pub fn format_eps_sensitivity_table(rows: &[(f32, f32)]) -> String {
    let mut out = String::new();
    out.push_str("Radial gate eps sensitivity: worst rel error hand vs FD\n");
    out.push_str("(eps = 1e-6; |z| = alpha · eps)\n\n");
    out.push_str(&format!("{:<12}{:>16}\n", "alpha", "worst rel err"));
    for (alpha, err) in rows {
        out.push_str(&format!("{:<12.3e}{:>16.3e}\n", alpha, err));
    }
    out
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}
