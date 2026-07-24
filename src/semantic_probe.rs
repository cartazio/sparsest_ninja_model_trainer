//! Semantic-cell probe: opt-in observability that runs a `TrainableCell`
//! alongside the model's forward pass.
//!
//! Zero gradient impact on the model itself. The probe is a parallel channel
//! that maintains a per-position complex state, updated by a chosen semantic
//! cell as tokens stream through. Purpose is diagnostic: check whether the
//! semantic-cells crate can be embedded inside the trainer without ripping
//! anything up, and expose the running state for downstream analysis.
//!
//! ## Non-goals
//!
//! - Backpropagating from the probe. That comes when a decoder head is
//!   attached and a supervised loss is defined on the semantic state.
//! - Changing model output. The probe is side-effect-only from the model's
//!   perspective.
//! - Rewriting the transformer forward. Attaching / detaching the probe is
//!   controlled by `Cfg::semantic_probe`; when off, this module is a no-op.
//!
//! ## What it does
//!
//! For each token in a sequence, run one semantic-cell step:
//!
//!   `s_{t+1} = cell.forward(s_t, ActionId(byte_id))`
//!
//! The state is stored in a `Vec<SemanticState>` — one entry per position.
//! Callers can read it any time via [`SemanticProbe::state_at`] or
//! [`SemanticProbe::trace`].
//!
//! ## Cell choice
//!
//! Currently uses [`semantic_cells::ComplexRotation`] — the abelian phase
//! family, exactly norm-preserving, cheap to run. Other cells slot in behind
//! a config knob once the wiring is stable.

use semantic_cells::{ActionId, Cell, ComplexRotation, SemanticState};

/// Small config for the probe. Populated from the trainer's `Cfg` when
/// `semantic_probe` is `Some(...)`.
#[derive(Clone, Debug)]
pub struct SemanticProbeCfg {
    /// Semantic dimension (complex slots).
    pub d: usize,
    /// Number of distinct actions (typically 256 for byte-level).
    pub n_actions: usize,
}

/// The probe holds the cell (parameters + hyperparams), the running state,
/// and a rolling trace.
pub struct SemanticProbe {
    pub cell: ComplexRotation,
    /// Rolling trace: `states[t]` is the semantic state after processing
    /// token `t`. `states[0]` is the initial state (all zeros).
    pub states: Vec<SemanticState>,
}

impl SemanticProbe {
    /// Construct with random per-action phase parameters keyed on `seed`.
    /// Uses the semantic-cells seeded_uniform stream for determinism.
    pub fn new(cfg: &SemanticProbeCfg, seed: u64) -> Self {
        let theta = semantic_cells::seeded_uniform(seed, cfg.n_actions * cfg.d);
        // Wrap into (-π, π]
        let two_pi = 2.0 * std::f32::consts::PI;
        let theta: Vec<f32> = theta
            .into_iter()
            .map(|v| {
                let mut w = v.rem_euclid(two_pi);
                if w > std::f32::consts::PI {
                    w -= two_pi;
                }
                w
            })
            .collect();
        let cell = ComplexRotation {
            d: cfg.d,
            n_actions: cfg.n_actions,
            theta,
        };
        Self {
            cell,
            states: vec![SemanticState::complex_zeros(cfg.d)],
        }
    }

    /// Feed one token through the probe. `token_id` is used as `ActionId`.
    pub fn step(&mut self, token_id: u32) {
        let prev = self.states.last().expect("probe has initial state");
        let mut next = SemanticState::complex_zeros(self.cell.d);
        self.cell
            .forward(prev, ActionId(token_id % self.cell.n_actions as u32), &mut next);
        self.states.push(next);
    }

    /// Feed a whole sequence at once. Convenience wrapper.
    pub fn feed(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.step(t);
        }
    }

    /// Clear the trace, keeping the initial state only. Used between
    /// sequences.
    pub fn reset(&mut self) {
        self.states.truncate(1);
        // Re-zero the initial slot in case someone mutated it.
        let d = self.cell.d;
        self.states[0] = SemanticState::complex_zeros(d);
    }

    /// State at position `t` (i.e., after processing token `t-1`).
    pub fn state_at(&self, t: usize) -> Option<&SemanticState> {
        self.states.get(t)
    }

    /// Immutable view of the full trace so far.
    pub fn trace(&self) -> &[SemanticState] {
        &self.states
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_can_be_built_and_stepped() {
        let cfg = SemanticProbeCfg {
            d: 8,
            n_actions: 256,
        };
        let mut probe = SemanticProbe::new(&cfg, 42);
        assert_eq!(probe.trace().len(), 1);
        assert_eq!(probe.state_at(0).unwrap().semantic_dim(), 8);

        probe.feed(&[65, 66, 67, 68, 69]);
        assert_eq!(probe.trace().len(), 6); // initial + 5 tokens
    }

    #[test]
    fn probe_preserves_state_norm() {
        // ComplexRotation is unitary. After N steps norm should be identical
        // to a seeded non-zero start (zero start stays zero; use a synthetic
        // start via directly setting states[0]).
        let cfg = SemanticProbeCfg {
            d: 4,
            n_actions: 256,
        };
        let mut probe = SemanticProbe::new(&cfg, 1);
        // Overwrite initial state with a non-zero probe direction.
        let init_vec = semantic_cells::seeded_uniform(10, 2 * 4);
        probe.states[0] = SemanticState::Complex(init_vec);
        let norm_in = probe.states[0].norm();

        probe.feed(&[10u32, 20, 30, 40, 50, 60, 70, 80]);
        let norm_out = probe.states.last().unwrap().norm();
        assert!(
            (norm_in - norm_out).abs() < 1e-4,
            "probe norm drift: {} → {}",
            norm_in,
            norm_out,
        );
    }

    #[test]
    fn probe_reset_clears_history() {
        let cfg = SemanticProbeCfg {
            d: 4,
            n_actions: 256,
        };
        let mut probe = SemanticProbe::new(&cfg, 3);
        probe.feed(&[1, 2, 3]);
        assert_eq!(probe.trace().len(), 4);
        probe.reset();
        assert_eq!(probe.trace().len(), 1);
        // Initial state should be all zeros.
        for x in probe.state_at(0).unwrap().as_slice() {
            assert_eq!(*x, 0.0);
        }
    }
}
