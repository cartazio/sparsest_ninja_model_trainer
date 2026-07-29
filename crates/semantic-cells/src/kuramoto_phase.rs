//! Kuramoto phase coupling in the phase-native rep — the phase lens
//! applied to the cell that motivated it.
//!
//! Same dynamics as [`crate::kuramoto_gate::KuramotoGate`]:
//!
//! ```text
//!   Δp_k = eta · (omega_k + Σ_j W[k,j] · sin(p_j − p_k))
//!   p_k ← p_k + Δp_k          log_mag untouched
//! ```
//!
//! but on [`crate::phase_state::PolarState`] instead of interleaved
//! cartesian pairs. The differences are not cosmetic:
//!
//! | property            | cartesian gate              | phase gate            |
//! |---------------------|-----------------------------|-----------------------|
//! | coupling term       | (im_j re_k − re_j im_k)/(r_j r_k), eps-guarded | sin(p_j − p_k), exact |
//! | origin behavior     | singular, guard biases grads | no origin in the rep  |
//! | magnitude preserve  | ≈ within float error         | bit-for-bit (untouched) |
//! | winding             | destroyed by rep             | tracked for free      |
//! | primitive alphabet  | mul/div/sqrt + guard         | Sub, Sin, MatVec, Add |
//!
//! The last row is the discretization claim made concrete: one Euler
//! step of the phase dynamics is expressible in the existing scalar ANF
//! alphabet with zero new primitives — see [`kuramoto_phase_step_anf`],
//! whose gradients are FD-checked against the cell backward below.

use crate::anf::{
    eval_forward, eval_reverse, AdjEnv, BinderInfo, Binding, Body, JoinTrace, LocalVar, PrimOp,
    Rhs, Shape, Tensor, Terminator, ValEnv, Variable,
};
use crate::phase_state::PolarState;
use crate::tape_ext::Tape;

/// Kuramoto dynamics on the phase channel of a [`PolarState`].
///
/// Parameters mirror `KuramotoGate` (per-action ω, W, log_eta) but there
/// is no `eps` — the phase rep has nothing to guard.
#[derive(Clone, Debug)]
pub struct KuramotoPhaseGate {
    pub d: usize,
    pub n_actions: usize,
    /// `[n_actions][d]` row-major.
    pub omega: Vec<f32>,
    /// `[n_actions][d][d]` row-major.
    pub w: Vec<f32>,
    /// Log step size per action; eta = exp(log_eta).
    pub log_eta: Vec<f32>,
}

pub struct KuramotoPhaseGrads {
    pub omega: Vec<f32>,
    pub w: Vec<f32>,
    pub log_eta: Vec<f32>,
}

impl KuramotoPhaseGate {
    #[inline]
    fn omega_of(&self, a: usize) -> &[f32] {
        &self.omega[a * self.d..(a + 1) * self.d]
    }
    #[inline]
    fn w_of(&self, a: usize) -> &[f32] {
        &self.w[a * self.d * self.d..(a + 1) * self.d * self.d]
    }
    #[inline]
    pub fn eta_of(&self, a: usize) -> f32 {
        self.log_eta[a].exp()
    }

    pub fn zero(d: usize, n_actions: usize) -> Self {
        Self {
            d,
            n_actions,
            omega: vec![0.0; d * n_actions],
            w: vec![0.0; d * d * n_actions],
            log_eta: vec![0.0; n_actions],
        }
    }

    pub fn new_grads(&self) -> KuramotoPhaseGrads {
        KuramotoPhaseGrads {
            omega: vec![0.0; self.omega.len()],
            w: vec![0.0; self.w.len()],
            log_eta: vec![0.0; self.log_eta.len()],
        }
    }

    /// One Euler step. Phase updates in place; `log_mag` is NOT read and
    /// NOT written — magnitude preservation by construction.
    pub fn forward(&self, state: &mut PolarState, action: usize) {
        let d = self.d;
        assert_eq!(state.d(), d);
        let omega = self.omega_of(action);
        let w = self.w_of(action);
        let eta = self.eta_of(action);
        let p = &state.phase;
        let mut delta = vec![0.0f32; d];
        for k in 0..d {
            let mut coupling = 0.0f32;
            for j in 0..d {
                coupling += w[k * d + j] * (p[j] - p[k]).sin();
            }
            delta[k] = eta * (omega[k] + coupling);
        }
        for k in 0..d {
            state.phase_add(k, delta[k]);
        }
    }

    /// Reverse via tape mirror on the phase channel only. `d_next` and
    /// `d_prev` are length-d phase adjoints. Parameters accumulate into
    /// `grads` (log_eta chained through exp on the tape).
    pub fn backward(
        &self,
        prev_phase: &[f32],
        action: usize,
        d_next: &[f32],
        d_prev: &mut [f32],
        grads: &mut KuramotoPhaseGrads,
    ) {
        let d = self.d;
        let mut tape = Tape::new();
        let p_nodes: Vec<usize> = prev_phase.iter().map(|&x| tape.leaf(x)).collect();
        let omega_nodes: Vec<usize> = self.omega_of(action).iter().map(|&x| tape.leaf(x)).collect();
        let w_nodes: Vec<usize> = self.w_of(action).iter().map(|&x| tape.leaf(x)).collect();
        let log_eta_node = tape.leaf(self.log_eta[action]);
        let eta_node = tape.exp(log_eta_node);

        // out_k = p_k + eta·(omega_k + Σ_j w[k,j]·sin(p_j − p_k))
        let mut out_nodes = Vec::with_capacity(d);
        for k in 0..d {
            let mut coupling = tape.leaf(0.0);
            for j in 0..d {
                let diff = tape.sub(p_nodes[j], p_nodes[k]);
                let s = tape.sin(diff);
                let term = tape.mul(w_nodes[k * d + j], s);
                coupling = tape.add(coupling, term);
            }
            let inner = tape.add(omega_nodes[k], coupling);
            let dp = tape.mul(eta_node, inner);
            out_nodes.push(tape.add(p_nodes[k], dp));
        }

        let mut l = tape.leaf(0.0);
        for k in 0..d {
            let seed = tape.leaf(d_next[k]);
            let term = tape.mul(seed, out_nodes[k]);
            l = tape.add(l, term);
        }
        let g = tape.backward(l);

        for k in 0..d {
            d_prev[k] += g[p_nodes[k]];
        }
        let oo = action * d;
        for k in 0..d {
            grads.omega[oo + k] += g[omega_nodes[k]];
        }
        let wo = action * d * d;
        for i in 0..(d * d) {
            grads.w[wo + i] += g[w_nodes[i]];
        }
        grads.log_eta[action] += g[log_eta_node];
    }
}

/// One Kuramoto phase step as an ANF [`Body`] — built from the EXISTING
/// primitive alphabet only (Sub, Sin, Mul, Add, MulConst, SumAll,
/// Broadcast never even needed). Zero new primops; the rep change did
/// the work.
///
/// Layout: input frame at depth 0 holds `d` rank-0 tensors — the phase
/// slots. `omega`, `w` and `eta` are baked as constants (this builder is
/// for checking the state-gradient path; parameter gradients go through
/// the cell's tape backward, or through a variant that takes params as
/// inputs).
///
/// Returns the Body and the total number of frames it will create (for
/// sizing the adjoint env is unnecessary — frames mirror automatically —
/// but callers may want it for assertions).
pub fn kuramoto_phase_step_anf(d: usize, omega: &[f32], w: &[f32], eta: f32) -> Body {
    assert_eq!(omega.len(), d);
    assert_eq!(w.len(), d * d);
    let mut bs: Vec<Binding> = Vec::new();
    let mut next: u32 = 1;
    let mut push1 = |bs: &mut Vec<Binding>, next: &mut u32, rhs: Rhs| -> Variable {
        bs.push(Binding {
            slots: vec![BinderInfo::anon()],
            rhs,
        });
        let v = Variable::Local(LocalVar {
            level_depth: *next,
            slot: 0,
        });
        *next += 1;
        v
    };

    // Each input phase p_k is read (2d) times: as p_j in every row's
    // coupling (d rows), as p_k in its own row's d couplings, plus once
    // in the final p_k + Δp_k. Total uses of slot k: d (as j across rows)
    // + d (as k within its row) + 1 (final add) = 2d + 1.
    let uses = 2 * d + 1;
    let mut copies: Vec<Vec<Variable>> = Vec::with_capacity(d);
    for k in 0..d {
        bs.push(Binding {
            slots: (0..uses).map(|_| BinderInfo::anon()).collect(),
            rhs: Rhs::Dup {
                source: Variable::Local(LocalVar {
                    level_depth: 0,
                    slot: k as u32,
                }),
                arity: uses as u32,
            },
        });
        let base = next;
        copies.push(
            (0..uses)
                .map(|s| {
                    Variable::Local(LocalVar {
                        level_depth: base,
                        slot: s as u32,
                    })
                })
                .collect(),
        );
        next += 1;
    }
    // Copy-consumption cursors per slot.
    let mut cursor = vec![0usize; d];
    let mut take = |copies: &Vec<Vec<Variable>>, cursor: &mut Vec<usize>, k: usize| -> Variable {
        let v = copies[k][cursor[k]].clone();
        cursor[k] += 1;
        v
    };

    // For each row k: Δp_k = eta·(omega_k + Σ_j w[k,j]·sin(p_j − p_k)),
    // out_k = p_k + Δp_k.
    let mut outs: Vec<Variable> = Vec::with_capacity(d);
    for k in 0..d {
        // Coupling accumulator starts at omega_k (constant fold: we fold
        // omega into the accumulator seed instead of a separate Add).
        let mut acc = push1(&mut bs, &mut next, Rhs::Const(Tensor::scalar(omega[k])));
        for j in 0..d {
            let pj = take(&copies, &mut cursor, j);
            let pk = take(&copies, &mut cursor, k);
            let diff = push1(
                &mut bs,
                &mut next,
                Rhs::Prim {
                    op: PrimOp::Sub,
                    args: vec![pj, pk],
                },
            );
            let s = push1(
                &mut bs,
                &mut next,
                Rhs::Prim {
                    op: PrimOp::Sin,
                    args: vec![diff],
                },
            );
            let term = push1(
                &mut bs,
                &mut next,
                Rhs::Prim {
                    op: PrimOp::MulConst(w[k * d + j]),
                    args: vec![s],
                },
            );
            acc = push1(
                &mut bs,
                &mut next,
                Rhs::Prim {
                    op: PrimOp::Add,
                    args: vec![acc, term],
                },
            );
        }
        let dp = push1(
            &mut bs,
            &mut next,
            Rhs::Prim {
                op: PrimOp::MulConst(eta),
                args: vec![acc],
            },
        );
        let pk_final = take(&copies, &mut cursor, k);
        let out_k = push1(
            &mut bs,
            &mut next,
            Rhs::Prim {
                op: PrimOp::Add,
                args: vec![pk_final, dp],
            },
        );
        outs.push(out_k);
    }
    for k in 0..d {
        assert_eq!(cursor[k], uses, "slot {} copy accounting", k);
    }

    // Loss = Σ_k out_k (scalar Adds, then Return). Chain of Adds.
    let mut total = outs[0].clone();
    for k in 1..d {
        total = push1(
            &mut bs,
            &mut next,
            Rhs::Prim {
                op: PrimOp::Add,
                args: vec![total, outs[k].clone()],
            },
        );
    }

    Body {
        bindings: bs,
        terminator: Terminator::Return { val: total },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        // Tiny xorshift for determinism without deps.
        let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s as f64 / u64::MAX as f64) as f32 - 0.5) * 2.0 * scale
            })
            .collect()
    }

    #[test]
    fn phase_dynamics_never_touch_log_mag_bit_for_bit() {
        let d = 4;
        let gate = KuramotoPhaseGate {
            d,
            n_actions: 1,
            omega: seeded(1, d, 1.0),
            w: seeded(2, d * d, 0.5),
            log_eta: vec![0.2_f32.ln()],
        };
        let mut st = PolarState {
            log_mag: seeded(3, d, 2.0),
            phase: seeded(4, d, 3.0),
            winding: vec![0; d],
        };
        let mag_before = st.log_mag.clone();
        for _ in 0..64 {
            gate.forward(&mut st, 0);
        }
        // Bit-for-bit. Not approx.
        assert_eq!(st.log_mag, mag_before);
    }

    #[test]
    fn winding_accumulates_under_constant_drive() {
        // omega big, coupling zero → each step advances phase by eta·omega.
        let d = 1;
        let gate = KuramotoPhaseGate {
            d,
            n_actions: 1,
            omega: vec![1.0],
            w: vec![0.0],
            log_eta: vec![1.0_f32.ln()], // eta = 1
        };
        let mut st = PolarState::unit(1);
        let steps = 100;
        for _ in 0..steps {
            gate.forward(&mut st, 0);
        }
        // Total phase = 100 rad; branch-reduced remainder + exact winding.
        assert!((st.total_phase_f64(0) - 100.0).abs() < 1e-3);
        let expected_wind = ((100.0f64 + std::f64::consts::PI) / std::f64::consts::TAU).floor() as i32;
        assert_eq!(st.winding[0], expected_wind);
        assert!(st.phase[0] > -std::f32::consts::PI && st.phase[0] <= std::f32::consts::PI);
    }

    #[test]
    fn backward_matches_finite_difference() {
        let d = 3;
        let gate = KuramotoPhaseGate {
            d,
            n_actions: 1,
            omega: seeded(10, d, 0.7),
            w: seeded(11, d * d, 0.6),
            log_eta: vec![0.3_f32.ln()],
        };
        let p0 = seeded(12, d, 1.5);
        let d_next = seeded(13, d, 1.0);

        let mut d_prev = vec![0.0f32; d];
        let mut grads = gate.new_grads();
        gate.backward(&p0, 0, &d_next, &mut d_prev, &mut grads);

        let loss = |g: &KuramotoPhaseGate, p: &[f32]| -> f32 {
            let mut st = PolarState {
                log_mag: vec![0.0; d],
                phase: p.to_vec(),
                winding: vec![0; d],
            };
            g.forward(&mut st, 0);
            (0..d).map(|k| st.total_phase_f64(k) as f32 * d_next[k]).sum()
        };

        let h = 1e-3f32;
        // d_prev FD
        for k in 0..d {
            let mut pp = p0.clone();
            pp[k] += h;
            let mut pm = p0.clone();
            pm[k] -= h;
            let fd = (loss(&gate, &pp) - loss(&gate, &pm)) / (2.0 * h);
            assert!(
                (d_prev[k] - fd).abs() < 5e-3,
                "d_prev[{}] {} vs FD {}",
                k,
                d_prev[k],
                fd
            );
        }
        // omega FD
        for k in 0..d {
            let mut gp = gate.clone();
            gp.omega[k] += h;
            let mut gm = gate.clone();
            gm.omega[k] -= h;
            let fd = (loss(&gp, &p0) - loss(&gm, &p0)) / (2.0 * h);
            assert!(
                (grads.omega[k] - fd).abs() < 5e-3,
                "omega[{}] {} vs FD {}",
                k,
                grads.omega[k],
                fd
            );
        }
        // w FD (spot check a few)
        for &i in &[0usize, d + 1, d * d - 1] {
            let mut gp = gate.clone();
            gp.w[i] += h;
            let mut gm = gate.clone();
            gm.w[i] -= h;
            let fd = (loss(&gp, &p0) - loss(&gm, &p0)) / (2.0 * h);
            assert!(
                (grads.w[i] - fd).abs() < 5e-3,
                "w[{}] {} vs FD {}",
                i,
                grads.w[i],
                fd
            );
        }
        // log_eta FD
        {
            let mut gp = gate.clone();
            gp.log_eta[0] += h;
            let mut gm = gate.clone();
            gm.log_eta[0] -= h;
            let fd = (loss(&gp, &p0) - loss(&gm, &p0)) / (2.0 * h);
            assert!(
                (grads.log_eta[0] - fd).abs() < 5e-3,
                "log_eta {} vs FD {}",
                grads.log_eta[0],
                fd
            );
        }
    }

    #[test]
    fn exact_where_cartesian_eps_guard_biases() {
        // In the small-magnitude regime the cartesian gate's eps guard
        // (denominator max(r_j·r_k, eps)) shrinks the effective coupling.
        // The phase rep has no magnitudes in the coupling at all — the
        // SAME phases give the SAME Δp at ANY magnitude. Demonstrate:
        // phase-rep Δp is invariant to log_mag; a hand-computed cartesian
        // sin_diff with guard at tiny r deviates from the true sin.
        let (pj, pk) = (0.7f32, -0.4f32);
        let true_sin = (pj - pk).sin();

        // Cartesian slots with r = 1e-8 each; guard eps = 1e-6.
        let r = 1e-8f32;
        let (re_j, im_j) = (r * pj.cos(), r * pj.sin());
        let (re_k, im_k) = (r * pk.cos(), r * pk.sin());
        let eps = 1e-6f32;
        let guarded = (im_j * re_k - re_j * im_k) / (r * r).max(eps);
        // Guard makes it ~ (r²/eps)·sin — crushed by 4 orders of magnitude.
        assert!(guarded.abs() < 1e-3 * true_sin.abs());

        // Phase rep: exact, magnitude-independent.
        let d = 2;
        let gate = KuramotoPhaseGate {
            d,
            n_actions: 1,
            omega: vec![0.0; 2],
            w: vec![0.0, 1.0, 0.0, 0.0], // row 0 couples to slot 1 only
            log_eta: vec![0.0],          // eta = 1
        };
        let mut quiet = PolarState {
            log_mag: vec![-18.4, -18.4], // r ≈ 1e-8
            phase: vec![pk, pj],
            winding: vec![0; 2],
        };
        let mut loud = PolarState {
            log_mag: vec![3.0, 3.0],
            phase: vec![pk, pj],
            winding: vec![0; 2],
        };
        gate.forward(&mut quiet, 0);
        gate.forward(&mut loud, 0);
        let dp_quiet = quiet.phase[0] - pk;
        let dp_loud = loud.phase[0] - pk;
        assert!((dp_quiet - true_sin).abs() < 1e-6);
        assert_eq!(dp_quiet, dp_loud); // magnitude-independent, exactly
    }

    #[test]
    fn anf_step_matches_cell_forward_and_fd_gradients() {
        // The step in the existing ANF alphabet — forward must equal the
        // cell forward; reverse adjoints must match FD.
        let d = 3;
        let omega = seeded(20, d, 0.8);
        let w = seeded(21, d * d, 0.5);
        let eta = 0.25f32;
        let p0 = seeded(22, d, 1.2);

        let body = kuramoto_phase_step_anf(d, &omega, &w, eta);

        let run = |p: &[f32]| -> (f32, AdjEnv) {
            let mut env = ValEnv::new();
            env.push_frame(p.iter().map(|&x| Tensor::scalar(x)).collect());
            let mut traces: Vec<JoinTrace> = Vec::new();
            let start = env.current_depth();
            let y = eval_forward(&body, &mut env, &mut traces).as_scalar();
            let mut adj = AdjEnv::new();
            adj.push_empty(d);
            let mut pos = traces.len();
            eval_reverse(
                &body,
                &env,
                Tensor::scalar(1.0),
                &mut adj,
                &traces,
                &mut pos,
                start,
            );
            (y, adj)
        };

        // Cell forward reference: loss = Σ_k out_k.
        let gate = KuramotoPhaseGate {
            d,
            n_actions: 1,
            omega: omega.clone(),
            w: w.clone(),
            log_eta: vec![eta.ln()],
        };
        let mut st = PolarState {
            log_mag: vec![0.0; d],
            phase: p0.clone(),
            winding: vec![0; d],
        };
        gate.forward(&mut st, 0);
        let expected: f32 = (0..d).map(|k| st.total_phase_f64(k) as f32).sum();

        let (y0, adj) = run(&p0);
        assert!((y0 - expected).abs() < 1e-4, "anf {} vs cell {}", y0, expected);

        let h = 1e-3f32;
        for k in 0..d {
            let mut pp = p0.clone();
            pp[k] += h;
            let mut pm = p0.clone();
            pm[k] -= h;
            let (yp, _) = run(&pp);
            let (ym, _) = run(&pm);
            let fd = (yp - ym) / (2.0 * h);
            let an = adj
                .get(&LocalVar {
                    level_depth: 0,
                    slot: k as u32,
                })
                .expect("input adjoint")
                .as_scalar();
            assert!(
                (an - fd).abs() < 5e-3,
                "d p[{}]: analytic {} vs FD {}",
                k,
                an,
                fd
            );
        }
    }
}
