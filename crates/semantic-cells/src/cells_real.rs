//! Real-valued cells from the femto suite.
//!
//! Each cell has (i) a hand-written forward, (ii) a hand-written backward that adds to
//! d_prev and grads, and (iii) a tape mirror `forward_on_tape` for grad-checking.
//!
//! Naming and formulas match `docs/femto_paired_slot_experiments.pdf` §Experiment 1 & 4.
//!
//! The cells that appear in the femto bake-off (Exp 1):
//!   - PlainTanh      : s := tanh(W s)
//!   - Leaky          : s := (1-g) s + g tanh(W s)
//!   - Residual       : s := s + α tanh(W · rms(s))
//!   - RmsResidual    : s := rms(s + α tanh(W · rms(s)))
//!
//! Additional cells from Exp 4:
//!   - Additive       : s := s + c[action]
//!   - LearnedGain    : s := s + σ(g[action]) · Δ(s, action)
//!
//! And the traditional baseline used in Exp 2:
//!   - Gru            : gated recurrent unit, minimal variant
//!
//! Every cell is parameterized by an action id (which selects a per-action W, c, or gate).
//! In the femto Exp 1 bake-off the cell parameters are fixed random orthogonal matrices —
//! the point is to test gradient transport, not learning. In Exp 2 they are learned.

use crate::cell::{ActionId, Cell, TrainableCell};
use crate::state::{SemanticState, StateKind};
use crate::tape_ext::Tape;

// --------------------------------------------------------------------------
// PlainTanh: s := tanh(W_a s)
// --------------------------------------------------------------------------

/// Plain tanh replacement: `s := tanh(W_action * s)`.
///
/// One weight matrix W_a per action. Simplest recurrence; expected to lose gradient
/// geometrically with depth due to tanh contraction.
pub struct PlainTanh {
    pub d: usize,
    pub n_actions: usize,
    /// row-major (n_actions, d, d). W_a[i, j] = w[a*d*d + i*d + j].
    pub w: Vec<f32>,
}

pub struct PlainTanhGrads {
    pub w: Vec<f32>,
}

impl PlainTanh {
    pub fn w_of(&self, a: usize) -> &[f32] {
        &self.w[a * self.d * self.d..(a + 1) * self.d * self.d]
    }
}

impl Cell for PlainTanh {
    fn state_kind(&self) -> StateKind { StateKind::Real }

    fn semantic_dim(&self) -> usize { self.d }

    fn n_actions(&self) -> usize { self.n_actions }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
            let s = prev.as_slice();
            let n = next.as_mut_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            for i in 0..d {
                let mut acc = 0.0f32;
                for j in 0..d {
                    acc += w[i * d + j] * s[j];
                }
                n[i] = acc.tanh();
            }
        }
}

impl TrainableCell for PlainTanh {
    type Grads = PlainTanhGrads;

    fn backward(
            &self,
            prev: &SemanticState,
            action: ActionId,
            d_next: &[f32],
            d_prev: &mut [f32],
            grads: &mut Self::Grads,
        ) {
            let s = prev.as_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let a_offset = action.0 as usize * d * d;
    
            // Recompute pre-activation and post-activation for backward
            // (memory-cheap; kit tolerates recomputation).
            for i in 0..d {
                let mut pre = 0.0f32;
                for j in 0..d {
                    pre += w[i * d + j] * s[j];
                }
                let post = pre.tanh();
                // dL/d(pre_i) = dL/d(post_i) * (1 - post_i^2)
                let dpre = d_next[i] * (1.0 - post * post);
                // d(pre_i)/d(s_j) = w[i,j]; d(pre_i)/d(w[i,j]) = s_j
                for j in 0..d {
                    d_prev[j] += dpre * w[i * d + j];
                    grads.w[a_offset + i * d + j] += dpre * s[j];
                }
            }
        }

    fn forward_on_tape(
            &self,
            tape: &mut Tape,
            prev_nodes: &[usize],
            action: ActionId,
        ) -> Vec<usize> {
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let mut out = Vec::with_capacity(d);
            for i in 0..d {
                // pre = Σ_j w[i,j] * s[j]
                let mut acc = tape.leaf(0.0);
                for j in 0..d {
                    let wij = tape.leaf(w[i * d + j]);
                    let term = tape.mul(wij, prev_nodes[j]);
                    acc = tape.add(acc, term);
                }
                let post = tape.tanh(acc);
                out.push(post);
            }
            out
        }

    fn new_grads(&self) -> Self::Grads {
            PlainTanhGrads {
                w: vec![0.0; self.n_actions * self.d * self.d],
            }
        }
}


// --------------------------------------------------------------------------
// Leaky: s := (1-g) s + g tanh(W_a s)
// --------------------------------------------------------------------------

/// Leaky replacement. `g` is a *fixed* scalar in [0, 1]. Gates 0.1 and 0.01 appear in
/// the femto bake-off. Not a learnable parameter here (the femto experiment fixed it).
pub struct Leaky {
    pub d: usize,
    pub n_actions: usize,
    pub w: Vec<f32>,
    pub g: f32,
}

pub struct LeakyGrads {
    pub w: Vec<f32>,
}

impl Leaky {
    pub fn w_of(&self, a: usize) -> &[f32] {
        &self.w[a * self.d * self.d..(a + 1) * self.d * self.d]
    }
}

impl Cell for Leaky {
    fn state_kind(&self) -> StateKind { StateKind::Real }

    fn semantic_dim(&self) -> usize { self.d }

    fn n_actions(&self) -> usize { self.n_actions }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
            let s = prev.as_slice();
            let n = next.as_mut_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let g = self.g;
            for i in 0..d {
                let mut pre = 0.0f32;
                for j in 0..d {
                    pre += w[i * d + j] * s[j];
                }
                let post = pre.tanh();
                n[i] = (1.0 - g) * s[i] + g * post;
            }
        }
}

impl TrainableCell for Leaky {
    type Grads = LeakyGrads;

    fn backward(
            &self,
            prev: &SemanticState,
            action: ActionId,
            d_next: &[f32],
            d_prev: &mut [f32],
            grads: &mut Self::Grads,
        ) {
            let s = prev.as_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let g = self.g;
            let a_offset = action.0 as usize * d * d;
    
            for i in 0..d {
                // Skip-path contribution: n_i = (1-g)*s_i + g*post, so d(n_i)/d(s_i) has a (1-g)
                // component in addition to the W-path.
                d_prev[i] += d_next[i] * (1.0 - g);
    
                let mut pre = 0.0f32;
                for j in 0..d {
                    pre += w[i * d + j] * s[j];
                }
                let post = pre.tanh();
                let dpre = d_next[i] * g * (1.0 - post * post);
                for j in 0..d {
                    d_prev[j] += dpre * w[i * d + j];
                    grads.w[a_offset + i * d + j] += dpre * s[j];
                }
            }
        }

    fn forward_on_tape(
            &self,
            tape: &mut Tape,
            prev_nodes: &[usize],
            action: ActionId,
        ) -> Vec<usize> {
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let g = self.g;
            let mut out = Vec::with_capacity(d);
            for i in 0..d {
                let mut acc = tape.leaf(0.0);
                for j in 0..d {
                    let wij = tape.leaf(w[i * d + j]);
                    let term = tape.mul(wij, prev_nodes[j]);
                    acc = tape.add(acc, term);
                }
                let post = tape.tanh(acc);
                let g_post = tape.muls(post, g);
                let one_minus_g_s = tape.muls(prev_nodes[i], 1.0 - g);
                let sum = tape.add(one_minus_g_s, g_post);
                out.push(sum);
            }
            out
        }

    fn new_grads(&self) -> Self::Grads {
            LeakyGrads { w: vec![0.0; self.n_actions * self.d * self.d] }
        }
}


// --------------------------------------------------------------------------
// Residual: s := s + α tanh(W · rms(s))
// --------------------------------------------------------------------------

/// RMS normalize a vector in-place (returns normalized values without modifying input).
/// rms(s) = s / sqrt(mean(s^2) + eps).
fn rms_forward(s: &[f32], eps: f32) -> (Vec<f32>, f32) {
    let d = s.len();
    let mean_sq = s.iter().map(|x| x * x).sum::<f32>() / d as f32;
    let scale = (mean_sq + eps).sqrt();
    let normed: Vec<f32> = s.iter().map(|&x| x / scale).collect();
    (normed, scale)
}

/// Backward for rms: given adjoint of the normalized output, return adjoint of the input.
/// If y_i = s_i / scale and scale = sqrt(mean(s^2) + eps), then
/// dL/ds_i = dL/dy_i / scale - (1 / (d * scale^3)) * s_i * Σ_k (dL/dy_k * s_k).
fn rms_backward(s: &[f32], d_normed: &[f32], scale: f32) -> Vec<f32> {
    let d = s.len();
    let s2 = d as f32 * scale * scale;   // d * (mean + eps) ≈ Σ s^2 + d*eps
    let scale3 = s2 * scale;             // d * scale^3
    let dot: f32 = d_normed.iter().zip(s.iter()).map(|(a, b)| a * b).sum();
    let mut out = vec![0.0f32; d];
    for i in 0..d {
        out[i] = d_normed[i] / scale - s[i] * dot / scale3;
    }
    out
}

/// Residual: `s := s + α tanh(W_a · rms(s))`. NO output normalization; expected to
/// explode with depth (femto Exp 1 shows median → 15.4 at T=256).
pub struct Residual {
    pub d: usize,
    pub n_actions: usize,
    pub w: Vec<f32>,
    pub alpha: f32,
    pub eps: f32,
}

pub struct ResidualGrads {
    pub w: Vec<f32>,
}

impl Residual {
    pub fn w_of(&self, a: usize) -> &[f32] {
        &self.w[a * self.d * self.d..(a + 1) * self.d * self.d]
    }
}

impl Cell for Residual {
    fn state_kind(&self) -> StateKind { StateKind::Real }

    fn semantic_dim(&self) -> usize { self.d }

    fn n_actions(&self) -> usize { self.n_actions }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
            let s = prev.as_slice();
            let n = next.as_mut_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let (rms, _scale) = rms_forward(s, self.eps);
            for i in 0..d {
                let mut pre = 0.0f32;
                for j in 0..d {
                    pre += w[i * d + j] * rms[j];
                }
                n[i] = s[i] + self.alpha * pre.tanh();
            }
        }
}

impl TrainableCell for Residual {
    type Grads = ResidualGrads;

    fn backward(
            &self,
            prev: &SemanticState,
            action: ActionId,
            d_next: &[f32],
            d_prev: &mut [f32],
            grads: &mut Self::Grads,
        ) {
            let s = prev.as_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let alpha = self.alpha;
            let a_offset = action.0 as usize * d * d;
    
            // Recompute forward intermediates
            let (rms, scale) = rms_forward(s, self.eps);
            let mut pre = vec![0.0f32; d];
            for i in 0..d {
                for j in 0..d {
                    pre[i] += w[i * d + j] * rms[j];
                }
            }
    
            // n_i = s_i + α tanh(pre_i)
            // dL/ds_i (direct skip)
            for i in 0..d {
                d_prev[i] += d_next[i];
            }
            // dL/d(pre_i) = d_next[i] * α * (1 - tanh^2(pre_i))
            let mut d_rms = vec![0.0f32; d];
            for i in 0..d {
                let post = pre[i].tanh();
                let dpre = d_next[i] * alpha * (1.0 - post * post);
                for j in 0..d {
                    d_rms[j] += dpre * w[i * d + j];
                    grads.w[a_offset + i * d + j] += dpre * rms[j];
                }
            }
            // dL/ds via the rms path
            let d_from_rms = rms_backward(s, &d_rms, scale);
            for i in 0..d {
                d_prev[i] += d_from_rms[i];
            }
        }

    fn forward_on_tape(
            &self,
            tape: &mut Tape,
            prev_nodes: &[usize],
            action: ActionId,
        ) -> Vec<usize> {
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let alpha = self.alpha;
            let eps = self.eps;
    
            // rms(s) on tape
            let mut sum_sq = tape.leaf(0.0);
            for &n in prev_nodes {
                let sq = tape.mul(n, n);
                sum_sq = tape.add(sum_sq, sq);
            }
            let mean_sq = tape.muls(sum_sq, 1.0 / d as f32);
            let eps_n = tape.leaf(eps);
            let mean_plus_eps = tape.add(mean_sq, eps_n);
            let scale = tape.sqrt(mean_plus_eps);
            let inv_scale = tape.recip(scale);
            let rms: Vec<usize> = prev_nodes.iter().map(|&n| tape.mul(n, inv_scale)).collect();
    
            let mut out = Vec::with_capacity(d);
            for i in 0..d {
                let mut acc = tape.leaf(0.0);
                for j in 0..d {
                    let wij = tape.leaf(w[i * d + j]);
                    let term = tape.mul(wij, rms[j]);
                    acc = tape.add(acc, term);
                }
                let post = tape.tanh(acc);
                let a_post = tape.muls(post, alpha);
                let ni = tape.add(prev_nodes[i], a_post);
                out.push(ni);
            }
            out
        }

    fn new_grads(&self) -> Self::Grads {
            ResidualGrads { w: vec![0.0; self.n_actions * self.d * self.d] }
        }
}


// --------------------------------------------------------------------------
// RmsResidual: s := rms(s + α tanh(W · rms(s)))
// --------------------------------------------------------------------------

/// RMS-normalized residual. Approximates the modern transformer residual-plus-norm stack.
/// Femto Exp 1 shows this stays bounded (median ≈ 1.05 at T=256) but has substantial
/// seed variance (p10=0.54, p90=2.4).
pub struct RmsResidual {
    pub d: usize,
    pub n_actions: usize,
    pub w: Vec<f32>,
    pub alpha: f32,
    pub eps: f32,
}

pub struct RmsResidualGrads {
    pub w: Vec<f32>,
}

impl RmsResidual {
    pub fn w_of(&self, a: usize) -> &[f32] {
        &self.w[a * self.d * self.d..(a + 1) * self.d * self.d]
    }
}

impl Cell for RmsResidual {
    fn state_kind(&self) -> StateKind { StateKind::Real }

    fn semantic_dim(&self) -> usize { self.d }

    fn n_actions(&self) -> usize { self.n_actions }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
            let s = prev.as_slice();
            let n = next.as_mut_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let (rms_in, _) = rms_forward(s, self.eps);
    
            // inner = s + α tanh(W rms_in)
            let mut inner = vec![0.0f32; d];
            for i in 0..d {
                let mut pre = 0.0f32;
                for j in 0..d {
                    pre += w[i * d + j] * rms_in[j];
                }
                inner[i] = s[i] + self.alpha * pre.tanh();
            }
            let (rms_out, _) = rms_forward(&inner, self.eps);
            n.copy_from_slice(&rms_out);
        }
}

impl TrainableCell for RmsResidual {
    type Grads = RmsResidualGrads;

    fn backward(
            &self,
            prev: &SemanticState,
            action: ActionId,
            d_next: &[f32],
            d_prev: &mut [f32],
            grads: &mut Self::Grads,
        ) {
            let s = prev.as_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let alpha = self.alpha;
            let a_offset = action.0 as usize * d * d;
    
            // Forward with intermediates saved
            let (rms_in, scale_in) = rms_forward(s, self.eps);
            let mut pre = vec![0.0f32; d];
            let mut inner = vec![0.0f32; d];
            for i in 0..d {
                for j in 0..d {
                    pre[i] += w[i * d + j] * rms_in[j];
                }
                inner[i] = s[i] + alpha * pre[i].tanh();
            }
            let (_, scale_out) = rms_forward(&inner, self.eps);
    
            // Backward through outer rms: d_next → d_inner
            let d_inner = rms_backward(&inner, d_next, scale_out);
    
            // d_inner splits: skip → d_prev direct add, W-path → d_rms_in and grads.w
            for i in 0..d {
                d_prev[i] += d_inner[i]; // skip
            }
            let mut d_rms_in = vec![0.0f32; d];
            for i in 0..d {
                let post = pre[i].tanh();
                let dpre = d_inner[i] * alpha * (1.0 - post * post);
                for j in 0..d {
                    d_rms_in[j] += dpre * w[i * d + j];
                    grads.w[a_offset + i * d + j] += dpre * rms_in[j];
                }
            }
    
            // Backward through inner rms
            let d_from_inner_rms = rms_backward(s, &d_rms_in, scale_in);
            for i in 0..d {
                d_prev[i] += d_from_inner_rms[i];
            }
        }

    fn forward_on_tape(
            &self,
            tape: &mut Tape,
            prev_nodes: &[usize],
            action: ActionId,
        ) -> Vec<usize> {
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let alpha = self.alpha;
            let eps = self.eps;
    
            // rms_in on tape
            let rms_in_nodes = rms_on_tape(tape, prev_nodes, eps);
    
            // inner_i = s_i + α tanh(Σ_j w[i,j] * rms_in_j)
            let mut inner = Vec::with_capacity(d);
            for i in 0..d {
                let mut acc = tape.leaf(0.0);
                for j in 0..d {
                    let wij = tape.leaf(w[i * d + j]);
                    let term = tape.mul(wij, rms_in_nodes[j]);
                    acc = tape.add(acc, term);
                }
                let post = tape.tanh(acc);
                let a_post = tape.muls(post, alpha);
                let ni = tape.add(prev_nodes[i], a_post);
                inner.push(ni);
            }
    
            rms_on_tape(tape, &inner, eps)
        }

    fn new_grads(&self) -> Self::Grads {
            RmsResidualGrads { w: vec![0.0; self.n_actions * self.d * self.d] }
        }
}


fn rms_on_tape(tape: &mut Tape, xs: &[usize], eps: f32) -> Vec<usize> {
    let d = xs.len();
    let mut sum_sq = tape.leaf(0.0);
    for &n in xs {
        let sq = tape.mul(n, n);
        sum_sq = tape.add(sum_sq, sq);
    }
    let mean_sq = tape.muls(sum_sq, 1.0 / d as f32);
    let eps_n = tape.leaf(eps);
    let mean_plus_eps = tape.add(mean_sq, eps_n);
    let scale = tape.sqrt(mean_plus_eps);
    let inv_scale = tape.recip(scale);
    xs.iter().map(|&n| tape.mul(n, inv_scale)).collect()
}

// --------------------------------------------------------------------------
// Additive: s := s + c[action]
// --------------------------------------------------------------------------

/// Additive concept vectors. Femto Exp 4: fits training range (~99%) but extrapolates
/// only at 22-26%. Exactly identity gradient. Included as a baseline that ISN'T the
/// answer despite having perfect transport.
pub struct Additive {
    pub d: usize,
    pub n_actions: usize,
    /// c stored (n_actions, d): c[a, i] at c[a*d + i].
    pub c: Vec<f32>,
}

pub struct AdditiveGrads {
    pub c: Vec<f32>,
}

impl Cell for Additive {
    fn state_kind(&self) -> StateKind { StateKind::Real }

    fn semantic_dim(&self) -> usize { self.d }

    fn n_actions(&self) -> usize { self.n_actions }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
            let s = prev.as_slice();
            let n = next.as_mut_slice();
            let d = self.d;
            let a = action.0 as usize;
            for i in 0..d {
                n[i] = s[i] + self.c[a * d + i];
            }
        }
}

impl TrainableCell for Additive {
    type Grads = AdditiveGrads;

    fn backward(
            &self,
            _prev: &SemanticState,
            action: ActionId,
            d_next: &[f32],
            d_prev: &mut [f32],
            grads: &mut Self::Grads,
        ) {
            let d = self.d;
            let a = action.0 as usize;
            for i in 0..d {
                d_prev[i] += d_next[i];        // identity gradient
                grads.c[a * d + i] += d_next[i];
            }
        }

    fn forward_on_tape(
            &self,
            tape: &mut Tape,
            prev_nodes: &[usize],
            action: ActionId,
        ) -> Vec<usize> {
            let d = self.d;
            let a = action.0 as usize;
            let mut out = Vec::with_capacity(d);
            for i in 0..d {
                let ci = tape.leaf(self.c[a * d + i]);
                let ni = tape.add(prev_nodes[i], ci);
                out.push(ni);
            }
            out
        }

    fn new_grads(&self) -> Self::Grads {
            AdditiveGrads { c: vec![0.0; self.n_actions * self.d] }
        }
}


// --------------------------------------------------------------------------
// LearnedGain: s := s + σ(g_a) * Δ(s, a)
// --------------------------------------------------------------------------

/// Learned residual gain. Uses σ(g_a) as a scalar-per-action gate multiplying a
/// tanh(W_a s) update. Femto Exp 4: fits training but extrapolates poorly (24-26%);
/// gradients grow to 9.5-21.2 through 128 steps.
pub struct LearnedGain {
    pub d: usize,
    pub n_actions: usize,
    /// W[a, i, j] at w[a*d*d + i*d + j]
    pub w: Vec<f32>,
    /// gate pre-sigmoid, one per action
    pub g: Vec<f32>,
}

pub struct LearnedGainGrads {
    pub w: Vec<f32>,
    pub g: Vec<f32>,
}

impl LearnedGain {
    pub fn w_of(&self, a: usize) -> &[f32] {
        &self.w[a * self.d * self.d..(a + 1) * self.d * self.d]
    }
}

impl Cell for LearnedGain {
    fn state_kind(&self) -> StateKind { StateKind::Real }

    fn semantic_dim(&self) -> usize { self.d }

    fn n_actions(&self) -> usize { self.n_actions }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
            let s = prev.as_slice();
            let n = next.as_mut_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let a = action.0 as usize;
            let gate = 1.0 / (1.0 + (-self.g[a]).exp());
            for i in 0..d {
                let mut pre = 0.0f32;
                for j in 0..d {
                    pre += w[i * d + j] * s[j];
                }
                n[i] = s[i] + gate * pre.tanh();
            }
        }
}

impl TrainableCell for LearnedGain {
    type Grads = LearnedGainGrads;

    fn backward(
            &self,
            prev: &SemanticState,
            action: ActionId,
            d_next: &[f32],
            d_prev: &mut [f32],
            grads: &mut Self::Grads,
        ) {
            let s = prev.as_slice();
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let a = action.0 as usize;
            let a_w = a * d * d;
    
            let gate = 1.0 / (1.0 + (-self.g[a]).exp());
            // dgate/dg = gate * (1 - gate)
            let dgate_dg = gate * (1.0 - gate);
    
            // Recompute pre & post
            let mut pre = vec![0.0f32; d];
            let mut post = vec![0.0f32; d];
            for i in 0..d {
                for j in 0..d {
                    pre[i] += w[i * d + j] * s[j];
                }
                post[i] = pre[i].tanh();
            }
    
            // skip term
            for i in 0..d {
                d_prev[i] += d_next[i];
            }
    
            // update term: gate * post[i]
            // d/dgate = Σ d_next[i] * post[i]
            let dgate_sum: f32 = (0..d).map(|i| d_next[i] * post[i]).sum();
            grads.g[a] += dgate_sum * dgate_dg;
    
            // d(gate*post)/d(post_i) = gate; d(post_i)/d(pre_i) = 1 - post^2
            for i in 0..d {
                let dpre = d_next[i] * gate * (1.0 - post[i] * post[i]);
                for j in 0..d {
                    d_prev[j] += dpre * w[i * d + j];
                    grads.w[a_w + i * d + j] += dpre * s[j];
                }
            }
        }

    fn forward_on_tape(
            &self,
            tape: &mut Tape,
            prev_nodes: &[usize],
            action: ActionId,
        ) -> Vec<usize> {
            let w = self.w_of(action.0 as usize);
            let d = self.d;
            let a = action.0 as usize;
            let g_node = tape.leaf(self.g[a]);
            let gate = tape.sigmoid(g_node);
            let mut out = Vec::with_capacity(d);
            for i in 0..d {
                let mut acc = tape.leaf(0.0);
                for j in 0..d {
                    let wij = tape.leaf(w[i * d + j]);
                    let term = tape.mul(wij, prev_nodes[j]);
                    acc = tape.add(acc, term);
                }
                let post = tape.tanh(acc);
                let gp = tape.mul(gate, post);
                let ni = tape.add(prev_nodes[i], gp);
                out.push(ni);
            }
            out
        }

    fn new_grads(&self) -> Self::Grads {
            LearnedGainGrads {
                w: vec![0.0; self.n_actions * self.d * self.d],
                g: vec![0.0; self.n_actions],
            }
        }
}


// --------------------------------------------------------------------------
// Gru: minimal gated recurrent unit
// --------------------------------------------------------------------------

/// Minimal GRU-style cell. The femto Exp 2 baseline. Each action selects W_z, W_r, W_h
/// (update, reset, candidate). z = σ(W_z s); r = σ(W_r s); h~ = tanh(W_h (r ⊙ s));
/// s' = (1-z) ⊙ s + z ⊙ h~.
///
/// Simplified: no separate input embedding — action-selected weights only. Sufficient
/// for femto-style tasks where "input" is the action id itself.
pub struct Gru {
    pub d: usize,
    pub n_actions: usize,
    pub w_z: Vec<f32>,
    pub w_r: Vec<f32>,
    pub w_h: Vec<f32>,
}

pub struct GruGrads {
    pub w_z: Vec<f32>,
    pub w_r: Vec<f32>,
    pub w_h: Vec<f32>,
}

impl Gru {
    pub fn w_z_of(&self, a: usize) -> &[f32] { &self.w_z[a * self.d * self.d..(a+1) * self.d * self.d] }
    pub fn w_r_of(&self, a: usize) -> &[f32] { &self.w_r[a * self.d * self.d..(a+1) * self.d * self.d] }
    pub fn w_h_of(&self, a: usize) -> &[f32] { &self.w_h[a * self.d * self.d..(a+1) * self.d * self.d] }
}

impl Cell for Gru {
    fn state_kind(&self) -> StateKind { StateKind::Real }

    fn semantic_dim(&self) -> usize { self.d }

    fn n_actions(&self) -> usize { self.n_actions }

    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
            let s = prev.as_slice();
            let n = next.as_mut_slice();
            let d = self.d;
            let a = action.0 as usize;
            let wz = self.w_z_of(a);
            let wr = self.w_r_of(a);
            let wh = self.w_h_of(a);
    
            let mut z = vec![0.0f32; d];
            let mut r = vec![0.0f32; d];
            for i in 0..d {
                let mut zpre = 0.0f32;
                let mut rpre = 0.0f32;
                for j in 0..d {
                    zpre += wz[i*d+j] * s[j];
                    rpre += wr[i*d+j] * s[j];
                }
                z[i] = 1.0 / (1.0 + (-zpre).exp());
                r[i] = 1.0 / (1.0 + (-rpre).exp());
            }
            for i in 0..d {
                let mut hpre = 0.0f32;
                for j in 0..d {
                    hpre += wh[i*d+j] * (r[j] * s[j]);
                }
                let ht = hpre.tanh();
                n[i] = (1.0 - z[i]) * s[i] + z[i] * ht;
            }
        }
}

impl TrainableCell for Gru {
    type Grads = GruGrads;

    fn backward(
            &self,
            prev: &SemanticState,
            action: ActionId,
            d_next: &[f32],
            d_prev: &mut [f32],
            grads: &mut Self::Grads,
        ) {
            // Recompute all intermediates then chain rule.
            let s = prev.as_slice();
            let d = self.d;
            let a = action.0 as usize;
            let a_w = a * d * d;
            let wz = self.w_z_of(a);
            let wr = self.w_r_of(a);
            let wh = self.w_h_of(a);
    
            let mut z = vec![0.0f32; d];
            let mut r = vec![0.0f32; d];
            let mut zpre_v = vec![0.0f32; d];
            let mut rpre_v = vec![0.0f32; d];
            for i in 0..d {
                let mut zpre = 0.0f32;
                let mut rpre = 0.0f32;
                for j in 0..d {
                    zpre += wz[i*d+j] * s[j];
                    rpre += wr[i*d+j] * s[j];
                }
                zpre_v[i] = zpre;
                rpre_v[i] = rpre;
                z[i] = 1.0 / (1.0 + (-zpre).exp());
                r[i] = 1.0 / (1.0 + (-rpre).exp());
            }
            let mut hpre_v = vec![0.0f32; d];
            let mut ht_v = vec![0.0f32; d];
            for i in 0..d {
                let mut hpre = 0.0f32;
                for j in 0..d {
                    hpre += wh[i*d+j] * (r[j] * s[j]);
                }
                hpre_v[i] = hpre;
                ht_v[i] = hpre.tanh();
            }
    
            // n_i = (1 - z_i) * s_i + z_i * ht_i
            // gradients:
            //   d/dz_i     = d_next[i] * (ht_i - s_i)
            //   d/ds_i    += d_next[i] * (1 - z_i)  (from skip)
            //   d/dht_i    = d_next[i] * z_i
            let mut d_z = vec![0.0f32; d];
            let mut d_ht = vec![0.0f32; d];
            for i in 0..d {
                d_z[i] = d_next[i] * (ht_v[i] - s[i]);
                d_prev[i] += d_next[i] * (1.0 - z[i]);
                d_ht[i] = d_next[i] * z[i];
            }
    
            // d_ht → hpre → w_h & (r ⊙ s) → r, s (via r), s (via s)
            for i in 0..d {
                let dhp = d_ht[i] * (1.0 - ht_v[i] * ht_v[i]);
                for j in 0..d {
                    // hpre_i = Σ wh[i,j] * (r[j]*s[j])
                    grads.w_h[a_w + i*d + j] += dhp * (r[j] * s[j]);
                    // d/dr_j via wh[i,j] * s[j]
                    let d_rj = dhp * wh[i*d+j] * s[j];
                    // d/ds_j via wh[i,j] * r[j]
                    let d_sj = dhp * wh[i*d+j] * r[j];
                    // r_j = σ(rpre_j) so d/drpre_j = d_rj * r_j * (1-r_j); accumulate later.
                    // Do it inline: rpre_j = Σ wr[j,k] * s[k]
                    let d_rpre_j = d_rj * r[j] * (1.0 - r[j]);
                    for k in 0..d {
                        grads.w_r[a_w + j*d + k] += d_rpre_j * s[k];
                        d_prev[k] += d_rpre_j * wr[j*d+k];
                    }
                    d_prev[j] += d_sj;
                }
            }
    
            // d_z → zpre → w_z, s
            for i in 0..d {
                let dzp = d_z[i] * z[i] * (1.0 - z[i]);
                for j in 0..d {
                    grads.w_z[a_w + i*d + j] += dzp * s[j];
                    d_prev[j] += dzp * wz[i*d+j];
                }
            }
    
            // Silence unused warnings for the pre-activations we kept.
            let _ = (zpre_v, rpre_v, hpre_v);
        }

    fn forward_on_tape(
            &self,
            tape: &mut Tape,
            prev_nodes: &[usize],
            action: ActionId,
        ) -> Vec<usize> {
            let d = self.d;
            let a = action.0 as usize;
            let wz = self.w_z_of(a);
            let wr = self.w_r_of(a);
            let wh = self.w_h_of(a);
    
            let mut z = Vec::with_capacity(d);
            let mut r = Vec::with_capacity(d);
            for i in 0..d {
                let mut zpre = tape.leaf(0.0);
                let mut rpre = tape.leaf(0.0);
                for j in 0..d {
                    let wzij = tape.leaf(wz[i*d+j]);
                    let wrij = tape.leaf(wr[i*d+j]);
                    let tz = tape.mul(wzij, prev_nodes[j]);
                    let tr = tape.mul(wrij, prev_nodes[j]);
                    zpre = tape.add(zpre, tz);
                    rpre = tape.add(rpre, tr);
                }
                z.push(tape.sigmoid(zpre));
                r.push(tape.sigmoid(rpre));
            }
    
            let mut out = Vec::with_capacity(d);
            for i in 0..d {
                let mut hpre = tape.leaf(0.0);
                for j in 0..d {
                    let whij = tape.leaf(wh[i*d+j]);
                    let rs = tape.mul(r[j], prev_nodes[j]);
                    let term = tape.mul(whij, rs);
                    hpre = tape.add(hpre, term);
                }
                let ht = tape.tanh(hpre);
                // n_i = (1 - z_i) * s_i + z_i * ht_i
                let one = tape.leaf(1.0);
                let one_minus_z = tape.sub(one, z[i]);
                let skip = tape.mul(one_minus_z, prev_nodes[i]);
                let upd = tape.mul(z[i], ht);
                let ni = tape.add(skip, upd);
                out.push(ni);
            }
            out
        }

    fn new_grads(&self) -> Self::Grads {
            GruGrads {
                w_z: vec![0.0; self.n_actions * self.d * self.d],
                w_r: vec![0.0; self.n_actions * self.d * self.d],
                w_h: vec![0.0; self.n_actions * self.d * self.d],
            }
        }
}


// --------------------------------------------------------------------------
// Grad-check tests: hand-written backward vs tape oracle
// --------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::rollout;


    // For a given cell C, sample random state and action, hand-backward, tape-backward,
    // compare gradients w.r.t. the state.
    fn check_cell_state_grad<C: TrainableCell>(
        cell: &C,
        state: &SemanticState,
        action: ActionId,
    ) -> f32 {
        let d = state.scalar_len();

        // Hand: L = <probe, s_next>
        let probe: Vec<f32> = (0..d).map(|i| (i as f32) * 0.1 - 0.3).collect();
        let mut d_prev_hand = vec![0.0f32; d];
        let mut grads = cell.new_grads();
        cell.backward(state, action, &probe, &mut d_prev_hand, &mut grads);

        // Tape oracle
        let mut tape = Tape::new();
        let prev_nodes: Vec<usize> = state.as_slice().iter().map(|&v| tape.leaf(v)).collect();
        let out_nodes = cell.forward_on_tape(&mut tape, &prev_nodes, action);

        // L = Σ probe_i * out_i
        let mut l = tape.leaf(0.0);
        for i in 0..d {
            let p = tape.leaf(probe[i]);
            let po = tape.mul(p, out_nodes[i]);
            l = tape.add(l, po);
        }
        let g = tape.backward(l);

        // Compare
        let mut worst = 0.0f32;
        for i in 0..d {
            let a = d_prev_hand[i];
            let b = g[prev_nodes[i]];
            let scale = a.abs().max(b.abs());
            let e = if scale > 1e-3 { (a - b).abs() / scale } else { (a - b).abs() };
            if e > worst { worst = e; }
        }
        worst
    }

    #[test]
    fn plain_tanh_grad_matches_tape() {
        let d = 6;
        let cell = PlainTanh {
            d,
            n_actions: 3,
            w: crate::test_util::seeded_uniform(1, 3 * d * d),
        };
        let s = SemanticState::Real(crate::test_util::seeded_uniform(2, d));
        let err = check_cell_state_grad(&cell, &s, ActionId(1));
        assert!(err < 1e-4, "plain tanh: worst error {}", err);
    }

    #[test]
    fn leaky_grad_matches_tape() {
        let d = 6;
        let cell = Leaky {
            d,
            n_actions: 3,
            w: crate::test_util::seeded_uniform(3, 3 * d * d),
            g: 0.1,
        };
        let s = SemanticState::Real(crate::test_util::seeded_uniform(4, d));
        let err = check_cell_state_grad(&cell, &s, ActionId(2));
        assert!(err < 1e-4, "leaky: worst error {}", err);
    }

    #[test]
    fn residual_grad_matches_tape() {
        let d = 6;
        let cell = Residual {
            d,
            n_actions: 3,
            w: crate::test_util::seeded_uniform(5, 3 * d * d),
            alpha: 0.1,
            eps: 1e-8,
        };
        let s = SemanticState::Real(crate::test_util::seeded_uniform(6, d));
        let err = check_cell_state_grad(&cell, &s, ActionId(0));
        assert!(err < 1e-3, "residual: worst error {}", err);
    }

    #[test]
    fn rms_residual_grad_matches_tape() {
        let d = 6;
        let cell = RmsResidual {
            d,
            n_actions: 3,
            w: crate::test_util::seeded_uniform(7, 3 * d * d),
            alpha: 0.1,
            eps: 1e-8,
        };
        let s = SemanticState::Real(crate::test_util::seeded_uniform(8, d));
        let err = check_cell_state_grad(&cell, &s, ActionId(1));
        assert!(err < 1e-3, "rms residual: worst error {}", err);
    }

    #[test]
    fn additive_grad_matches_tape() {
        let d = 6;
        let cell = Additive {
            d,
            n_actions: 3,
            c: crate::test_util::seeded_uniform(9, 3 * d),
        };
        let s = SemanticState::Real(crate::test_util::seeded_uniform(10, d));
        let err = check_cell_state_grad(&cell, &s, ActionId(2));
        assert!(err < 1e-5, "additive: worst error {}", err);
    }

    #[test]
    fn learned_gain_grad_matches_tape() {
        let d = 6;
        let cell = LearnedGain {
            d,
            n_actions: 3,
            w: crate::test_util::seeded_uniform(11, 3 * d * d),
            g: crate::test_util::seeded_uniform(12, 3),
        };
        let s = SemanticState::Real(crate::test_util::seeded_uniform(13, d));
        let err = check_cell_state_grad(&cell, &s, ActionId(1));
        assert!(err < 1e-4, "learned gain: worst error {}", err);
    }

    #[test]
    fn gru_grad_matches_tape() {
        let d = 4;
        let cell = Gru {
            d,
            n_actions: 3,
            w_z: crate::test_util::seeded_uniform(14, 3 * d * d),
            w_r: crate::test_util::seeded_uniform(15, 3 * d * d),
            w_h: crate::test_util::seeded_uniform(16, 3 * d * d),
        };
        let s = SemanticState::Real(crate::test_util::seeded_uniform(17, d));
        let err = check_cell_state_grad(&cell, &s, ActionId(0));
        assert!(err < 1e-3, "gru: worst error {}", err);
    }

    #[test]
    fn rollout_shape_ok() {
        let d = 4;
        let cell = PlainTanh {
            d,
            n_actions: 2,
            w: crate::test_util::seeded_uniform(20, 2 * d * d),
        };
        let init = SemanticState::real_zeros(d);
        let actions = vec![ActionId(0), ActionId(1), ActionId(0)];
        let states = rollout(&cell, &init, &actions);
        assert_eq!(states.len(), 4);
        assert_eq!(states[0].scalar_len(), d);
    }
}
