//! Extra ops layered on top of the kit's Wengert-list tape.
//!
//! The kit's `crate::autodiff::Tape` provides add/sub/mul/muls/exp/ln/sqrt/recip/relu/silu.
//! Semantic cells additionally need tanh, sin, cos, div, neg, and a couple of composed
//! helpers (rotation, complex multiply). These are additive on the same tape data structure
//! so gradients compose identically. This module intentionally duplicates the tape struct
//! locally rather than modifying the kit's autodiff module — it is meant to be lifted upstream
//! into src/autodiff.rs once the abstractions settle.

pub const NONE: usize = usize::MAX;

/// Local mirror of the kit's Wengert-list reverse-mode tape, augmented with the ops
/// semantic cells need. Once this proves out, move these ops into src/autodiff.rs
/// and delete this file. Kept internal to the crate for now.
pub struct Tape {
    pub val: Vec<f32>,
    par: Vec<[(usize, f32); 2]>,
}

impl Default for Tape {
    fn default() -> Self {
        Self::new()
    }
}

impl Tape {
    pub fn new() -> Self {
        Tape {
            val: Vec::new(),
            par: Vec::new(),
        }
    }

    pub fn with_capacity(n: usize) -> Self {
        Tape {
            val: Vec::with_capacity(n),
            par: Vec::with_capacity(n),
        }
    }

    pub fn leaf(&mut self, v: f32) -> usize {
        self.val.push(v);
        self.par.push([(NONE, 0.0), (NONE, 0.0)]);
        self.val.len() - 1
    }

    fn push(&mut self, v: f32, e0: (usize, f32), e1: (usize, f32)) -> usize {
        self.val.push(v);
        self.par.push([e0, e1]);
        self.val.len() - 1
    }

    // --- ops matching kit's src/autodiff.rs ---

    pub fn add(&mut self, a: usize, b: usize) -> usize {
        let v = self.val[a] + self.val[b];
        self.push(v, (a, 1.0), (b, 1.0))
    }

    pub fn sub(&mut self, a: usize, b: usize) -> usize {
        let v = self.val[a] - self.val[b];
        self.push(v, (a, 1.0), (b, -1.0))
    }

    pub fn mul(&mut self, a: usize, b: usize) -> usize {
        let v = self.val[a] * self.val[b];
        self.push(v, (a, self.val[b]), (b, self.val[a]))
    }

    pub fn muls(&mut self, a: usize, s: f32) -> usize {
        let v = self.val[a] * s;
        self.push(v, (a, s), (NONE, 0.0))
    }

    pub fn exp(&mut self, a: usize) -> usize {
        let v = self.val[a].exp();
        self.push(v, (a, v), (NONE, 0.0))
    }

    /// Natural log; derivative 1/x.
    pub fn ln(&mut self, a: usize) -> usize {
        let x = self.val[a];
        let v = x.ln();
        self.push(v, (a, 1.0 / x), (NONE, 0.0))
    }

    pub fn sqrt(&mut self, a: usize) -> usize {
        let v = self.val[a].sqrt();
        self.push(v, (a, 0.5 / v), (NONE, 0.0))
    }

    pub fn recip(&mut self, a: usize) -> usize {
        let v = 1.0 / self.val[a];
        self.push(v, (a, -v * v), (NONE, 0.0))
    }

    // --- additions for cells ---

    pub fn neg(&mut self, a: usize) -> usize {
        let v = -self.val[a];
        self.push(v, (a, -1.0), (NONE, 0.0))
    }

    pub fn tanh(&mut self, a: usize) -> usize {
        let x = self.val[a];
        let v = x.tanh();
        // d/dx tanh(x) = 1 - tanh^2(x)
        self.push(v, (a, 1.0 - v * v), (NONE, 0.0))
    }

    pub fn sin(&mut self, a: usize) -> usize {
        let x = self.val[a];
        let v = x.sin();
        let c = x.cos();
        self.push(v, (a, c), (NONE, 0.0))
    }

    pub fn cos(&mut self, a: usize) -> usize {
        let x = self.val[a];
        let v = x.cos();
        let s = x.sin();
        self.push(v, (a, -s), (NONE, 0.0))
    }

    /// Sigmoid σ(x) = 1/(1+exp(-x))
    pub fn sigmoid(&mut self, a: usize) -> usize {
        let x = self.val[a];
        let v = 1.0 / (1.0 + (-x).exp());
        // dσ/dx = σ(1-σ)
        self.push(v, (a, v * (1.0 - v)), (NONE, 0.0))
    }

    /// Reverse sweep from `root`; returns grad w.r.t. every node.
    pub fn backward(&self, root: usize) -> Vec<f32> {
        let mut g = vec![0.0f32; self.val.len()];
        g[root] = 1.0;
        for i in (0..self.val.len()).rev() {
            let gi = g[i];
            if gi == 0.0 {
                continue;
            }
            for &(p, d) in &self.par[i] {
                if p != NONE {
                    g[p] += gi * d;
                }
            }
        }
        g
    }

    /// Reverse sweep with an arbitrary seed adjoint on the root.
    pub fn backward_with_seed(&self, root: usize, seed: f32) -> Vec<f32> {
        let mut g = vec![0.0f32; self.val.len()];
        g[root] = seed;
        for i in (0..self.val.len()).rev() {
            let gi = g[i];
            if gi == 0.0 {
                continue;
            }
            for &(p, d) in &self.par[i] {
                if p != NONE {
                    g[p] += gi * d;
                }
            }
        }
        g
    }
}

// --- composed helpers for complex arithmetic ---

/// Multiply two complex numbers on the tape: (a_re + i a_im) * (b_re + i b_im).
/// Returns (out_re, out_im).
pub fn complex_mul(
    t: &mut Tape,
    a_re: usize, a_im: usize,
    b_re: usize, b_im: usize,
) -> (usize, usize) {
    // (a_re b_re - a_im b_im) + i (a_re b_im + a_im b_re)
    let re_pp = t.mul(a_re, b_re);
    let re_mm = t.mul(a_im, b_im);
    let re = t.sub(re_pp, re_mm);
    let im_pp = t.mul(a_re, b_im);
    let im_mm = t.mul(a_im, b_re);
    let im = t.add(im_pp, im_mm);
    (re, im)
}

/// Rotate a complex number by fixed angle θ (θ is a runtime float, not a tape node).
/// (a_re + i a_im) * (cos θ + i sin θ).
pub fn rotate_by_angle(
    t: &mut Tape,
    a_re: usize, a_im: usize,
    theta: f32,
) -> (usize, usize) {
    let c = theta.cos();
    let s = theta.sin();
    // out_re = c * a_re - s * a_im
    let cr = t.muls(a_re, c);
    let si = t.muls(a_im, s);
    let out_re = t.sub(cr, si);
    // out_im = s * a_re + c * a_im
    let sr = t.muls(a_re, s);
    let ci = t.muls(a_im, c);
    let out_im = t.add(sr, ci);
    (out_re, out_im)
}

/// Rotate a complex number by a learned angle held on the tape.
/// out = a * exp(i θ) where θ is a tape node (so its gradient is available).
pub fn rotate_by_theta(
    t: &mut Tape,
    a_re: usize, a_im: usize,
    theta: usize,
) -> (usize, usize) {
    let c = t.cos(theta);
    let s = t.sin(theta);
    // out_re = c * a_re - s * a_im
    let cr = t.mul(a_re, c);
    let si = t.mul(a_im, s);
    let out_re = t.sub(cr, si);
    // out_im = s * a_re + c * a_im
    let sr = t.mul(a_re, s);
    let ci = t.mul(a_im, c);
    let out_im = t.add(sr, ci);
    (out_re, out_im)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_gradient_matches_analytical() {
        let mut t = Tape::new();
        let x = t.leaf(0.5);
        let y = t.tanh(x);
        let g = t.backward(y);
        let expected = 1.0 - (0.5f32.tanh()).powi(2);
        assert!((g[x] - expected).abs() < 1e-6);
    }

    #[test]
    fn rotation_by_pi_over_2_is_i_times() {
        // (1 + 0i) * e^{i π/2} = i = (0 + 1i)
        let mut t = Tape::new();
        let re = t.leaf(1.0);
        let im = t.leaf(0.0);
        let (out_re, out_im) = rotate_by_angle(&mut t, re, im, std::f32::consts::FRAC_PI_2);
        assert!(t.val[out_re].abs() < 1e-6);
        assert!((t.val[out_im] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rotation_preserves_magnitude() {
        let mut t = Tape::new();
        let re = t.leaf(0.6);
        let im = t.leaf(0.8);
        let (out_re, out_im) = rotate_by_angle(&mut t, re, im, 1.234);
        let mag_in = (0.6f32 * 0.6 + 0.8 * 0.8).sqrt();
        let mag_out = (t.val[out_re].powi(2) + t.val[out_im].powi(2)).sqrt();
        assert!((mag_in - mag_out).abs() < 1e-6);
    }

    #[test]
    fn complex_mul_reduces_to_real_mul_on_real_axis() {
        let mut t = Tape::new();
        let a_re = t.leaf(3.0);
        let a_im = t.leaf(0.0);
        let b_re = t.leaf(2.0);
        let b_im = t.leaf(0.0);
        let (out_re, out_im) = complex_mul(&mut t, a_re, a_im, b_re, b_im);
        assert!((t.val[out_re] - 6.0).abs() < 1e-6);
        assert!(t.val[out_im].abs() < 1e-6);
    }
}
