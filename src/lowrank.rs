//! Low-rank factor  U Vᵀ  (dense, rank r) — the "escape manifold" backbone that gives
//! every input→output path signal from step 1, so contribution-guided sparse growth has
//! something to steer on. Combined additively with a SparseMat: W = U Vᵀ + S.
//!
//! This is the CSR-of-low-rank REPLACEMENT the lab ledger wanted (not adapters on a dense
//! fallback): the operator is only ever (U,V) + sparse, the ambient m×n is never formed.
//! Params: r·(rows+cols)  ≪  rows·cols.  Hand-rolled adjoints, no autodiff tape.

use crate::ckpt::{rf32, wf32};
use crate::rng::Rng;
use std::io::{Read, Write};

pub struct LowRank {
    pub rows: usize,
    pub cols: usize,
    pub r: usize,
    u: Vec<f32>, // rows×r, row-major
    v: Vec<f32>, // cols×r, row-major
    um: Vec<f32>, uv: Vec<f32>,
    vm: Vec<f32>, vv: Vec<f32>,
    gu: Vec<f32>, gv: Vec<f32>,
}

impl LowRank {
    pub fn new(rows: usize, cols: usize, r: usize, rng: &mut Rng) -> Self {
        // U small, V ~ 1/sqrt(cols): keeps initial y variance modest but nonzero.
        let su = 0.02;
        let sv = 1.0 / (cols as f32).sqrt();
        let u: Vec<f32> = (0..rows * r).map(|_| rng.next_normal() * su).collect();
        let v: Vec<f32> = (0..cols * r).map(|_| rng.next_normal() * sv).collect();
        LowRank {
            rows, cols, r,
            u, v,
            um: vec![0.0; rows * r], uv: vec![0.0; rows * r],
            vm: vec![0.0; cols * r], vv: vec![0.0; cols * r],
            gu: vec![0.0; rows * r], gv: vec![0.0; cols * r],
        }
    }

    pub fn params(&self) -> usize { self.u.len() + self.v.len() }
    pub fn u_ref(&self) -> &[f32] { &self.u }
    pub fn v_ref(&self) -> &[f32] { &self.v }
    pub fn gu_ref(&self) -> &[f32] { &self.gu }
    pub fn gv_ref(&self) -> &[f32] { &self.gv }

    pub fn save(&self, w: &mut impl Write) {
        wf32(w, &self.u); wf32(w, &self.v);
        wf32(w, &self.um); wf32(w, &self.uv);
        wf32(w, &self.vm); wf32(w, &self.vv);
    }
    pub fn load_into(&mut self, r: &mut impl Read) {
        self.u = rf32(r); self.v = rf32(r);
        self.um = rf32(r); self.uv = rf32(r);
        self.vm = rf32(r); self.vv = rf32(r);
    }

    pub fn zero_grad(&mut self) {
        for g in self.gu.iter_mut() { *g = 0.0; }
        for g in self.gv.iter_mut() { *g = 0.0; }
    }
    /// Scale accumulated grads (minibatch mean normalization).
    pub fn scale_grad(&mut self, f: f32) {
        for g in self.gu.iter_mut() { *g *= f; }
        for g in self.gv.iter_mut() { *g *= f; }
    }

    /// y += U (Vᵀ x).  Stateless (no cross-call cache) so it is safe to apply the same
    /// weight across T sequence positions.
    pub fn forward_add(&mut self, x: &[f32], y: &mut [f32]) {
        let r = self.r;
        if r == 0 { return; }
        let mut z = vec![0.0f32; r];
        for j in 0..self.cols {
            let xj = x[j];
            if xj == 0.0 { continue; }
            let base = j * r;
            for k in 0..r { z[k] += self.v[base + k] * xj; }
        }
        for i in 0..self.rows {
            let base = i * r;
            let mut acc = 0.0f32;
            for k in 0..r { acc += self.u[base + k] * z[k]; }
            y[i] += acc;
        }
    }

    /// Given dy (len rows), accumulate dx (len cols) and ACCUMULATE grads for U,V
    /// (sum over sequence positions). Recomputes z = Vᵀx from x (stateless).
    pub fn backward(&mut self, x: &[f32], dy: &[f32], dx: &mut [f32]) {
        let r = self.r;
        if r == 0 { return; }
        let mut z = vec![0.0f32; r];
        for j in 0..self.cols {
            let xj = x[j];
            if xj == 0.0 { continue; }
            let base = j * r;
            for k in 0..r { z[k] += self.v[base + k] * xj; }
        }
        let mut dz = vec![0.0f32; r];
        for i in 0..self.rows {
            let base = i * r;
            let d = dy[i];
            for k in 0..r {
                dz[k] += self.u[base + k] * d;
                self.gu[base + k] += d * z[k];       // accumulate
            }
        }
        for j in 0..self.cols {
            let base = j * r;
            let xj = x[j];
            let mut acc = 0.0f32;
            for k in 0..r {
                acc += self.v[base + k] * dz[k];
                self.gv[base + k] += xj * dz[k];      // accumulate
            }
            dx[j] += acc;
        }
    }

    pub fn adam_step(&mut self, lr: f32, b1: f32, b2: f32, eps: f32, t: i32) {
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        adam(&mut self.u, &self.gu, &mut self.um, &mut self.uv, lr, b1, b2, eps, bc1, bc2);
        adam(&mut self.v, &self.gv, &mut self.vm, &mut self.vv, lr, b1, b2, eps, bc1, bc2);
    }
}

fn adam(w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32],
        lr: f32, b1: f32, b2: f32, eps: f32, bc1: f32, bc2: f32) {
    for i in 0..w.len() {
        m[i] = b1 * m[i] + (1.0 - b1) * g[i];
        v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
        w[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
    }
}
