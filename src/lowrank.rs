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

    pub fn save<W: Write + ?Sized>(&self, w: &mut W) {
        wf32(w, &self.u); wf32(w, &self.v);
        wf32(w, &self.um); wf32(w, &self.uv);
        wf32(w, &self.vm); wf32(w, &self.vv);
    }
    pub fn load_into<R: Read + ?Sized>(&mut self, r: &mut R) {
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
    pub fn forward_add(&self, x: &[f32], y: &mut [f32]) {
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

    /// Apply `U V transpose` across a whole token panel without leaving the
    /// feature-major physical representation.
    pub fn forward_panel_add(
        &self,
        input: crate::dense_kernels::PanelRead<'_>,
        mut output: crate::dense_kernels::PanelSum<'_>,
    ) {
        assert_eq!(input.features(), self.cols);
        assert_eq!(output.features(), self.rows);
        assert_eq!(input.logical_tokens(), output.logical_tokens());
        if self.r == 0 { return; }
        let mut latent = crate::dense_kernels::FeaturePanel::zeros(
            self.r,
            input.logical_tokens(),
        );
        {
            let mut latent_sum = latent.sum();
            for column in 0..self.cols {
                let source = input.feature(column);
                let base = column * self.r;
                for rank in 0..self.r {
                    latent_sum.add_scaled(rank, self.v[base + rank], source);
                }
            }
        }
        let latent = latent.read();
        for row in 0..self.rows {
            let base = row * self.r;
            for rank in 0..self.r {
                output.add_scaled(
                    row,
                    self.u[base + rank],
                    latent.feature(rank),
                );
            }
        }
    }

    /// Given dy (len rows), accumulate dx (len cols) and ACCUMULATE grads for U,V
    /// (sum over sequence positions). Recomputes z = Vᵀx from x (stateless).
    pub fn backward_add(&mut self, x: &[f32], dy: &[f32], dx: &mut [f32]) {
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

    /// Panel adjoint for [`Self::forward_panel_add`]. The latent rank axis is
    /// itself represented as a feature panel, so both primal and adjoint stay
    /// in the same token-blocked address space.
    pub fn backward_panel_add(
        &mut self,
        input: crate::dense_kernels::PanelRead<'_>,
        output_adjoint: crate::dense_kernels::PanelRead<'_>,
        mut input_adjoint: crate::dense_kernels::PanelSum<'_>,
    ) {
        assert_eq!(input.features(), self.cols);
        assert_eq!(output_adjoint.features(), self.rows);
        assert_eq!(input_adjoint.features(), self.cols);
        assert_eq!(input.logical_tokens(), output_adjoint.logical_tokens());
        assert_eq!(input.logical_tokens(), input_adjoint.logical_tokens());
        if self.r == 0 { return; }

        let mut latent = crate::dense_kernels::FeaturePanel::zeros(
            self.r,
            input.logical_tokens(),
        );
        {
            let mut latent_sum = latent.sum();
            for column in 0..self.cols {
                let source = input.feature(column);
                let base = column * self.r;
                for rank in 0..self.r {
                    latent_sum.add_scaled(rank, self.v[base + rank], source);
                }
            }
        }

        let mut latent_adjoint = crate::dense_kernels::FeaturePanel::zeros(
            self.r,
            input.logical_tokens(),
        );
        {
            let latent = latent.read();
            let mut latent_adjoint_sum = latent_adjoint.sum();
            for row in 0..self.rows {
                let dy = output_adjoint.feature(row);
                let base = row * self.r;
                for rank in 0..self.r {
                    self.gu[base + rank] += crate::dense_kernels::panel_dot(
                        dy,
                        latent.feature(rank),
                    );
                    latent_adjoint_sum.add_scaled(rank, self.u[base + rank], dy);
                }
            }
        }
        let latent_adjoint = latent_adjoint.read();
        for column in 0..self.cols {
            let x = input.feature(column);
            let base = column * self.r;
            for rank in 0..self.r {
                self.gv[base + rank] += crate::dense_kernels::panel_dot(
                    x,
                    latent_adjoint.feature(rank),
                );
                input_adjoint.add_scaled(
                    column,
                    self.v[base + rank],
                    latent_adjoint.feature(rank),
                );
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_primal_and_adjoint_match_scalar_at_prime_token_count() {
        const TOKENS: usize = 17;
        const ROWS: usize = 7;
        const COLS: usize = 11;
        const RANK: usize = 3;
        let mut scalar = LowRank::new(ROWS, COLS, RANK, &mut Rng::new(0x10_aa_7a));
        let mut panel = LowRank::new(ROWS, COLS, RANK, &mut Rng::new(0x10_aa_7a));
        let input: Vec<Vec<f32>> = (0..TOKENS).map(|token| {
            (0..COLS).map(|column| {
                ((token * 19 + column * 23 + 1) as f32 * 0.031).sin()
            }).collect()
        }).collect();
        let output_adjoint: Vec<Vec<f32>> = (0..TOKENS).map(|token| {
            (0..ROWS).map(|row| {
                ((token * 29 + row * 17 + 5) as f32 * 0.027).cos()
            }).collect()
        }).collect();

        scalar.zero_grad();
        let mut scalar_output = vec![vec![0.0; ROWS]; TOKENS];
        let mut scalar_input_adjoint = vec![vec![0.0; COLS]; TOKENS];
        for token in 0..TOKENS {
            scalar.forward_add(&input[token], &mut scalar_output[token]);
            scalar.backward_add(
                &input[token],
                &output_adjoint[token],
                &mut scalar_input_adjoint[token],
            );
        }

        panel.zero_grad();
        let input_matrix = crate::dense_kernels::TokenMatrix::from_fn(
            TOKENS, COLS, |token, feature| input[token][feature]);
        let input_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(&input_matrix);
        let mut output_panel = crate::dense_kernels::FeaturePanel::zeros(ROWS, TOKENS);
        panel.forward_panel_add(input_panel.read(), output_panel.sum());
        let panel_output = output_panel.into_token_matrix();
        let output_adjoint_matrix = crate::dense_kernels::TokenMatrix::from_fn(
            TOKENS, ROWS, |token, feature| output_adjoint[token][feature]);
        let output_adjoint_panel =
            crate::dense_kernels::FeaturePanel::from_token_matrix(&output_adjoint_matrix);
        let mut input_adjoint_panel =
            crate::dense_kernels::FeaturePanel::zeros(COLS, TOKENS);
        panel.backward_panel_add(
            input_panel.read(),
            output_adjoint_panel.read(),
            input_adjoint_panel.sum(),
        );
        let panel_input_adjoint = input_adjoint_panel.into_token_matrix();

        let close = |left: f32, right: f32| {
            let scale = 1.0_f32.max(left.abs()).max(right.abs());
            (left - right).abs() <= 2.0e-5 * scale
        };
        for token in 0..TOKENS {
            for row in 0..ROWS {
                assert!(close(scalar_output[token][row], panel_output[token][row]));
            }
            for column in 0..COLS {
                assert!(close(
                    scalar_input_adjoint[token][column],
                    panel_input_adjoint[token][column],
                ));
            }
        }
        for (&left, &right) in scalar.gu.iter().zip(&panel.gu) {
            assert!(close(left, right), "U adjoint: {left} vs {right}");
        }
        for (&left, &right) in scalar.gv.iter().zip(&panel.gv) {
            assert!(close(left, right), "V adjoint: {left} vs {right}");
        }
    }
}

// -----------------------------------------------------------------------------
// LinearBranch / TrainableBranch impls: LowRank as the `U Vᵀ` branch of the
// Layer algebra. The bodies are one-line delegations to the inherent methods
// above, which keeps the type's own vocabulary intact while letting the branch
// participate in generic fanout and Layer composition.
// -----------------------------------------------------------------------------

impl crate::layer::LinearBranch for LowRank {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    fn forward_add(&self, x: &[f32], y_acc: &mut [f32]) {
        LowRank::forward_add(self, x, y_acc);
    }

    fn forward_panel_add(
        &self,
        x: crate::dense_kernels::PanelRead<'_>,
        y_acc: crate::dense_kernels::PanelSum<'_>,
    ) {
        LowRank::forward_panel_add(self, x, y_acc);
    }
}

impl crate::layer::TrainableBranch for LowRank {
    fn backward_add(&mut self, x: &[f32], dy: &[f32], dx_acc: &mut [f32]) {
        LowRank::backward_add(self, x, dy, dx_acc);
    }

    fn backward_panel_add(
        &mut self,
        x: crate::dense_kernels::PanelRead<'_>,
        dy: crate::dense_kernels::PanelRead<'_>,
        dx_acc: crate::dense_kernels::PanelSum<'_>,
    ) {
        LowRank::backward_panel_add(self, x, dy, dx_acc);
    }

    fn zero_grad(&mut self) {
        LowRank::zero_grad(self);
    }

    fn mb_snapshot(&mut self) {
        // No per-example state — LowRank accumulates directly into gu/gv.
    }

    fn mb_accum(&mut self) {
        // No per-example squared-gradient ring for the low-rank branch.
    }

    fn mb_finalize(&mut self, b: f32) {
        // Historical convention: scale accumulated grad by 1/B at batch end.
        self.scale_grad(1.0 / b);
    }

    fn adam(&mut self, lr: f32, b1: f32, b2: f32, eps: f32, t: i32) {
        LowRank::adam_step(self, lr, b1, b2, eps, t);
    }

    fn save(&self, w: &mut dyn std::io::Write) {
        LowRank::save(self, w);
    }

    fn load_into(&mut self, r: &mut dyn std::io::Read) {
        LowRank::load_into(self, r);
    }
}
