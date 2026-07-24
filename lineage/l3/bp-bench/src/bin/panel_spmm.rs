// The call training actually makes: sparse operator against a token panel.
//
// Baseline A is SparseMat::forward_panel_add, transcribed from
// src/sparse.rs:1752 — for each live coordinate, axpy the input feature
// vector into the output feature vector.
//
// Panels are feature-major (PaddedDense::row([tokens, features])), so
// feature(j) is a contiguous run of n_tokens floats. Arithmetic intensity is
// n_tokens per nonzero, not 1: this is spmm, and unlike spmv there is a right
// operand to block.
use numerical_layout::{Access, Array, Csr, Layout, LayoutArray, ProjectArray, TaggedAccess};
use std::arch::x86_64::_rdtsc;

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn build(rows: usize, cols: usize, nnz: usize, seed: u64) -> Csr {
    let mut s = seed;
    let mut per_row: Vec<Vec<u32>> = vec![Vec::new(); rows];
    for _ in 0..nnz {
        let r = (splitmix(&mut s) as usize) % rows;
        let c = (splitmix(&mut s) as usize) % cols;
        per_row[r].push(c as u32);
    }
    let mut row_ptr = vec![0u32];
    let mut col_idx = Vec::new();
    for r in 0..rows {
        per_row[r].sort_unstable();
        per_row[r].dedup();
        col_idx.extend_from_slice(&per_row[r]);
        row_ptr.push(col_idx.len() as u32);
    }
    Csr::new(rows as u32, cols as u32, row_ptr, col_idx).unwrap()
}

/// Feature-major panel: feature(j) is tokens contiguous floats.
struct Panel {
    data: Vec<f32>,
    tokens: usize,
}
impl Panel {
    fn zeros(features: usize, tokens: usize) -> Self {
        Panel { data: vec![0.0; features * tokens], tokens }
    }
    fn random(features: usize, tokens: usize, s: &mut u64) -> Self {
        let data = (0..features * tokens)
            .map(|_| ((splitmix(s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
            .collect();
        Panel { data, tokens }
    }
    #[inline]
    fn feature(&self, j: usize) -> &[f32] {
        &self.data[j * self.tokens..(j + 1) * self.tokens]
    }
    #[inline]
    fn feature_mut(&mut self, j: usize) -> &mut [f32] {
        let t = self.tokens;
        &mut self.data[j * t..(j + 1) * t]
    }
    fn zero(&mut self) {
        self.data.iter_mut().for_each(|v| *v = 0.0);
    }
}

#[inline(always)]
fn axpy(scale: f32, input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), output.len());
    for (o, i) in output.iter_mut().zip(input) {
        *o += scale * i;
    }
}

/// A: the trainer's forward_panel_add, verbatim in structure.
#[inline(never)]
fn panel_hand(csr: &Csr, val: &[f32], x: &Panel, y: &mut Panel) {
    for row in 0..csr.rows as usize {
        let (lo, hi) = (csr.row_ptr[row] as usize, csr.row_ptr[row + 1] as usize);
        for off in lo..hi {
            let column = csr.col_idx[off] as usize;
            let scale = val[off];
            // borrow split: read x, write y
            let src = x.feature(column);
            let dst = y.feature_mut(row);
            axpy(scale, src, dst);
        }
    }
}

/// B: tagged projection — one match per row, then the row's run.
#[inline(never)]
fn panel_tagged(w: &Array<Csr, f32, 2>, x: &Panel, y: &mut Panel) {
    let rows = LayoutArray::layout(w).logical_shape()[1];
    for row in 0..rows {
        let Some(fiber) = w.project(row) else { continue };
        match fiber.access() {
            Access::Empty => {}
            Access::Contiguous { vals, coords } => {
                let dst = y.feature_mut(row);
                for (v, &c) in vals.iter().zip(coords) {
                    let src = x.feature(c as usize);
                    axpy(*v, src, dst);
                }
            }
            _ => unreachable!("csr rows project contiguous"),
        }
    }
}

/// C: accumulate the row in registers across its whole run before storing.
/// The row's output vector is touched once instead of nnz_row times — the
/// thing BLIS's C-in-registers streaming buys, available here because the
/// row has a single output feature.
#[inline(never)]
fn panel_accum(w: &Array<Csr, f32, 2>, x: &Panel, y: &mut Panel, scratch: &mut [f32]) {
    let rows = LayoutArray::layout(w).logical_shape()[1];
    for row in 0..rows {
        let Some(fiber) = w.project(row) else { continue };
        match fiber.access() {
            Access::Empty => {}
            Access::Contiguous { vals, coords } => {
                scratch.iter_mut().for_each(|v| *v = 0.0);
                for (v, &c) in vals.iter().zip(coords) {
                    axpy(*v, x.feature(c as usize), scratch);
                }
                let dst = y.feature_mut(row);
                for (d, s) in dst.iter_mut().zip(scratch.iter()) {
                    *d += s;
                }
            }
            _ => unreachable!(),
        }
    }
}

fn run(tokens: usize, rows: usize, cols: usize, density: f64) {
    let nnz = ((rows * cols) as f64 * density).round() as usize;
    let csr = build(rows, cols, nnz, 0xC0FFEE);
    let real = csr.col_idx.len();
    let mut s = 7u64;
    let val: Vec<f32> = (0..real)
        .map(|_| ((splitmix(&mut s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
        .collect();
    let x = Panel::random(cols, tokens, &mut s);
    let w = Array::<Csr, f32, 2>::from_vec(csr.clone(), val.clone()).unwrap();

    let mut ya = Panel::zeros(rows, tokens);
    let mut yb = Panel::zeros(rows, tokens);
    let mut yc = Panel::zeros(rows, tokens);
    let mut scratch = vec![0f32; tokens];

    panel_hand(&csr, &val, &x, &mut ya);
    panel_tagged(&w, &x, &mut yb);
    panel_accum(&w, &x, &mut yc, &mut scratch);
    let eb = ya.data.iter().zip(&yb.data).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let ec = ya.data.iter().zip(&yc.data).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(eb == 0.0, "tagged must be bitwise identical, got {eb:e}");
    assert!(ec < 1e-3, "accum reassociates, got {ec:e}");

    let flops = 2.0 * real as f64 * tokens as f64;
    let reps = if tokens >= 256 { 20 } else { 100 };
    macro_rules! bench {
        ($name:expr, $body:expr, $y:expr) => {{
            for _ in 0..5 { $y.zero(); $body; }
            $y.zero();
            let c0 = unsafe { _rdtsc() };
            for _ in 0..reps { $body; }
            let c = (unsafe { _rdtsc() } - c0) as f64 / reps as f64;
            println!("  {:<24} {:11.0} refcyc  {:6.2} /nnz  {:6.2} flop/cyc",
                     $name, c, c / real as f64, flops / c);
            c
        }};
    }
    println!("\n### tokens={tokens}  ({} nnz, {:.2} nnz/row, x panel {} KB)",
             real, real as f64 / rows as f64, cols * tokens * 4 / 1024);
    let a = bench!("A hand (trainer)", panel_hand(&csr, &val, &x, &mut ya), ya);
    let b = bench!("B tagged", panel_tagged(&w, &x, &mut yb), yb);
    let c = bench!("C tagged + accum", panel_accum(&w, &x, &mut yc, &mut scratch), yc);
    println!("  B vs A: {:+.1}%   C vs A: {:+.1}%", (b/a-1.0)*100.0, (c/a-1.0)*100.0);
}

fn main() {
    let rows = 5376usize;
    let cols = 21504usize;
    let density = 10_000_000.0 / 29_286_727_680.0;
    println!("# spmm: sparse operator x token panel, 3.41 bp, {}x{}", rows, cols);
    println!("# arithmetic intensity is n_tokens per nonzero (spmv is 1)");
    for &t in &[1usize, 16, 64, 256] {
        run(t, rows, cols, density);
    }
}
