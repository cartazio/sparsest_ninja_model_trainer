// spmv via major-axis projection vs the trainer's hand-rolled loop.
use numerical_layout::sparse1d::MajorAxisProject;
use numerical_layout::{Csr, Layout};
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

/// A: the trainer's kernel, verbatim.
#[inline(never)]
fn hand_rolled(csr: &Csr, val: &[f32], x: &[f32], y: &mut [f32]) {
    for r in 0..csr.rows as usize {
        let (lo, hi) = (csr.row_ptr[r] as usize, csr.row_ptr[r + 1] as usize);
        let mut acc = 0.0f32;
        for off in lo..hi {
            acc += val[off] * x[csr.col_idx[off] as usize];
        }
        y[r] += acc;
    }
}

/// F: project each row, traverse the projection's entries.
#[inline(never)]
fn projected(csr: &Csr, val: &[f32], x: &[f32], y: &mut [f32]) {
    for r in 0..csr.rows as usize {
        let Some(line) = csr.major_axis_project(r) else { continue };
        let mut acc = 0.0f32;
        for (addr, col) in line.entries() {
            acc += val[line.buffer_position(&addr)] * x[col as usize];
        }
        y[r] += acc;
    }
}

/// G: project, then use the projection's coords slice directly — the
/// projection hands you a contiguous run, so the inner loop is dense.
#[inline(never)]
fn projected_run(csr: &Csr, val: &[f32], x: &[f32], y: &mut [f32]) {
    for r in 0..csr.rows as usize {
        let Some(line) = csr.major_axis_project(r) else { continue };
        let base = line.base() as usize;
        let coords = line.coords();
        let vals = &val[base..base + coords.len()];
        let mut acc = 0.0f32;
        for (v, &c) in vals.iter().zip(coords) {
            acc += v * x[c as usize];
        }
        y[r] += acc;
    }
}

fn run_at(density: f64, label: &str) {
    let rows = 5376usize;
    let cols = 21504usize;
    let nnz = ((rows * cols) as f64 * density).round() as usize;
    println!("\n### {} (density {:.3e}, {:.2} bp)", label, density, density * 10_000.0);
    let csr = build(rows, cols, nnz, 0xC0FFEE);
    let real = csr.col_idx.len();

    let mut s = 7u64;
    let val: Vec<f32> = (0..real).map(|_| ((splitmix(&mut s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5).collect();
    let x: Vec<f32> = (0..cols).map(|_| ((splitmix(&mut s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5).collect();

    let mut ya = vec![0f32; rows];
    let mut yf = vec![0f32; rows];
    let mut yg = vec![0f32; rows];
    hand_rolled(&csr, &val, &x, &mut ya);
    projected(&csr, &val, &x, &mut yf);
    projected_run(&csr, &val, &x, &mut yg);
    let ef = ya.iter().zip(&yf).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    let eg = ya.iter().zip(&yg).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    println!("# {}x{}, {} nnz, {:.2} nnz/row", rows, cols, real, real as f64 / rows as f64);
    println!("# agreement: F {:.1e}  G {:.1e}", ef, eg);
    assert!(ef == 0.0 && eg == 0.0, "must be bitwise identical");

    let reps = 500usize;
    macro_rules! bench {
        ($name:expr, $f:expr) => {{
            for _ in 0..20 { $f; }
            let c0 = unsafe { _rdtsc() };
            for _ in 0..reps { $f; }
            let c = (unsafe { _rdtsc() } - c0) as f64 / reps as f64;
            println!("  {:<28} {:9.0} refcyc  {:5.2} /nnz", $name, c, c / real as f64);
            c
        }};
    }
    let a = bench!("A hand-rolled (trainer)", hand_rolled(&csr, &val, &x, &mut ya));
    let f = bench!("F projected entries()", projected(&csr, &val, &x, &mut yf));
    let g = bench!("G projected run", projected_run(&csr, &val, &x, &mut yg));
    println!("  ---");
    println!("  F vs A: {:+.1}%   G vs A: {:+.1}%", (f/a-1.0)*100.0, (g/a-1.0)*100.0);
}

fn main() {
    let budget_density = 10_000_000.0 / 29_286_727_680.0;
    run_at(budget_density, "trainer budget 10M");
    run_at(budget_density * 2.0, "trainer budget 20M");
    run_at(1e-3, "10 bp");
    run_at(1e-2, "100 bp (1%)");
    run_at(5e-2, "500 bp (5%)");
}
