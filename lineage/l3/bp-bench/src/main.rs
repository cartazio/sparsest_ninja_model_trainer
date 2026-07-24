// Basis-point-density spmv: measure what the real kernel is bound by.
// Shape from the Gemma-4-31B ledger in the trainer README.
// Baseline is the trainer's own SparseMatrix::forward_add, transcribed verbatim.

use std::arch::x86_64::_rdtsc;
use std::time::Instant;

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Build a CSR support with `nnz` coordinates uniformly scattered over
/// rows x cols. Columns sorted within each row (CSR invariant).
fn build_support(rows: usize, cols: usize, nnz: usize, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let mut s = seed;
    // assign each nnz to a random row, then random col; sort per row
    let mut per_row: Vec<Vec<u32>> = vec![Vec::new(); rows];
    for _ in 0..nnz {
        let r = (splitmix(&mut s) as usize) % rows;
        let c = (splitmix(&mut s) as usize) % cols;
        per_row[r].push(c as u32);
    }
    let mut row_ptr = Vec::with_capacity(rows + 1);
    let mut col_idx = Vec::with_capacity(nnz);
    row_ptr.push(0u32);
    for r in 0..rows {
        per_row[r].sort_unstable();
        per_row[r].dedup();
        col_idx.extend_from_slice(&per_row[r]);
        row_ptr.push(col_idx.len() as u32);
    }
    (row_ptr, col_idx)
}

/// The trainer's kernel, verbatim from src/sparse.rs:1736.
#[inline(never)]
fn forward_add(
    rows: usize,
    row_ptr: &[u32],
    col_idx: &[u32],
    val: &[f32],
    x: &[f32],
    y: &mut [f32],
) {
    for r in 0..rows {
        let (lo, hi) = (row_ptr[r] as usize, row_ptr[r + 1] as usize);
        let mut acc = 0.0f32;
        for off in lo..hi {
            acc += val[off] * x[col_idx[off] as usize];
        }
        y[r] += acc;
    }
}

fn main() {
    // Gemma-4-31B text body, from the trainer README:
    //   hidden 5376, ffw 21504, 410 matrices, 29,286,727,680 ambient coords,
    //   budget 10,000,000 live.
    let ambient_total: f64 = 29_286_727_680.0;
    let budget: f64 = 10_000_000.0;
    let global_density = budget / ambient_total;

    println!("# global: {:.0} ambient coords, {:.0} live, density {:.3e} ({:.2} bp)",
             ambient_total, budget, global_density, global_density * 10_000.0);

    // One projection at the FFW shape.
    let rows = 5376usize;   // hidden
    let cols = 21504usize;  // ffw
    let ambient = rows * cols;
    let nnz = (ambient as f64 * global_density).round() as usize;
    println!("# one projection {}x{} = {} ambient, {} live, {:.2} nnz/row",
             rows, cols, ambient, nnz, nnz as f64 / rows as f64);

    let (row_ptr, col_idx) = build_support(rows, cols, nnz, 0xC0FFEE);
    let real_nnz = col_idx.len();
    println!("# after dedup: {} live, {:.2} nnz/row", real_nnz, real_nnz as f64 / rows as f64);

    let mut s = 7u64;
    let val: Vec<f32> = (0..real_nnz)
        .map(|_| ((splitmix(&mut s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|_| ((splitmix(&mut s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
        .collect();
    let mut y = vec![0f32; rows];

    // warm
    for _ in 0..10 {
        forward_add(rows, &row_ptr, &col_idx, &val, &x, &mut y);
    }
    y.iter_mut().for_each(|v| *v = 0.0);

    let reps = 2000;
    let t0 = Instant::now();
    let c0 = unsafe { _rdtsc() };
    for _ in 0..reps {
        forward_add(rows, &row_ptr, &col_idx, &val, &x, &mut y);
    }
    let cyc = unsafe { _rdtsc() } - c0;
    let dt = t0.elapsed().as_secs_f64() / reps as f64;
    std::hint::black_box(&y);

    let cyc_per_pass = cyc as f64 / reps as f64;
    let cyc_per_nnz = cyc_per_pass / real_nnz as f64;
    let flops = 2.0 * real_nnz as f64;

    println!("# {:.1} us/pass | {:.0} refcyc/pass | {:.2} refcyc/nnz | {:.2} GF/s",
             dt * 1e6, cyc_per_pass, cyc_per_nnz, flops / dt / 1e9);

    // Working set: x is cols*4 bytes, val+col_idx are nnz*8, y is rows*4
    let x_kb = cols * 4 / 1024;
    let support_kb = real_nnz * 8 / 1024;
    println!("# working set: x {} KB, support {} KB, y {} KB (L1d 48KB, L2 2MB)",
             x_kb, support_kb, rows * 4 / 1024);

    // Full model: 410 matrices at this density
    let per_pass_us = dt * 1e6;
    println!("# extrapolated: 410 matrices x {:.1} us = {:.1} ms per token-panel pass",
             per_pass_us, 410.0 * per_pass_us / 1000.0);
    println!();
    diagnostics(rows, &row_ptr, &col_idx, &val, &x, &mut y, real_nnz);
}

// ---- diagnostics: isolate what the 6.55 cyc/nnz is made of ----

#[inline(never)]
fn probe_gather_only(col_idx: &[u32], x: &[f32]) -> f32 {
    // same gather stream, no multiply, no row structure
    let mut acc = 0.0f32;
    for &c in col_idx {
        acc += x[c as usize];
    }
    acc
}

#[inline(never)]
fn probe_sequential(val: &[f32], x: &[f32]) -> f32 {
    // same op count, sequential access instead of gather
    let mut acc = 0.0f32;
    let n = val.len();
    for i in 0..n {
        acc += val[i] * x[i % x.len()];
    }
    acc
}

#[inline(never)]
fn probe_rowloop_only(rows: usize, row_ptr: &[u32], y: &mut [f32]) {
    // row structure with no inner work
    for r in 0..rows {
        let (lo, hi) = (row_ptr[r] as usize, row_ptr[r + 1] as usize);
        y[r] += (hi - lo) as f32;
    }
}

#[inline(never)]
fn forward_add_hot_x(
    rows: usize, row_ptr: &[u32], col_idx: &[u32], val: &[f32],
    x: &[f32], y: &mut [f32], mask: usize,
) {
    // identical kernel but columns folded into a small L1-resident window
    for r in 0..rows {
        let (lo, hi) = (row_ptr[r] as usize, row_ptr[r + 1] as usize);
        let mut acc = 0.0f32;
        for off in lo..hi {
            acc += val[off] * x[(col_idx[off] as usize) & mask];
        }
        y[r] += acc;
    }
}

pub fn diagnostics(
    rows: usize, row_ptr: &[u32], col_idx: &[u32], val: &[f32],
    x: &[f32], y: &mut [f32], nnz: usize,
) {
    let reps = 2000usize;
    macro_rules! timed {
        ($label:expr, $body:expr) => {{
            for _ in 0..20 { $body; }
            let c0 = unsafe { _rdtsc() };
            for _ in 0..reps { $body; }
            let c = (unsafe { _rdtsc() } - c0) as f64 / reps as f64;
            println!("  {:<28} {:8.0} refcyc/pass  {:5.2} /nnz", $label, c, c / nnz as f64);
            c
        }};
    }
    println!("# diagnostics ({} nnz, {} rows)", nnz, rows);
    let full = timed!("full forward_add", {
        forward_add(rows, row_ptr, col_idx, val, x, y)
    });
    let gather = timed!("gather only (no fma/rows)", {
        std::hint::black_box(probe_gather_only(col_idx, x))
    });
    let seq = timed!("sequential fma (no gather)", {
        std::hint::black_box(probe_sequential(val, x))
    });
    let rowloop = timed!("row loop only", {
        probe_rowloop_only(rows, row_ptr, y)
    });
    // x folded to 8K (32KB) => L1-resident
    let hot = timed!("full, x folded to L1", {
        forward_add_hot_x(rows, row_ptr, col_idx, val, x, y, 8191)
    });
    println!("  ---");
    println!("  gather share:      {:5.1}%", gather / full * 100.0);
    println!("  row-loop share:    {:5.1}%", rowloop / full * 100.0);
    println!("  L1-resident x:     {:5.2} /nnz  ({:.0}% of full)",
             hot / nnz as f64, hot / full * 100.0);
    println!("  => cache-miss cost: {:5.2} /nnz", (full - hot) / nnz as f64);
    let _ = seq;
}
