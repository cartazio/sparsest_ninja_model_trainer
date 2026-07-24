// spmv written ONLY against LayoutArray/ProjectArray — no Csr, no Sparse1d,
// no row_ptr, no col_idx, no offsets. Then measured against the trainer's loop.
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

/// A: the trainer's kernel.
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

/// H: address walk — step next_addr per element, resolve the coordinate
/// through the layout each time. This is the shape the tagged union
/// replaces; kept to measure what it costs.
#[inline(never)]
fn trait_walk(w: &Array<Csr, f32, 2>, x: &[f32], y: &mut [f32]) {
    let rows = LayoutArray::layout(w).logical_shape()[1];
    for r in 0..rows {
        let Some(line) = w.project(r) else { continue };
        let layout = *LayoutArray::layout(&line);
        let Access::Contiguous { vals, .. } = line.access() else { continue };
        let Some(range) = layout.address_range() else { continue };
        let mut addr = range.least;
        let mut acc = 0.0f32;
        loop {
            // per element: resolve rank, then coordinate, through the layout
            let rank = layout.address_rank(&addr).unwrap();
            let [col] = layout.to_index(&addr);
            acc += vals[rank] * x[col];
            if addr == range.greatest { break }
            match layout.next_addr(&addr) { Some(n) => addr = n, None => break }
        }
        y[r] += acc;
    }
}

/// I: tagged union — one match per row, straight-line arm.
#[inline(never)]
fn trait_tagged(w: &Array<Csr, f32, 2>, x: &[f32], y: &mut [f32]) {
    let rows = LayoutArray::layout(w).logical_shape()[1];
    for r in 0..rows {
        let Some(line) = w.project(r) else { continue };
        match line.access() {
            Access::Empty => {}
            Access::Contiguous { vals, coords } => {
                let mut acc = 0.0f32;
                for (v, &c) in vals.iter().zip(coords) {
                    acc += v * x[c as usize];
                }
                y[r] += acc;
            }
            Access::Dense { vals } => {
                let mut acc = 0.0f32;
                for (i, v) in vals.iter().enumerate() {
                    acc += v * x[i];
                }
                y[r] += acc;
            }
            Access::Strided { vals, base, stride, count } => {
                let mut acc = 0.0f32;
                for k in 0..count {
                    acc += vals[base + k * stride] * x[k];
                }
                y[r] += acc;
            }
        }
    }
}

fn main() {
    let rows = 5376usize;
    let cols = 21504usize;
    let density = 10_000_000.0 / 29_286_727_680.0;
    let nnz = ((rows * cols) as f64 * density).round() as usize;
    let csr = build(rows, cols, nnz, 0xC0FFEE);
    let real = csr.col_idx.len();

    let mut s = 7u64;
    let val: Vec<f32> = (0..real).map(|_| ((splitmix(&mut s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5).collect();
    let x: Vec<f32> = (0..cols).map(|_| ((splitmix(&mut s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5).collect();
    let w = Array::<Csr, f32, 2>::from_vec(csr.clone(), val.clone()).unwrap();

    let mut ya = vec![0f32; rows];
    let mut yh = vec![0f32; rows];
    let mut yi = vec![0f32; rows];
    hand_rolled(&csr, &val, &x, &mut ya);
    trait_walk(&w, &x, &mut yh);
    trait_tagged(&w, &x, &mut yi);
    let eh = ya.iter().zip(&yh).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    let ei = ya.iter().zip(&yi).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    println!("# {}x{}, {} nnz, {:.2} nnz/row", rows, cols, real, real as f64 / rows as f64);
    println!("# agreement: H {:.1e}  I {:.1e}", eh, ei);
    assert!(eh == 0.0 && ei == 0.0);

    let reps = 500usize;
    macro_rules! bench {
        ($name:expr, $f:expr) => {{
            for _ in 0..20 { $f; }
            let c0 = unsafe { _rdtsc() };
            for _ in 0..reps { $f; }
            let c = (unsafe { _rdtsc() } - c0) as f64 / reps as f64;
            println!("  {:<30} {:9.0} refcyc  {:5.2} /nnz", $name, c, c / real as f64);
            c
        }};
    }
    let a = bench!("A hand-rolled (trainer)", hand_rolled(&csr, &val, &x, &mut ya));
    let h = bench!("H address walk (per-element)", trait_walk(&w, &x, &mut yh));
    let i = bench!("I trait, tagged union", trait_tagged(&w, &x, &mut yi));
    println!("  ---");
    println!("  H vs A: {:+.1}%   I vs A: {:+.1}%", (h/a-1.0)*100.0, (i/a-1.0)*100.0);
}
