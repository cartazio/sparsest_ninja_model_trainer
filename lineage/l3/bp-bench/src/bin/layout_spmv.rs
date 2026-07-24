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

#[inline(never)]
fn layout_per_row(csr: &Csr, val: &[f32], x: &[f32], y: &mut [f32]) {
    for r in 0..csr.rows as usize {
        let mut cursor = csr.seek_ge_from([0, r], None).map(|(_, a)| a);
        let mut acc = 0.0f32;
        while let Some(ref addr) = cursor {
            let [col, row] = csr.to_index(addr);
            if row != r { break; }
            acc += val[addr.off as usize] * x[col];
            cursor = csr.next_addr(addr);
        }
        y[r] += acc;
    }
}

#[inline(never)]
fn layout_whole(csr: &Csr, val: &[f32], x: &[f32], y: &mut [f32]) {
    let Some(range) = csr.address_range() else { return };
    let mut cursor = range.least;
    loop {
        let [col, row] = csr.to_index(&cursor);
        y[row] += val[cursor.off as usize] * x[col];
        if cursor == range.greatest { break; }
        match csr.next_addr(&cursor) { Some(n) => cursor = n, None => break }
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

    let mut ya = vec![0f32; rows];
    let mut yb = vec![0f32; rows];
    let mut yc = vec![0f32; rows];
    hand_rolled(&csr, &val, &x, &mut ya);
    layout_per_row(&csr, &val, &x, &mut yb);
    layout_whole(&csr, &val, &x, &mut yc);
    let eab = ya.iter().zip(&yb).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    let eac = ya.iter().zip(&yc).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
    println!("# {}x{}, {} nnz, {:.2} nnz/row", rows, cols, real, real as f64 / rows as f64);
    println!("# agreement: B vs A {:.1e}, C vs A {:.1e}", eab, eac);
    assert!(eab < 1e-3 && eac < 1e-3, "traversals disagree");

    let reps = 500usize;
    macro_rules! bench {
        ($name:expr, $f:expr) => {{
            for _ in 0..20 { $f; }
            let c0 = unsafe { _rdtsc() };
            for _ in 0..reps { $f; }
            let c = (unsafe { _rdtsc() } - c0) as f64 / reps as f64;
            println!("  {:<24} {:9.0} refcyc  {:5.2} /nnz", $name, c, c / real as f64);
            c
        }};
    }
    let a = bench!("A hand-rolled", hand_rolled(&csr, &val, &x, &mut ya));
    let b = bench!("B layout per-row", layout_per_row(&csr, &val, &x, &mut yb));
    let c = bench!("C layout whole-matrix", layout_whole(&csr, &val, &x, &mut yc));
    println!("  ---");
    println!("  B vs A: {:+.1}%   C vs A: {:+.1}%", (b/a - 1.0)*100.0, (c/a - 1.0)*100.0);
}
