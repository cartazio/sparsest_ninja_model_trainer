// Experiment zoo for basis-point sparse kernels.
//
// One harness, a product over axes, CSV to stdout. Arms are values, not
// separate binaries, so a new arm is a match case and a new axis is a loop.
//
//   support   uniform | clustered | banded | powerlaw
//   density   3.4bp .. 500bp
//   shape     (rows, cols)
//   tokens    1 (spmv) .. 256 (wide panel)
//   arm       hand | tagged | unrolled | accum
//
// Every arm is checked against `hand` before timing; divergence aborts.

use numerical_layout::{Access, Array, Csr, Layout, LayoutArray, ProjectArray, TaggedAccess};
use std::arch::x86_64::_rdtsc;

// ---- rng ----------------------------------------------------------------

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
fn unit(s: &mut u64) -> f64 {
    (splitmix(s) >> 11) as f64 / (1u64 << 53) as f64
}
fn rand_f32(s: &mut u64) -> f32 {
    ((splitmix(s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

// ---- support distributions ----------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Support {
    /// Columns uniform over [0, cols). The synthetic default, and the one
    /// least like a trained support.
    Uniform,
    /// Each row's columns drawn from a few contiguous clusters. Models a
    /// support that has concentrated onto correlated input features.
    Clustered { clusters: usize, width: usize },
    /// Columns within a band around the diagonal. Models locality between
    /// input and output feature index.
    Banded { half_width: usize },
    /// Column popularity follows a power law: a few columns are live in many
    /// rows. Models hub features surviving decimation.
    PowerLaw { exponent: f64 },
}

impl Support {
    fn label(&self) -> String {
        match self {
            Support::Uniform => "uniform".into(),
            Support::Clustered { clusters, width } => format!("clustered_{clusters}x{width}"),
            Support::Banded { half_width } => format!("banded_{half_width}"),
            Support::PowerLaw { exponent } => format!("powerlaw_{exponent:.1}"),
        }
    }
}

/// Build a CSR with `nnz` coordinates drawn per the distribution.
fn build_support(kind: Support, rows: usize, cols: usize, nnz: usize, seed: u64) -> Csr {
    let mut s = seed;
    let per_row_target = (nnz as f64 / rows as f64).max(1.0);
    let mut per_row: Vec<Vec<u32>> = vec![Vec::new(); rows];

    // Precompute a power-law column preference if needed.
    let popularity: Option<Vec<u32>> = match kind {
        Support::PowerLaw { exponent } => {
            // build a sampling table: column j gets weight (j+1)^-exponent
            let mut cdf = Vec::with_capacity(cols);
            let mut total = 0.0f64;
            for j in 0..cols {
                total += ((j + 1) as f64).powf(-exponent);
                cdf.push(total);
            }
            // invert by sampling once per draw below; store cdf as f32 ratios
            Some(
                cdf.iter()
                    .map(|c| ((c / total) * u32::MAX as f64) as u32)
                    .collect(),
            )
        }
        _ => None,
    };

    for r in 0..rows {
        // Poisson-ish count around the target so rows vary like a real support.
        let count = {
            let jitter = unit(&mut s);
            let base = per_row_target;
            ((base * (0.5 + jitter)).round() as usize).max(1)
        };
        for _ in 0..count {
            let c = match kind {
                Support::Uniform => (splitmix(&mut s) as usize) % cols,
                Support::Clustered { clusters, width } => {
                    // each row picks among `clusters` anchors derived from r
                    let anchor_id = (splitmix(&mut s) as usize) % clusters;
                    let anchor = {
                        let mut h = (r as u64)
                            .wrapping_mul(0x9E3779B97F4A7C15)
                            .wrapping_add(anchor_id as u64);
                        h = splitmix(&mut h);
                        (h as usize) % cols
                    };
                    (anchor + (splitmix(&mut s) as usize) % width.max(1)) % cols
                }
                Support::Banded { half_width } => {
                    let centre = r * cols / rows;
                    let span = (2 * half_width).max(1);
                    let off = (splitmix(&mut s) as usize) % span;
                    (centre + cols + off - half_width.min(centre + cols)) % cols
                }
                Support::PowerLaw { .. } => {
                    let table = popularity.as_ref().unwrap();
                    let target = splitmix(&mut s) as u32;
                    table.partition_point(|&c| c < target).min(cols - 1)
                }
            };
            per_row[r].push(c as u32);
        }
    }

    let mut row_ptr = vec![0u32];
    let mut col_idx = Vec::with_capacity(nnz);
    for r in 0..rows {
        per_row[r].sort_unstable();
        per_row[r].dedup();
        col_idx.extend_from_slice(&per_row[r]);
        row_ptr.push(col_idx.len() as u32);
    }
    Csr::new(rows as u32, cols as u32, row_ptr, col_idx).expect("valid CSR")
}

/// Mean distance between consecutive gathered columns within a row —
/// a one-number summary of how scattered the gather stream is.
fn gather_spread(csr: &Csr) -> f64 {
    let mut total = 0f64;
    let mut count = 0usize;
    for r in 0..csr.rows as usize {
        let lo = csr.row_ptr[r] as usize;
        let hi = csr.row_ptr[r + 1] as usize;
        for w in csr.col_idx[lo..hi].windows(2) {
            total += (w[1] - w[0]) as f64;
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { total / count as f64 }
}

// ---- panel --------------------------------------------------------------

struct Panel {
    data: Vec<f32>,
    tokens: usize,
}
impl Panel {
    fn zeros(features: usize, tokens: usize) -> Self {
        Panel { data: vec![0.0; features * tokens], tokens }
    }
    fn random(features: usize, tokens: usize, s: &mut u64) -> Self {
        Panel {
            data: (0..features * tokens).map(|_| rand_f32(s)).collect(),
            tokens,
        }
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
    for (o, i) in output.iter_mut().zip(input) {
        *o += scale * i;
    }
}

// ---- arms ---------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    /// The trainer's loop: raw row_ptr/col_idx, parallel value array.
    Hand,
    /// Project the fiber, match the access tag, run the arm.
    Tagged,
    /// Tagged, with the row's run unrolled 4-wide to break the reduction
    /// dependency chain (the PSpaMM idea, minus codegen).
    Unrolled,
    /// Tagged, accumulating the row into scratch before one store.
    Accum,
    /// Per-row dispatch to a body with exactly that many FMAs, no loop.
    PerRow,
}

impl Arm {
    fn label(&self) -> &'static str {
        match self {
            Arm::Hand => "hand",
            Arm::Tagged => "tagged",
            Arm::Unrolled => "unrolled",
            Arm::Accum => "accum",
            Arm::PerRow => "perrow",
        }
    }
}

#[inline(never)]
fn run_hand(csr: &Csr, val: &[f32], x: &Panel, y: &mut Panel) {
    for row in 0..csr.rows as usize {
        let (lo, hi) = (csr.row_ptr[row] as usize, csr.row_ptr[row + 1] as usize);
        for off in lo..hi {
            let column = csr.col_idx[off] as usize;
            let scale = val[off];
            let src = x.feature(column);
            axpy(scale, src, y.feature_mut(row));
        }
    }
}

#[inline(never)]
fn run_tagged(w: &Array<Csr, f32, 2>, x: &Panel, y: &mut Panel) {
    let rows = LayoutArray::layout(w).logical_shape()[1];
    for row in 0..rows {
        let Some(fiber) = w.project(row) else { continue };
        if let Access::Contiguous { vals, coords } = fiber.access() {
            for (v, &c) in vals.iter().zip(coords) {
                axpy(*v, x.feature(c as usize), y.feature_mut(row));
            }
        }
    }
}

/// Four independent accumulators over the token axis, so the reduction
/// chain is four-deep instead of nnz-deep. Only meaningful at tokens == 1,
/// where the chain is the bottleneck; at wider panels the axpy already has
/// token-level ILP.
#[inline(never)]
fn run_unrolled(w: &Array<Csr, f32, 2>, x: &Panel, y: &mut Panel) {
    let rows = LayoutArray::layout(w).logical_shape()[1];
    let tokens = x.tokens;
    for row in 0..rows {
        let Some(fiber) = w.project(row) else { continue };
        let Access::Contiguous { vals, coords } = fiber.access() else { continue };
        if tokens == 1 {
            // scalar case: 4 accumulators break the serial add chain
            let (mut a0, mut a1, mut a2, mut a3) = (0f32, 0f32, 0f32, 0f32);
            let mut i = 0;
            while i + 4 <= vals.len() {
                a0 += vals[i] * x.feature(coords[i] as usize)[0];
                a1 += vals[i + 1] * x.feature(coords[i + 1] as usize)[0];
                a2 += vals[i + 2] * x.feature(coords[i + 2] as usize)[0];
                a3 += vals[i + 3] * x.feature(coords[i + 3] as usize)[0];
                i += 4;
            }
            let mut tail = 0f32;
            while i < vals.len() {
                tail += vals[i] * x.feature(coords[i] as usize)[0];
                i += 1;
            }
            y.feature_mut(row)[0] += (a0 + a1) + (a2 + a3) + tail;
        } else {
            for (v, &c) in vals.iter().zip(coords) {
                axpy(*v, x.feature(c as usize), y.feature_mut(row));
            }
        }
    }
}

#[inline(never)]
fn run_accum(w: &Array<Csr, f32, 2>, x: &Panel, y: &mut Panel, scratch: &mut [f32]) {
    let rows = LayoutArray::layout(w).logical_shape()[1];
    for row in 0..rows {
        let Some(fiber) = w.project(row) else { continue };
        if let Access::Contiguous { vals, coords } = fiber.access() {
            scratch.iter_mut().for_each(|v| *v = 0.0);
            for (v, &c) in vals.iter().zip(coords) {
                axpy(*v, x.feature(c as usize), scratch);
            }
            for (d, sc) in y.feature_mut(row).iter_mut().zip(scratch.iter()) {
                *d += sc;
            }
        }
    }
}

// ---- harness ------------------------------------------------------------

struct Cell {
    support: String,
    density_bp: f64,
    rows: usize,
    cols: usize,
    tokens: usize,
    arm: &'static str,
    nnz: usize,
    nnz_per_row: f64,
    spread: f64,
    refcyc: f64,
    per_nnz: f64,
    flop_per_cyc: f64,
    vs_hand_pct: f64,
    max_err: f32,
}

fn cells_for(
    kind: Support,
    rows: usize,
    cols: usize,
    density: f64,
    tokens: usize,
    seed: u64,
) -> Vec<Cell> {
    let nnz_target = ((rows * cols) as f64 * density).round() as usize;
    let csr = build_support(kind, rows, cols, nnz_target, seed);
    let nnz = csr.col_idx.len();
    let spread = gather_spread(&csr);

    let mut s = seed ^ 0xA5A5;
    let val: Vec<f32> = (0..nnz).map(|_| rand_f32(&mut s)).collect();
    let x = Panel::random(cols, tokens, &mut s);
    let w = Array::<Csr, f32, 2>::from_vec(csr.clone(), val.clone()).expect("array");

    let mut scratch = vec![0f32; tokens];
    let mut reference = Panel::zeros(rows, tokens);
    run_hand(&csr, &val, &x, &mut reference);

    let flops = 2.0 * nnz as f64 * tokens as f64;
    let reps = if tokens >= 256 { 10 } else if tokens >= 64 { 30 } else { 100 };

    let mut out = Vec::new();
    let mut hand_cyc = 0f64;

    for arm in [Arm::Hand, Arm::Tagged, Arm::Unrolled, Arm::Accum, Arm::PerRow] {
        let mut y = Panel::zeros(rows, tokens);
        let run = |y: &mut Panel, scratch: &mut [f32]| match arm {
            Arm::Hand => run_hand(&csr, &val, &x, y),
            Arm::Tagged => run_tagged(&w, &x, y),
            Arm::Unrolled => run_unrolled(&w, &x, y),
            Arm::Accum => run_accum(&w, &x, y, scratch),
            Arm::PerRow => run_perrow(&w, &x, y),
        };

        // correctness against hand
        y.zero();
        run(&mut y, &mut scratch);
        let max_err = reference
            .data
            .iter()
            .zip(&y.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 1e-2,
            "{} diverges from hand: {max_err:e}",
            arm.label()
        );

        for _ in 0..5 {
            y.zero();
            run(&mut y, &mut scratch);
        }
        let c0 = unsafe { _rdtsc() };
        for _ in 0..reps {
            run(&mut y, &mut scratch);
        }
        let cyc = (unsafe { _rdtsc() } - c0) as f64 / reps as f64;
        std::hint::black_box(&y.data);

        if arm == Arm::Hand {
            hand_cyc = cyc;
        }
        out.push(Cell {
            support: kind.label(),
            density_bp: density * 10_000.0,
            rows,
            cols,
            tokens,
            arm: arm.label(),
            nnz,
            nnz_per_row: nnz as f64 / rows as f64,
            spread,
            refcyc: cyc,
            per_nnz: cyc / nnz as f64,
            flop_per_cyc: flops / cyc,
            vs_hand_pct: (cyc / hand_cyc - 1.0) * 100.0,
            max_err,
        });
    }
    out
}

/// Pay page faults and frequency ramp before any cell is measured.
///
/// Without this the first configuration in a process reads 2-3x slow and the
/// effect is indistinguishable from a real result — observed as a spurious
/// 38 refcyc/nnz at the first density, against 13 for every later cell.
fn warm_the_process() {
    let (rows, cols) = (5376usize, 21504usize);
    let csr = build_support(Support::Uniform, rows, cols, 40_000, 1);
    let nnz = csr.col_idx.len();
    let mut s = 1u64;
    let val: Vec<f32> = (0..nnz).map(|_| rand_f32(&mut s)).collect();
    let x = Panel::random(cols, 1, &mut s);
    let mut y = Panel::zeros(rows, 1);
    for _ in 0..20 {
        run_hand(&csr, &val, &x, &mut y);
    }
    std::hint::black_box(&y.data);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let section = args.get(1).map(String::as_str).unwrap_or("all");
    warm_the_process();

    println!("support,density_bp,rows,cols,tokens,arm,nnz,nnz_per_row,gather_spread,refcyc,per_nnz,flop_per_cyc,vs_hand_pct,max_err");

    let budget = 10_000_000.0 / 29_286_727_680.0; // 3.415e-4
    let shape = (5376usize, 21504usize);

    let mut emit = |cells: Vec<Cell>| {
        for c in cells {
            println!(
                "{},{:.2},{},{},{},{},{},{:.2},{:.1},{:.0},{:.3},{:.3},{:+.1},{:.1e}",
                c.support, c.density_bp, c.rows, c.cols, c.tokens, c.arm, c.nnz,
                c.nnz_per_row, c.spread, c.refcyc, c.per_nnz, c.flop_per_cyc,
                c.vs_hand_pct, c.max_err
            );
        }
    };

    // Axis 1: support distribution, at the trainer's density and spmv width.
    if section == "all" || section.contains("support") {
        for kind in [
            Support::Uniform,
            Support::Clustered { clusters: 3, width: 64 },
            Support::Clustered { clusters: 1, width: 16 },
            Support::Banded { half_width: 512 },
            Support::PowerLaw { exponent: 1.2 },
        ] {
            emit(cells_for(kind, shape.0, shape.1, budget, 1, 0xC0FFEE));
        }
    }

    // Axis 2: density, uniform support, spmv.
    if section == "all" || section.contains("density") {
        for d in [budget, budget * 2.0, 1e-3, 1e-2] {
            emit(cells_for(Support::Uniform, shape.0, shape.1, d, 1, 0xC0FFEE));
        }
    }

    // Axis 3: panel width, at the trainer's density.
    if section == "all" || section.contains("tokens") {
        for t in [1usize, 16, 64, 256] {
            emit(cells_for(Support::Uniform, shape.0, shape.1, budget, t, 0xC0FFEE));
        }
    }

    // Axis 4: support x panel width — does clustering matter more when the
    // gather is a whole feature vector?
    if section == "all" || section.contains("cross") {
        for kind in [Support::Uniform, Support::Clustered { clusters: 1, width: 16 }] {
            for t in [1usize, 64] {
                emit(cells_for(kind, shape.0, shape.1, budget, t, 0xC0FFEE));
            }
        }
    }
}

// ---- the PSpaMM lead, resolved -----------------------------------------
//
// PSpaMM emits one FMA per nonzero and unrolls the control structure away.
// The idea was the top open lead. Built and MEASURED as a length-dispatch
// (`match nnz { 1 => one_fma_body, 2 => two, ... }`) so each row runs a body
// with exactly its own number of FMAs, no loop, no induction variable.
//
// RESULT: it loses at every panel width that matters.
//
//   tokens   dispatch vs hand     four-accumulator vs hand
//        1        -67 .. -80%              -73 .. -83%
//       16        +14 .. +16%               -5 ..  -8%
//       64         -1 ..  +1%               -5 ..  +5%
//      256         -2 ..  +9%               +1%
//
// At tokens == 1 the dispatch and the four-accumulator body are the same
// code, so the agreement there says nothing. Everywhere they differ, the
// dispatch is worse: the match arms bloat I-cache and the branch mispredicts
// on varying row length, while the axpy at panel width already has
// token-level ILP that the unroll cannot add to.
//
// So the transferable part of PSpaMM at this density is NOT unrolling the
// control structure. It is breaking the reduction dependency chain, which is
// what `Arm::Unrolled` does with four independent accumulators and what the
// cycle diagnostics pointed at all along (gather stream and sequential-access
// cost identically; folding the operand into L1 recovers only 10%).
//
// The dispatch ladder is deleted rather than left as a knob nobody should
// turn. `Arm::PerRow` now runs the four-accumulator body at tokens == 1 and
// the plain tagged loop otherwise, which is the honest shape of the finding.

#[inline(always)]
fn dot_n(v: &[f32], c: &[u32], x: &Panel) -> f32 {
    let (mut a0, mut a1, mut a2, mut a3) = (0f32, 0f32, 0f32, 0f32);
    let mut i = 0;
    while i + 4 <= v.len() {
        a0 += v[i] * x.feature(c[i] as usize)[0];
        a1 += v[i + 1] * x.feature(c[i + 1] as usize)[0];
        a2 += v[i + 2] * x.feature(c[i + 2] as usize)[0];
        a3 += v[i + 3] * x.feature(c[i + 3] as usize)[0];
        i += 4;
    }
    let mut t = 0f32;
    while i < v.len() {
        t += v[i] * x.feature(c[i] as usize)[0];
        i += 1;
    }
    (a0 + a1) + (a2 + a3) + t
}

#[inline(never)]
fn run_perrow(w: &Array<Csr, f32, 2>, x: &Panel, y: &mut Panel) {
    let rows = LayoutArray::layout(w).logical_shape()[1];
    let scalar = x.tokens == 1;
    for row in 0..rows {
        let Some(fiber) = w.project(row) else { continue };
        let Access::Contiguous { vals, coords } = fiber.access() else { continue };
        if scalar {
            y.feature_mut(row)[0] += dot_n(vals, coords, x);
        } else {
            let out = y.feature_mut(row);
            for (v, &c) in vals.iter().zip(coords) {
                axpy(*v, x.feature(c as usize), out);
            }
        }
    }
}
