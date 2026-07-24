use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use tiled_bench::rng::Rng;
use tiled_bench::tiled::{TiledMat, padded_token_extent, B, BB};

fn random_tiled(rows: usize, cols: usize, density: f32, seed: u64) -> TiledMat {
    let mut rng = Rng::new(seed);
    let brows = rows / B;
    let bcols = cols / B;
    let total_tiles = brows * bcols;
    let live_tiles = ((total_tiles as f32 * density) as usize).max(1);
    let mut set = std::collections::HashSet::new();
    let mut coords = Vec::new();
    while set.len() < live_tiles {
        let br = rng.uniform_below(brows as u64) as u32;
        let bc = rng.uniform_below(bcols as u64) as u32;
        if set.insert((br, bc)) {
            for r in 0..B as u32 {
                for c in 0..B as u32 {
                    coords.push((br * B as u32 + r, bc * B as u32 + c, rng.next_normal() * 0.1));
                }
            }
        }
    }
    TiledMat::from_coords(rows, cols, &coords)
}

/// Naive dense matmul: y[rows][T] += W[rows][cols] * x[cols][T], feature-major.
fn dense_forward(w: &[f32], x: &[f32], y: &mut [f32], rows: usize, cols: usize, t: usize) {
    for r in 0..rows {
        for c in 0..cols {
            let wv = w[r * cols + c];
            if wv == 0.0 { continue; }
            let xrow = &x[c * t..(c + 1) * t];
            let yrow = &mut y[r * t..(r + 1) * t];
            for k in 0..t { yrow[k] += wv * xrow[k]; }
        }
    }
}

/// Dense W from tiled representation.
fn materialize_dense(m: &TiledMat, rows: usize, cols: usize) -> Vec<f32> {
    let mut d = vec![0.0f32; rows * cols];
    for br in 0..m.brows {
        for ti in m.rowptr[br] as usize..m.rowptr[br + 1] as usize {
            let bc = m.colidx[ti] as usize;
            for r in 0..B { for c in 0..B {
                d[(br * B + r) * cols + bc * B + c] = m.val[ti * BB + r * B + c];
            } }
        }
    }
    d
}

fn bench_forward(c: &mut Criterion) {
    let mut group = c.benchmark_group("forward_spmv");

    for &(rows, cols) in &[(512, 512), (1024, 1024), (2048, 512)] {
        for &logical_t in &[64, 128, 257] {
            let t = padded_token_extent(logical_t);
            for &density in &[0.02, 0.05, 0.10, 0.25] {
                let label = format!("{rows}x{cols}_T{logical_t}_d{:.0}pct", density * 100.0);
                let m = random_tiled(rows, cols, density, 42);
                let dense_w = materialize_dense(&m, rows, cols);
                let mut rng = Rng::new(7);
                let x: Vec<f32> = (0..cols * t).map(|_| rng.next_normal()).collect();

                group.bench_function(BenchmarkId::new("tiled_avx2", &label), |b| {
                    let mut y = vec![0.0f32; rows * t];
                    b.iter(|| {
                        y.fill(0.0);
                        m.forward_add(black_box(&x), black_box(&mut y), t);
                        black_box(&y);
                    });
                });

                group.bench_function(BenchmarkId::new("tiled_scalar", &label), |b| {
                    let mut y = vec![0.0f32; rows * t];
                    b.iter(|| {
                        y.fill(0.0);
                        m.forward_scalar(black_box(&x), black_box(&mut y), t);
                        black_box(&y);
                    });
                });

                group.bench_function(BenchmarkId::new("dense_naive", &label), |b| {
                    let mut y = vec![0.0f32; rows * t];
                    b.iter(|| {
                        y.fill(0.0);
                        dense_forward(
                            black_box(&dense_w), black_box(&x),
                            black_box(&mut y), rows, cols, t,
                        );
                        black_box(&y);
                    });
                });
            }
        }
    }
    group.finish();
}

fn bench_backward(c: &mut Criterion) {
    let mut group = c.benchmark_group("backward_spmv");

    for &(rows, cols) in &[(512, 512), (1024, 1024)] {
        for &logical_t in &[128, 257] {
            let t = padded_token_extent(logical_t);
            for &density in &[0.05, 0.10] {
                let label = format!("{rows}x{cols}_T{logical_t}_d{:.0}pct", density * 100.0);
                let m = random_tiled(rows, cols, density, 42);
                let mut rng = Rng::new(7);
                let x: Vec<f32> = (0..cols * t).map(|_| rng.next_normal()).collect();
                let dy: Vec<f32> = (0..rows * t).map(|_| rng.next_normal()).collect();

                group.bench_function(BenchmarkId::new("tiled", &label), |b| {
                    let mut gv = vec![0.0f32; m.val.len()];
                    let mut dx = vec![0.0f32; cols * t];
                    b.iter(|| {
                        gv.fill(0.0);
                        dx.fill(0.0);
                        m.backward(black_box(&mut gv), black_box(&x), black_box(&dy), black_box(&mut dx), t);
                        black_box((&gv, &dx));
                    });
                });

                group.bench_function(BenchmarkId::new("tiled_scalar", &label), |b| {
                    let mut gv = vec![0.0f32; m.val.len()];
                    let mut dx = vec![0.0f32; cols * t];
                    b.iter(|| {
                        gv.fill(0.0);
                        dx.fill(0.0);
                        m.backward_scalar(black_box(&mut gv), black_box(&x), black_box(&dy), black_box(&mut dx), t);
                        black_box((&gv, &dx));
                    });
                });
            }
        }
    }
    group.finish();
}

criterion_group!(benches, bench_forward, bench_backward);
criterion_main!(benches);
