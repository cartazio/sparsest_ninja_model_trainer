use tiled_bench::rng::Rng;
use tiled_bench::tiled::{TiledMat, padded_token_extent, B, BB};
use std::time::Instant;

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

/// Naive dense: y[r*t+k] += w[r*cols+c] * x[c*t+k]
fn dense_forward(w: &[f32], x: &[f32], y: &mut [f32], rows: usize, cols: usize, t: usize) {
    for r in 0..rows {
        for c in 0..cols {
            let wv = w[r * cols + c];
            if wv == 0.0 { continue; }
            for k in 0..t { y[r * t + k] += wv * x[c * t + k]; }
        }
    }
}

fn materialize(m: &TiledMat, rows: usize, cols: usize) -> Vec<f32> {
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

fn bench_one(label: &str, rows: usize, cols: usize, logical_t: usize, density: f32) {
    let t = padded_token_extent(logical_t);
    let m = random_tiled(rows, cols, density, 42);
    let dense_w = materialize(&m, rows, cols);
    let mut rng = Rng::new(7);
    let x: Vec<f32> = (0..cols * t).map(|_| rng.next_normal()).collect();

    let ntiles = m.ntiles();
    let total_tiles = (rows / B) * (cols / B);
    let nnz = ntiles * BB;
    let ambient = rows * cols;
    // FLOPs per forward: 2 * nnz * t (one mul, one add per scalar per token)
    let flop_sparse = 2.0 * nnz as f64 * t as f64;
    let flop_dense = 2.0 * ambient as f64 * t as f64;

    // warmup
    let mut y = vec![0.0f32; rows * t];
    for _ in 0..3 { y.fill(0.0); m.forward_add(&x, &mut y, t); }

    // tiled vectorized
    let iters = (500_000_000.0 / flop_sparse).max(5.0) as usize;
    let t0 = Instant::now();
    for _ in 0..iters { y.fill(0.0); m.forward_add(&x, &mut y, t); }
    let dt_vec = t0.elapsed().as_secs_f64();
    let gflops_vec = flop_sparse * iters as f64 / dt_vec / 1e9;

    // tiled scalar
    let t0 = Instant::now();
    for _ in 0..iters { y.fill(0.0); m.forward_scalar(&x, &mut y, t); }
    let dt_scl = t0.elapsed().as_secs_f64();
    let gflops_scl = flop_sparse * iters as f64 / dt_scl / 1e9;

    // dense naive (fewer iters — it's slower)
    let dense_iters = (iters as f64 * density as f64).max(2.0) as usize;
    let t0 = Instant::now();
    for _ in 0..dense_iters { y.fill(0.0); dense_forward(&dense_w, &x, &mut y, rows, cols, t); }
    let dt_dns = t0.elapsed().as_secs_f64();
    let gflops_dns = flop_dense * dense_iters as f64 / dt_dns / 1e9;
    std::hint::black_box(&y);

    println!("{label:42} tiles={ntiles:5}/{total_tiles:5} ({:5.1}%)  \
              vec={gflops_vec:6.2} GF/s  scl={gflops_scl:6.2} GF/s  \
              dns={gflops_dns:6.2} GF/s  vec/dns={:5.2}x  vec/scl={:4.1}x",
             100.0 * ntiles as f64 / total_tiles as f64,
             gflops_vec / gflops_dns.max(1e-9),
             gflops_vec / gflops_scl.max(1e-9));
}

fn main() {
    println!("# tiled BSR vs dense naive forward — x86_64 AVX2");
    println!("# rows×cols  T  density");
    for &(rows, cols) in &[(512, 512), (1024, 1024), (2048, 512)] {
        for &logical_t in &[128, 257] {
            for &density in &[0.02, 0.05, 0.10, 0.25, 0.50] {
                let label = format!("{rows}x{cols} T={logical_t} d={:.0}%", density * 100.0);
                bench_one(&label, rows, cols, logical_t, density);
            }
        }
    }
}
