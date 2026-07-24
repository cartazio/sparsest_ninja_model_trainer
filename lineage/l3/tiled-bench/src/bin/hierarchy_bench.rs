// Full-hierarchy v4 vs v3 vs v2 at both L2 regimes. Extents from
// derive_tiling over the machine's actual cache sizes. Interleaved timing.

use tiled_bench::attn_v2::{
    build_sink_window_csr, derive_tiling, sparse_attention_v2, sparse_attention_v3,
    sparse_attention_v4, transpose_k,
};
use std::time::Instant;

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
fn rand_f32(s: &mut u64) -> f32 {
    ((splitmix(s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn read_cache(path: &str) -> Option<usize> {
    let t = std::fs::read_to_string(path).ok()?;
    let t = t.trim();
    let (num, mult) = if let Some(k) = t.strip_suffix('K') {
        (k, 1024)
    } else if let Some(m) = t.strip_suffix('M') {
        (m, 1024 * 1024)
    } else {
        (t, 1)
    };
    Some(num.parse::<usize>().ok()? * mult)
}

fn main() {
    let d_head = 64usize;
    let n_sink = 128usize;
    let scale = 1.0 / (d_head as f32).sqrt();
    let n_ctx = 32768usize;

    let l1d = read_cache("/sys/devices/system/cpu/cpu0/cache/index0/size").unwrap_or(48 * 1024);
    let l2 = read_cache("/sys/devices/system/cpu/cpu0/cache/index2/size").unwrap_or(2 * 1024 * 1024);
    let (p1, w2) = derive_tiling(l1d, l2, d_head);
    println!("# machine: L1d={l1d}B L2={l2}B -> derived P1={p1} query tiles, W2={w2} K tiles ({} tokens)", w2 * 8);

    for &n_window in &[2048usize, 8192] {
        let band_mb = (n_window * d_head * 4 * 2) as f64 / (1024.0 * 1024.0);
        println!("# ctx=32K window={n_window} (band {band_mb:.0} MB vs L2 {} MB)", l2 / (1024*1024));
        let mut sd = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let csr = build_sink_window_csr(n_ctx, n_sink, n_window);
        let kt_slabs = transpose_k(&k, n_ctx, d_head);
        let mut o2 = vec![0f32; n_ctx * d_head];
        let mut o3 = vec![0f32; n_ctx * d_head];
        let mut o4 = vec![0f32; n_ctx * d_head];

        unsafe {
            sparse_attention_v2(&csr, &q, &kt_slabs, &v, &mut o2, n_ctx, d_head, n_sink, n_window, scale);
            sparse_attention_v3(&csr, &q, &kt_slabs, &v, &mut o3, n_ctx, d_head, n_sink, n_window, scale, p1);
            sparse_attention_v4(&csr, &q, &kt_slabs, &v, &mut o4, n_ctx, d_head, n_sink, n_window, scale, p1, w2);
        }
        let w3 = o3.iter().zip(&o2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let w4 = o4.iter().zip(&o2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(w3 < 1e-4 && w4 < 1e-4, "divergence v3={w3:e} v4={w4:e}");
        println!("  correctness: v3 err {w3:.1e}, v4 err {w4:.1e} (vs v2)");

        let rounds = 3;
        let (mut t2, mut t3, mut t4) = (0.0f64, 0.0f64, 0.0f64);
        for _ in 0..rounds {
            let t = Instant::now();
            unsafe { sparse_attention_v2(&csr, &q, &kt_slabs, &v, &mut o2, n_ctx, d_head, n_sink, n_window, scale); }
            t2 += t.elapsed().as_secs_f64();
            let t = Instant::now();
            unsafe { sparse_attention_v3(&csr, &q, &kt_slabs, &v, &mut o3, n_ctx, d_head, n_sink, n_window, scale, p1); }
            t3 += t.elapsed().as_secs_f64();
            let t = Instant::now();
            unsafe { sparse_attention_v4(&csr, &q, &kt_slabs, &v, &mut o4, n_ctx, d_head, n_sink, n_window, scale, p1, w2); }
            t4 += t.elapsed().as_secs_f64();
        }
        std::hint::black_box((&o2, &o3, &o4));
        let r = rounds as f64;
        println!("  v2 (reg only):        {:7.1} ms", t2 / r * 1e3);
        println!("  v3 (reg+L1):          {:7.1} ms  ({:.2}x)", t3 / r * 1e3, t2 / t3);
        println!("  v4 (reg+L1+L2 bands): {:7.1} ms  ({:.2}x)", t4 / r * 1e3, t2 / t4);
    }
}
