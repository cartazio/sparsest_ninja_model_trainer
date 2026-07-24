// The cache model's second prediction: with window=8192 the K+V band is 4MB
// (> 2MB L2), v2 streams from L3, and panel reuse should pay. Interleaved
// v2/v3 timing to kill anchor drift.

use tiled_bench::attn_v2::{
    build_sink_window_csr, sparse_attention_v2, sparse_attention_v3, transpose_k,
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

fn main() {
    let d_head = 64usize;
    let n_sink = 128usize;
    let scale = 1.0 / (d_head as f32).sqrt();
    let n_ctx = 32768usize;

    for &n_window in &[4096usize] {
        let band_mb = (n_window * d_head * 4 * 2) as f64 / (1024.0 * 1024.0);
        println!("# ctx=32K window={n_window} -> K+V band {band_mb:.0} MB (L2 = 2 MB)");
        let mut sd = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let csr = build_sink_window_csr(n_ctx, n_sink, n_window);
        let kt_slabs = transpose_k(&k, n_ctx, d_head);
        let mut out = vec![0f32; n_ctx * d_head];
        let mut out3 = vec![0f32; n_ctx * d_head];

        // warm both
        unsafe {
            sparse_attention_v2(&csr, &q, &kt_slabs, &v, &mut out, n_ctx, d_head, n_sink, n_window, scale);
            sparse_attention_v3(&csr, &q, &kt_slabs, &v, &mut out3, n_ctx, d_head, n_sink, n_window, scale, 8);
        }
        let worst = out3.iter().zip(&out).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-4);

        // interleaved: (v2, v3-P8, v3-P16) x 3 rounds
        let mut t_v2 = 0.0;
        let mut t_p8 = 0.0;
        let mut t_p16 = 0.0;
        let rounds = 3;
        for _ in 0..rounds {
            let t = Instant::now();
            unsafe { sparse_attention_v2(&csr, &q, &kt_slabs, &v, &mut out, n_ctx, d_head, n_sink, n_window, scale); }
            t_v2 += t.elapsed().as_secs_f64();
            let t = Instant::now();
            unsafe { sparse_attention_v3(&csr, &q, &kt_slabs, &v, &mut out3, n_ctx, d_head, n_sink, n_window, scale, 8); }
            t_p8 += t.elapsed().as_secs_f64();
            let t = Instant::now();
            unsafe { sparse_attention_v3(&csr, &q, &kt_slabs, &v, &mut out3, n_ctx, d_head, n_sink, n_window, scale, 16); }
            t_p16 += t.elapsed().as_secs_f64();
        }
        std::hint::black_box((&out, &out3));
        println!("  v2 (no panel):  {:7.1} ms", t_v2 / rounds as f64 * 1e3);
        println!("  v3 P=8:         {:7.1} ms  ({:.2}x)", t_p8 / rounds as f64 * 1e3, t_v2 / t_p8);
        println!("  v3 P=16:        {:7.1} ms  ({:.2}x)", t_p16 / rounds as f64 * 1e3, t_v2 / t_p16);
    }
}
