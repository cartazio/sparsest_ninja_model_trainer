// Sweep the panel size P for the v3 kernel; validate vs v2; mark the
// cache-model prediction (P* ~ 8-12 from L1d=48KB).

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
    let n_window = 2048usize;
    let scale = 1.0 / (d_head as f32).sqrt();

    println!("# v3 panel sweep. L1d=48KB -> predicted P* ~ 8-12. panel=1 == v2 loop order.");
    for &n_ctx in &[16384usize, 32768] {
        let mut sd = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let csr = build_sink_window_csr(n_ctx, n_sink, n_window);
        let kt_slabs = transpose_k(&k, n_ctx, d_head);
        let mut out_ref = vec![0f32; n_ctx * d_head];
        let mut out = vec![0f32; n_ctx * d_head];

        unsafe {
            sparse_attention_v2(
                &csr, &q, &kt_slabs, &v, &mut out_ref, n_ctx, d_head, n_sink, n_window, scale,
            );
        }
        // v2 timing anchor
        let reps = if n_ctx >= 32768 { 3 } else { 4 };
        let t0 = Instant::now();
        for _ in 0..reps {
            unsafe {
                sparse_attention_v2(
                    &csr, &q, &kt_slabs, &v, &mut out_ref, n_ctx, d_head, n_sink, n_window, scale,
                );
            }
        }
        let v2_ms = t0.elapsed().as_secs_f64() / reps as f64 * 1e3;
        println!("ctx={n_ctx} | v2 anchor {v2_ms:7.1} ms");

        for &panel in &[1usize, 2, 4, 8, 12, 16, 24, 32] {
            unsafe {
                sparse_attention_v3(
                    &csr, &q, &kt_slabs, &v, &mut out, n_ctx, d_head, n_sink, n_window, scale,
                    panel,
                );
            }
            let worst = out
                .iter()
                .zip(&out_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-4, "P={panel} diverges: {worst:e}");
            let t0 = Instant::now();
            for _ in 0..reps {
                unsafe {
                    sparse_attention_v3(
                        &csr, &q, &kt_slabs, &v, &mut out, n_ctx, d_head, n_sink, n_window,
                        scale, panel,
                    );
                }
            }
            let dt = t0.elapsed().as_secs_f64() / reps as f64 * 1e3;
            std::hint::black_box(&out);
            println!(
                "ctx={n_ctx} | P={panel:2} | {dt:7.1} ms | vs v2 {:5.2}x | err {worst:.1e}",
                v2_ms / dt
            );
        }
    }
}
