// v2 kernel validation + speed check vs v1.

use tiled_bench::attn_v2::{
    build_sink_window_csr, keep, sparse_attention_v2, transpose_k, TILE,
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

fn dense_reference(
    q: &[f32], k: &[f32], v: &[f32], out: &mut [f32],
    n_ctx: usize, d_head: usize, n_sink: usize, n_window: usize, scale: f32,
) {
    let mut scores = vec![f32::NEG_INFINITY; n_ctx];
    for qi in 0..n_ctx {
        let q_row = &q[qi * d_head..][..d_head];
        let mut mx = f32::NEG_INFINITY;
        for ki in 0..n_ctx {
            scores[ki] = if keep(qi, ki, n_sink, n_window) {
                let k_row = &k[ki * d_head..][..d_head];
                let mut dot = 0f32;
                for d in 0..d_head {
                    dot += q_row[d] * k_row[d];
                }
                let sc = dot * scale;
                if sc > mx {
                    mx = sc;
                }
                sc
            } else {
                f32::NEG_INFINITY
            };
        }
        let mut l = 0f32;
        for ki in 0..n_ctx {
            if scores[ki] != f32::NEG_INFINITY {
                scores[ki] = (scores[ki] - mx).exp();
                l += scores[ki];
            } else {
                scores[ki] = 0.0;
            }
        }
        let o = &mut out[qi * d_head..][..d_head];
        o.iter_mut().for_each(|x| *x = 0.0);
        for ki in 0..n_ctx {
            let p = scores[ki];
            if p == 0.0 {
                continue;
            }
            let v_row = &v[ki * d_head..][..d_head];
            for d in 0..d_head {
                o[d] += p * v_row[d];
            }
        }
        let inv_l = 1.0 / l;
        for d in 0..d_head {
            o[d] *= inv_l;
        }
    }
}

fn main() {
    let d_head = 64usize;
    let scale = 1.0 / (d_head as f32).sqrt();

    assert!(
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"),
        "v2 kernel requires AVX2+FMA"
    );

    // ---- correctness sweep: several sizes and sink/window configs ----
    for &(n_ctx, ns, nw) in &[(512usize, 32usize, 128usize), (1024, 128, 256), (2048, 64, 512)] {
        let mut s = 7u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let csr = build_sink_window_csr(n_ctx, ns, nw);
        let kt_slabs = transpose_k(&k, n_ctx, d_head);
        let mut out_v2 = vec![0f32; n_ctx * d_head];
        let mut out_ref = vec![0f32; n_ctx * d_head];
        unsafe {
            sparse_attention_v2(
                &csr, &q, &kt_slabs, &v, &mut out_v2, n_ctx, d_head, ns, nw, scale,
            );
        }
        dense_reference(&q, &k, &v, &mut out_ref, n_ctx, d_head, ns, nw, scale);
        let worst = out_v2
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!("# ctx={n_ctx} sink={ns} win={nw}: worst abs err {worst:.3e}");
        assert!(worst < 1e-4, "v2 diverges from oracle");
    }

    // ---- speed: v2 at benchmark shapes ----
    let n_sink = 128usize;
    let n_window = 2048usize;
    println!("# v2 kernel speed (sink=128 window=2048 dhead=64, 1 thread, per-head)");
    for &n_ctx in &[8192usize, 16384, 32768] {
        let mut s = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let csr = build_sink_window_csr(n_ctx, n_sink, n_window);
        let t_tr = Instant::now();
        let kt_slabs = transpose_k(&k, n_ctx, d_head);
        let tr_ms = t_tr.elapsed().as_secs_f64() * 1e3;
        let mut out = vec![0f32; n_ctx * d_head];
        unsafe {
            sparse_attention_v2(
                &csr, &q, &kt_slabs, &v, &mut out, n_ctx, d_head, n_sink, n_window, scale,
            );
        }
        let reps = if n_ctx >= 32768 { 4 } else { 6 };
        let t0 = Instant::now();
        for _ in 0..reps {
            unsafe {
                sparse_attention_v2(
                    &csr, &q, &kt_slabs, &v, &mut out, n_ctx, d_head, n_sink, n_window, scale,
                );
            }
        }
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        std::hint::black_box(&out);
        let live_tiles = csr.col_idx.len();
        let flop = 4.0 * live_tiles as f64 * (TILE * TILE) as f64 * d_head as f64;
        println!(
            "ctx={n_ctx:6} | {:7.1} ms/head | computed {:5.1} GF/s | (K transpose once: {:.1} ms)",
            dt * 1e3,
            flop / dt / 1e9,
            tr_ms
        );
    }
}
