// v5 validation vs dense oracle + speed vs v2 and FA-reference timings.

use tiled_bench::attn_v5::{build_rect_csr, keep, pack_k, pack_q, sparse_attention_v5};
use tiled_bench::attn_v2::{build_sink_window_csr, sparse_attention_v2, transpose_k};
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
                for d in 0..d_head { dot += q_row[d] * k_row[d]; }
                let sc = dot * scale;
                if sc > mx { mx = sc; }
                sc
            } else { f32::NEG_INFINITY };
        }
        let mut l = 0f32;
        for ki in 0..n_ctx {
            if scores[ki] != f32::NEG_INFINITY {
                scores[ki] = (scores[ki] - mx).exp();
                l += scores[ki];
            } else { scores[ki] = 0.0; }
        }
        let o = &mut out[qi * d_head..][..d_head];
        o.iter_mut().for_each(|x| *x = 0.0);
        for ki in 0..n_ctx {
            let p = scores[ki];
            if p == 0.0 { continue; }
            let v_row = &v[ki * d_head..][..d_head];
            for d in 0..d_head { o[d] += p * v_row[d]; }
        }
        let inv = 1.0 / l;
        for d in 0..d_head { o[d] *= inv; }
    }
}

fn main() {
    assert!(std::arch::is_x86_feature_detected!("avx2"));
    let d_head = 64usize;
    let scale = 1.0 / (d_head as f32).sqrt();

    // correctness: sizes exercising partial final strip (n_ctx % 6 != 0 in strips)
    for &(n_ctx, ns, nw) in &[(512usize, 32usize, 128usize), (1024, 128, 256), (2048, 64, 512)] {
        let mut s = 7u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let csr = build_rect_csr(n_ctx, ns, nw);
        let qp = pack_q(&q, n_ctx, d_head);
        let kp = pack_k(&k, n_ctx, d_head);
        let mut out5 = vec![0f32; n_ctx * d_head];
        let mut oref = vec![0f32; n_ctx * d_head];
        unsafe { sparse_attention_v5(&csr, &qp, &kp, &v, &mut out5, n_ctx, d_head, ns, nw, scale); }
        dense_reference(&q, &k, &v, &mut oref, n_ctx, d_head, ns, nw, scale);
        let worst = out5.iter().zip(&oref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("# ctx={n_ctx} sink={ns} win={nw}: v5 worst err {worst:.3e}");
        assert!(worst < 1e-4, "v5 diverges");
    }

    // speed: interleaved v2 / v5
    let n_sink = 128usize;
    let n_window = 2048usize;
    println!("# interleaved v2 vs v5, sink=128 win=2048 dhead=64, 1 thread");
    for &n_ctx in &[8192usize, 16384] {
        let mut sd = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let csr2 = build_sink_window_csr(n_ctx, n_sink, n_window);
        let kt2 = transpose_k(&k, n_ctx, d_head);
        let csr5 = build_rect_csr(n_ctx, n_sink, n_window);
        let t = Instant::now();
        let qp = pack_q(&q, n_ctx, d_head);
        let kp = pack_k(&k, n_ctx, d_head);
        let pack_ms = t.elapsed().as_secs_f64() * 1e3;
        let mut o2 = vec![0f32; n_ctx * d_head];
        let mut o5 = vec![0f32; n_ctx * d_head];
        unsafe {
            sparse_attention_v2(&csr2, &q, &kt2, &v, &mut o2, n_ctx, d_head, n_sink, n_window, scale);
            sparse_attention_v5(&csr5, &qp, &kp, &v, &mut o5, n_ctx, d_head, n_sink, n_window, scale);
        }
        let w = o5.iter().zip(&o2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(w < 1e-4);
        let rounds = 3;
        let (mut t2, mut t5) = (0.0f64, 0.0f64);
        for _ in 0..rounds {
            let t = Instant::now();
            unsafe { sparse_attention_v2(&csr2, &q, &kt2, &v, &mut o2, n_ctx, d_head, n_sink, n_window, scale); }
            t2 += t.elapsed().as_secs_f64();
            let t = Instant::now();
            unsafe { sparse_attention_v5(&csr5, &qp, &kp, &v, &mut o5, n_ctx, d_head, n_sink, n_window, scale); }
            t5 += t.elapsed().as_secs_f64();
        }
        std::hint::black_box((&o2, &o5));
        let r = rounds as f64;
        // computed GF/s for v5 from its rect CSR
        let live: usize = csr5.col_idx.len();
        let flop5 = 4.0 * live as f64 * (tiled_bench::attn_v5::MR * tiled_bench::attn_v5::NR) as f64 * d_head as f64;
        println!(
            "ctx={n_ctx} | v2 {:7.1} ms | v5 {:7.1} ms ({:.2}x) | v5 computed {:.1} GF/s | packs {pack_ms:.1} ms",
            t2 / r * 1e3, t5 / r * 1e3, t2 / t5, flop5 / (t5 / r) / 1e9
        );
    }
}
