// Fibered kernel: correctness vs oracle, then speed vs hand-rolled v5.
use tiled_bench::attn_fibered::attention_fibered;
use tiled_bench::attn_v5::{build_rect_csr, keep, pack_k, pack_q, sparse_attention_v5};
use tiled_bench::fiber::{build_k_store, build_q_panel, build_v_store};
use std::time::Instant;

const D: usize = 64;
const KN: usize = D * 16;
const QN: usize = D * 6;

fn sm(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s; z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31)
}
fn rf(s: &mut u64) -> f32 { ((sm(s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }

fn oracle(q: &[f32], k: &[f32], v: &[f32], out: &mut [f32],
          n: usize, d: usize, ns: usize, nw: usize, scale: f32) {
    let mut sc = vec![f32::NEG_INFINITY; n];
    for qi in 0..n {
        let qr = &q[qi * d..][..d];
        let mut mx = f32::NEG_INFINITY;
        for ki in 0..n {
            sc[ki] = if keep(qi, ki, ns, nw) {
                let kr = &k[ki * d..][..d];
                let mut dot = 0f32;
                for t in 0..d { dot += qr[t] * kr[t]; }
                let s = dot * scale;
                if s > mx { mx = s; }
                s
            } else { f32::NEG_INFINITY };
        }
        let mut l = 0f32;
        for ki in 0..n {
            if sc[ki] != f32::NEG_INFINITY { sc[ki] = (sc[ki] - mx).exp(); l += sc[ki]; }
            else { sc[ki] = 0.0; }
        }
        let o = &mut out[qi * d..][..d];
        o.iter_mut().for_each(|x| *x = 0.0);
        for ki in 0..n {
            let p = sc[ki];
            if p == 0.0 { continue; }
            let vr = &v[ki * d..][..d];
            for t in 0..d { o[t] += p * vr[t]; }
        }
        let inv = 1.0 / l;
        for t in 0..d { o[t] *= inv; }
    }
}

fn main() {
    assert!(std::arch::is_x86_feature_detected!("avx2"));
    let scale = 1.0 / (D as f32).sqrt();

    for &(n, ns, nw) in &[(1024usize, 128usize, 256usize), (2048, 64, 512)] {
        let mut s = 7u64;
        let q: Vec<f32> = (0..n * D).map(|_| rf(&mut s)).collect();
        let k: Vec<f32> = (0..n * D).map(|_| rf(&mut s)).collect();
        let v: Vec<f32> = (0..n * D).map(|_| rf(&mut s)).collect();
        let csr = build_rect_csr(n, ns, nw);
        let qp = build_q_panel::<QN>(&q, n, D);
        let ks = build_k_store::<KN>(&k, n, D);
        let vs = build_v_store::<KN>(&v, n, D);
        let mut of = vec![0f32; n * D];
        let mut oo = vec![0f32; n * D];
        unsafe { attention_fibered(&csr, &qp, &ks, &vs, &mut of, n, D, ns, nw, scale, true); }
        oracle(&q, &k, &v, &mut oo, n, D, ns, nw, scale);
        let w = of.iter().zip(&oo).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("# ctx={n} sink={ns} win={nw}: fibered vs oracle {w:.3e}");
        assert!(w < 1e-4, "fibered kernel diverges");
    }

    let (ns, nw) = (128usize, 2048usize);
    println!("# interleaved: v5 hand-rolled vs fibered (hoisted) vs fibered (per-visit lookup)");
    for &n in &[8192usize, 16384] {
        let mut sd = 42u64;
        let q: Vec<f32> = (0..n * D).map(|_| rf(&mut sd)).collect();
        let k: Vec<f32> = (0..n * D).map(|_| rf(&mut sd)).collect();
        let v: Vec<f32> = (0..n * D).map(|_| rf(&mut sd)).collect();
        let csr = build_rect_csr(n, ns, nw);
        let qph = pack_q(&q, n, D);
        let kph = pack_k(&k, n, D);
        let qp = build_q_panel::<QN>(&q, n, D);
        let ks = build_k_store::<KN>(&k, n, D);
        let vs = build_v_store::<KN>(&v, n, D);
        let mut o5 = vec![0f32; n * D];
        let mut oh = vec![0f32; n * D];
        let mut op = vec![0f32; n * D];
        unsafe {
            sparse_attention_v5(&csr, &qph, &kph, &v, &mut o5, n, D, ns, nw, scale);
            attention_fibered(&csr, &qp, &ks, &vs, &mut oh, n, D, ns, nw, scale, true);
            attention_fibered(&csr, &qp, &ks, &vs, &mut op, n, D, ns, nw, scale, false);
        }
        let wh = oh.iter().zip(&o5).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let wp = op.iter().zip(&o5).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(wh == 0.0 && wp == 0.0, "fibered must match v5 bitwise: {wh:e} {wp:e}");

        let rounds = 3;
        let (mut t5, mut th, mut tp) = (0.0f64, 0.0f64, 0.0f64);
        for _ in 0..rounds {
            let t = Instant::now();
            unsafe { sparse_attention_v5(&csr, &qph, &kph, &v, &mut o5, n, D, ns, nw, scale); }
            t5 += t.elapsed().as_secs_f64();
            let t = Instant::now();
            unsafe { attention_fibered(&csr, &qp, &ks, &vs, &mut oh, n, D, ns, nw, scale, true); }
            th += t.elapsed().as_secs_f64();
            let t = Instant::now();
            unsafe { attention_fibered(&csr, &qp, &ks, &vs, &mut op, n, D, ns, nw, scale, false); }
            tp += t.elapsed().as_secs_f64();
        }
        std::hint::black_box((&o5, &oh, &op));
        let r = rounds as f64;
        println!("ctx={n} | v5 {:7.1} ms | fibered-hoisted {:7.1} ms ({:+.1}%) | fibered-per-visit {:7.1} ms ({:+.1}%)",
            t5 / r * 1e3, th / r * 1e3, (th / t5 - 1.0) * 100.0,
            tp / r * 1e3, (tp / t5 - 1.0) * 100.0);
    }
}
