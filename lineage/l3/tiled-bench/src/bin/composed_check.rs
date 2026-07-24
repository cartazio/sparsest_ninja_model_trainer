use numerical_layout::{Array, Csr, Dense, Layout};
use tiled_bench::attn_composed::{attention, attention_pattern, output_array};
use tiled_bench::attn_v5::{build_rect_csr, keep};
use tiled_bench::fiber::{build_k_store, build_q_panel, build_v_store, MR, NR};
use std::time::Instant;

const D: usize = 64;
const KN: usize = D * NR;
const QN: usize = D * MR;

fn sm(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s; z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31)
}
fn rf(s: &mut u64) -> f32 { ((sm(s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }

fn oracle(q: &[f32], k: &[f32], v: &[f32], out: &mut [f32],
          n: usize, d: usize, ns: usize, nw: usize, scale: f32) {
    let mut sc = vec![0f32; n];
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
        for ki in 0..n { let p = sc[ki]; if p == 0.0 { continue; }
            let vr = &v[ki * d..][..d];
            for t in 0..d { o[t] += p * vr[t]; } }
        let inv = 1.0 / l;
        for t in 0..d { o[t] *= inv; }
    }
}

fn main() {
    let scale = 1.0 / (D as f32).sqrt();

    // Correctness
    for &(n, ns, nw) in &[(1024usize, 128usize, 256usize), (2048, 64, 512)] {
        let mut s = 7u64;
        let q: Vec<f32> = (0..n * D).map(|_| rf(&mut s)).collect();
        let k: Vec<f32> = (0..n * D).map(|_| rf(&mut s)).collect();
        let v: Vec<f32> = (0..n * D).map(|_| rf(&mut s)).collect();

        let csr = build_rect_csr(n, ns, nw);
        let pattern = attention_pattern(csr);
        let qp = build_q_panel::<QN>(&q, n, D);
        let ks = build_k_store::<KN>(&k, n, D);
        let vs = build_v_store::<KN>(&v, n, D);
        let mut out_arr = output_array(n, D);
        unsafe { attention(&pattern, &qp, &ks, &vs, &mut out_arr, n, D, ns, nw, scale); }

        let mut out_ref = vec![0f32; n * D];
        oracle(&q, &k, &v, &mut out_ref, n, D, ns, nw, scale);

        let mut worst = 0f32;
        for qi in 0..n {
            for d in 0..D {
                let got = *out_arr.get([d, qi]).expect("out");
                let want = out_ref[qi * D + d];
                let e = (got - want).abs();
                if e > worst { worst = e; }
            }
        }
        println!("# ctx={n} sink={ns} win={nw}: composed kernel vs oracle {worst:.3e}");
        assert!(worst < 1e-4, "diverges: {worst:e}");
    }

    // Speed
    println!("# composed kernel, sink=128 win=2048, 1 thread");
    for &n in &[8192usize, 16384] {
        let (ns, nw) = (128, 2048);
        let mut sd = 42u64;
        let q: Vec<f32> = (0..n * D).map(|_| rf(&mut sd)).collect();
        let k: Vec<f32> = (0..n * D).map(|_| rf(&mut sd)).collect();
        let v: Vec<f32> = (0..n * D).map(|_| rf(&mut sd)).collect();

        let csr = build_rect_csr(n, ns, nw);
        let pattern = attention_pattern(csr);
        let qp = build_q_panel::<QN>(&q, n, D);
        let ks = build_k_store::<KN>(&k, n, D);
        let vs = build_v_store::<KN>(&v, n, D);
        let mut out_arr = output_array(n, D);

        // warmup
        unsafe { attention(&pattern, &qp, &ks, &vs, &mut out_arr, n, D, ns, nw, scale); }
        let rounds = 3;
        let t0 = Instant::now();
        for _ in 0..rounds {
            unsafe { attention(&pattern, &qp, &ks, &vs, &mut out_arr, n, D, ns, nw, scale); }
        }
        let dt = t0.elapsed().as_secs_f64() / rounds as f64;
        std::hint::black_box(out_arr.as_slice());
        println!("ctx={n} | {:7.1} ms/head", dt * 1e3);
    }
}
