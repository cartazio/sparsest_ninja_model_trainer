// Interleaved: hand-rolled v5 vs composed (layout-driven) kernel.
// Same inputs, same mask, same microkernels.
use numerical_layout::{Array, Dense, Layout};
use tiled_bench::attn_composed::{attention, attention_pattern, output_array};
use tiled_bench::attn_v5::{build_rect_csr, pack_k, pack_q, sparse_attention_v5};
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

fn main() {
    let scale = 1.0 / (D as f32).sqrt();
    let (ns, nw) = (128usize, 2048usize);

    println!("# overhead: hand-rolled v5 vs composed (layout-driven), interleaved");
    for &n in &[8192usize, 16384] {
        let mut sd = 42u64;
        let q: Vec<f32> = (0..n * D).map(|_| rf(&mut sd)).collect();
        let k: Vec<f32> = (0..n * D).map(|_| rf(&mut sd)).collect();
        let v: Vec<f32> = (0..n * D).map(|_| rf(&mut sd)).collect();

        // v5 hand-rolled
        let csr = build_rect_csr(n, ns, nw);
        let qph = pack_q(&q, n, D);
        let kph = pack_k(&k, n, D);
        let mut o5 = vec![0f32; n * D];

        // composed
        let csr2 = build_rect_csr(n, ns, nw);
        let pattern = attention_pattern(csr2);
        let qp = build_q_panel::<QN>(&q, n, D);
        let ks = build_k_store::<KN>(&k, n, D);
        let vs = build_v_store::<KN>(&v, n, D);
        let mut out_arr = output_array(n, D);

        // warmup
        unsafe {
            sparse_attention_v5(&csr, &qph, &kph, &v, &mut o5, n, D, ns, nw, scale);
            attention(&pattern, &qp, &ks, &vs, &mut out_arr, n, D, ns, nw, scale);
        }
        // verify bitwise agreement
        for qi in 0..n {
            for d in 0..D {
                let got = *out_arr.get([d, qi]).unwrap();
                let want = o5[qi * D + d];
                assert!((got - want).abs() < 1e-6, "mismatch at ({qi},{d}): {got} vs {want}");
            }
        }

        let rounds = 4;
        let (mut t5, mut tc) = (0.0f64, 0.0f64);
        for _ in 0..rounds {
            let t = Instant::now();
            unsafe { sparse_attention_v5(&csr, &qph, &kph, &v, &mut o5, n, D, ns, nw, scale); }
            t5 += t.elapsed().as_secs_f64();
            let t = Instant::now();
            unsafe { attention(&pattern, &qp, &ks, &vs, &mut out_arr, n, D, ns, nw, scale); }
            tc += t.elapsed().as_secs_f64();
        }
        std::hint::black_box((&o5, out_arr.as_slice()));
        let r = rounds as f64;
        println!("ctx={n} | v5 {:7.1} ms | composed {:7.1} ms | overhead {:+.1}%",
            t5 / r * 1e3, tc / r * 1e3, (tc / t5 - 1.0) * 100.0);
    }
}
