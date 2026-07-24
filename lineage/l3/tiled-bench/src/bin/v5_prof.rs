// v5 phase profile (rdtsc): in-situ cycle share of score / fold / pv, plus
// isolated hot-loop ceilings for each phase on L1-resident data.
// PMU counters unavailable in this container; rdtsc is.

use tiled_bench::attn_v5::{
    build_rect_csr, pack_k, pack_q, rect_tile_full, MR, NR,
};
use numerical_layout::Csr;
use std::arch::x86_64::*;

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

#[inline(always)]
unsafe fn rdtsc() -> u64 { _rdtsc() }

// exp copied from attn_v5 (private there)
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps(x: __m256) -> __m256 {
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let c1 = _mm256_set1_ps(0.693_359_4);
    let c2 = _mm256_set1_ps(-2.121_944_4e-4);
    let p0 = _mm256_set1_ps(1.987_569_1e-4);
    let p1 = _mm256_set1_ps(1.398_199_9e-3);
    let p2 = _mm256_set1_ps(8.333_452e-3);
    let p3 = _mm256_set1_ps(4.166_579_6e-2);
    let p4 = _mm256_set1_ps(1.666_666_6e-1);
    let p5 = _mm256_set1_ps(5e-1);
    let one = _mm256_set1_ps(1.0);
    let x = _mm256_min_ps(x, _mm256_set1_ps(88.376_26));
    let x = _mm256_max_ps(x, _mm256_set1_ps(-87.336_54));
    let fx = _mm256_floor_ps(_mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5)));
    let x = _mm256_fnmadd_ps(fx, c1, x);
    let x = _mm256_fnmadd_ps(fx, c2, x);
    let z = _mm256_mul_ps(x, x);
    let mut y = p0;
    y = _mm256_fmadd_ps(y, x, p1);
    y = _mm256_fmadd_ps(y, x, p2);
    y = _mm256_fmadd_ps(y, x, p3);
    y = _mm256_fmadd_ps(y, x, p4);
    y = _mm256_fmadd_ps(y, x, p5);
    y = _mm256_fmadd_ps(y, z, _mm256_add_ps(x, one));
    let n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
    _mm256_mul_ps(y, _mm256_castsi256_ps(n))
}

/// Instrumented v5: same structure, rdtsc around each phase.
#[target_feature(enable = "avx2,fma")]
unsafe fn v5_prof(
    csr: &Csr, q_packed: &[f32], k_packed: &[f32], v: &[f32], out: &mut [f32],
    n_ctx: usize, d_head: usize, n_sink: usize, n_window: usize, scale: f32,
) -> (u64, u64, u64, u64, usize, usize) {
    use tiled_bench::attn_v5::keep;
    let q_strips = n_ctx.div_ceil(MR);
    let d_panels = d_head / NR;
    let (mut t_score, mut t_fold, mut t_pv, mut t_other) = (0u64, 0u64, 0u64, 0u64);
    let (mut n_full, mut n_bound) = (0usize, 0usize);

    let mut m = [f32::NEG_INFINITY; MR];
    let mut l = [0f32; MR];
    let mut acc = vec![0f32; MR * d_head];
    let mut s = [[0f32; NR]; MR];
    let mut p = [[0f32; NR]; MR];
    let t_all0 = rdtsc();

    for qs in 0..q_strips {
        let rows_here = (n_ctx - qs * MR).min(MR);
        m = [f32::NEG_INFINITY; MR];
        l = [0f32; MR];
        acc.iter_mut().for_each(|x| *x = 0.0);
        let sliver = q_packed.as_ptr().add(qs * d_head * MR);
        let lo = csr.row_ptr[qs] as usize;
        let hi = csr.row_ptr[qs + 1] as usize;
        for slot in lo..hi {
            let kt = csr.col_idx[slot] as usize;
            let slab = k_packed.as_ptr().add(kt * d_head * NR);

            let t0 = rdtsc();
            let mut av = [[_mm256_setzero_ps(); 2]; MR];
            for d in 0..d_head {
                let b0 = _mm256_loadu_ps(slab.add(d * NR));
                let b1 = _mm256_loadu_ps(slab.add(d * NR + 8));
                let ap = sliver.add(d * MR);
                for r in 0..MR {
                    let qb = _mm256_broadcast_ss(&*ap.add(r));
                    av[r][0] = _mm256_fmadd_ps(qb, b0, av[r][0]);
                    av[r][1] = _mm256_fmadd_ps(qb, b1, av[r][1]);
                }
            }
            let svv = _mm256_set1_ps(scale);
            for r in 0..MR {
                _mm256_storeu_ps(s[r].as_mut_ptr(), _mm256_mul_ps(av[r][0], svv));
                _mm256_storeu_ps(s[r].as_mut_ptr().add(8), _mm256_mul_ps(av[r][1], svv));
            }
            let t1 = rdtsc();
            t_score += t1 - t0;

            let full = rect_tile_full(qs, kt, n_ctx, n_sink, n_window);
            if full { n_full += 1 } else { n_bound += 1 }
            if !full {
                for r in 0..rows_here {
                    let qg = qs * MR + r;
                    for c in 0..NR {
                        if !keep(qg, kt * NR + c, n_sink, n_window) {
                            s[r][c] = f32::NEG_INFINITY;
                        }
                    }
                }
                for r in rows_here..MR {
                    s[r] = [f32::NEG_INFINITY; NR];
                }
            }

            let t2 = rdtsc();
            for r in 0..rows_here {
                let s0 = _mm256_loadu_ps(s[r].as_ptr());
                let s1 = _mm256_loadu_ps(s[r].as_ptr().add(8));
                let mx8 = _mm256_max_ps(s0, s1);
                let u1 = _mm256_max_ps(mx8, _mm256_permute2f128_ps(mx8, mx8, 1));
                let u2 = _mm256_max_ps(u1, _mm256_shuffle_ps(u1, u1, 0b01001110));
                let u3 = _mm256_max_ps(u2, _mm256_shuffle_ps(u2, u2, 0b10110001));
                let row_max = _mm_cvtss_f32(_mm256_castps256_ps128(u3));
                if row_max == f32::NEG_INFINITY { p[r] = [0.0; NR]; continue; }
                let m_new = if m[r] > row_max { m[r] } else { row_max };
                let corr = if m[r] == f32::NEG_INFINITY { 0.0 } else { (m[r] - m_new).exp() };
                if corr != 1.0 {
                    l[r] *= corr;
                    let cb = _mm256_set1_ps(corr);
                    let a = acc.as_mut_ptr().add(r * d_head);
                    let mut d = 0usize;
                    while d < d_head {
                        let x = _mm256_loadu_ps(a.add(d));
                        _mm256_storeu_ps(a.add(d), _mm256_mul_ps(x, cb));
                        d += 8;
                    }
                }
                let mb = _mm256_set1_ps(m_new);
                let p0 = exp_ps(_mm256_sub_ps(s0, mb));
                let p1v = exp_ps(_mm256_sub_ps(s1, mb));
                _mm256_storeu_ps(p[r].as_mut_ptr(), p0);
                _mm256_storeu_ps(p[r].as_mut_ptr().add(8), p1v);
                let q8 = _mm256_add_ps(p0, p1v);
                let w1 = _mm256_add_ps(q8, _mm256_permute2f128_ps(q8, q8, 1));
                let w2 = _mm256_add_ps(w1, _mm256_shuffle_ps(w1, w1, 0b01001110));
                let w3 = _mm256_add_ps(w2, _mm256_shuffle_ps(w2, w2, 0b10110001));
                l[r] += _mm_cvtss_f32(_mm256_castps256_ps128(w3));
                m[r] = m_new;
            }
            let t3 = rdtsc();
            t_fold += t3 - t2;

            for dp in 0..d_panels {
                let d0 = dp * NR;
                let ap = acc.as_mut_ptr();
                let mut c: [[__m256; 2]; MR] = [[_mm256_setzero_ps(); 2]; MR];
                for r in 0..MR {
                    c[r][0] = _mm256_loadu_ps(ap.add(r * d_head + d0));
                    c[r][1] = _mm256_loadu_ps(ap.add(r * d_head + d0 + 8));
                }
                for col in 0..NR {
                    let vrow = v.as_ptr().add((kt * NR + col) * d_head + d0);
                    let b0 = _mm256_loadu_ps(vrow);
                    let b1 = _mm256_loadu_ps(vrow.add(8));
                    for r in 0..MR {
                        let pb = _mm256_broadcast_ss(&*p[r].as_ptr().add(col));
                        c[r][0] = _mm256_fmadd_ps(pb, b0, c[r][0]);
                        c[r][1] = _mm256_fmadd_ps(pb, b1, c[r][1]);
                    }
                }
                for r in 0..MR {
                    _mm256_storeu_ps(ap.add(r * d_head + d0), c[r][0]);
                    _mm256_storeu_ps(ap.add(r * d_head + d0 + 8), c[r][1]);
                }
            }
            let t4 = rdtsc();
            t_pv += t4 - t3;
        }
        for r in 0..rows_here {
            let inv = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
            let o = &mut out[(qs * MR + r) * d_head..][..d_head];
            for d in 0..d_head { o[d] = acc[r * d_head + d] * inv; }
        }
    }
    let total = rdtsc() - t_all0;
    t_other = total.saturating_sub(t_score + t_fold + t_pv);
    (t_score, t_fold, t_pv, t_other, n_full, n_bound)
}

/// Isolated ceilings: run each phase's inner loop on ONE L1-hot tile many times.
#[target_feature(enable = "avx2,fma")]
unsafe fn ceilings(d_head: usize) {
    let reps = 200_000usize;
    let slab = vec![0.5f32; d_head * NR];
    let sliver = vec![0.25f32; d_head * MR];
    let vtile = vec![0.75f32; NR * d_head];
    let mut s = [[0f32; NR]; MR];
    let mut p = [[0.1f32; NR]; MR];
    let mut acc = vec![0f32; MR * d_head];

    // score ceiling
    let t0 = rdtsc();
    for _ in 0..reps {
        let mut av = [[_mm256_setzero_ps(); 2]; MR];
        for d in 0..d_head {
            let b0 = _mm256_loadu_ps(slab.as_ptr().add(d * NR));
            let b1 = _mm256_loadu_ps(slab.as_ptr().add(d * NR + 8));
            let ap = sliver.as_ptr().add(d * MR);
            for r in 0..MR {
                let qb = _mm256_broadcast_ss(&*ap.add(r));
                av[r][0] = _mm256_fmadd_ps(qb, b0, av[r][0]);
                av[r][1] = _mm256_fmadd_ps(qb, b1, av[r][1]);
            }
        }
        for r in 0..MR {
            _mm256_storeu_ps(s[r].as_mut_ptr(), av[r][0]);
            _mm256_storeu_ps(s[r].as_mut_ptr().add(8), av[r][1]);
        }
    }
    let c_score = (rdtsc() - t0) as f64 / reps as f64;

    // pv ceiling (one d-panel x NR keys x MR rows, x d_panels)
    let d_panels = d_head / NR;
    let t0 = rdtsc();
    for _ in 0..reps {
        for dp in 0..d_panels {
            let d0 = dp * NR;
            let ap = acc.as_mut_ptr();
            let mut c: [[__m256; 2]; MR] = [[_mm256_setzero_ps(); 2]; MR];
            for r in 0..MR {
                c[r][0] = _mm256_loadu_ps(ap.add(r * d_head + d0));
                c[r][1] = _mm256_loadu_ps(ap.add(r * d_head + d0 + 8));
            }
            for col in 0..NR {
                let vrow = vtile.as_ptr().add(col * d_head + d0);
                let b0 = _mm256_loadu_ps(vrow);
                let b1 = _mm256_loadu_ps(vrow.add(8));
                for r in 0..MR {
                    let pb = _mm256_broadcast_ss(&*p[r].as_ptr().add(col));
                    c[r][0] = _mm256_fmadd_ps(pb, b0, c[r][0]);
                    c[r][1] = _mm256_fmadd_ps(pb, b1, c[r][1]);
                }
            }
            for r in 0..MR {
                _mm256_storeu_ps(ap.add(r * d_head + d0), c[r][0]);
                _mm256_storeu_ps(ap.add(r * d_head + d0 + 8), c[r][1]);
            }
        }
    }
    let c_pv = (rdtsc() - t0) as f64 / reps as f64;

    // fold ceiling (6 rows, no masking, warm state)
    let mut m = [0.5f32; MR];
    let mut l = [1.0f32; MR];
    for r in 0..MR { for cc in 0..NR { s[r][cc] = 0.3 + 0.01 * (r * NR + cc) as f32; } }
    let t0 = rdtsc();
    for _ in 0..reps {
        for r in 0..MR {
            let s0 = _mm256_loadu_ps(s[r].as_ptr());
            let s1 = _mm256_loadu_ps(s[r].as_ptr().add(8));
            let mx8 = _mm256_max_ps(s0, s1);
            let u1 = _mm256_max_ps(mx8, _mm256_permute2f128_ps(mx8, mx8, 1));
            let u2 = _mm256_max_ps(u1, _mm256_shuffle_ps(u1, u1, 0b01001110));
            let u3 = _mm256_max_ps(u2, _mm256_shuffle_ps(u2, u2, 0b10110001));
            let row_max = _mm_cvtss_f32(_mm256_castps256_ps128(u3));
            let m_new = if m[r] > row_max { m[r] } else { row_max };
            let corr = (m[r] - m_new).exp();
            l[r] *= corr;
            let mb = _mm256_set1_ps(m_new);
            let p0 = exp_ps(_mm256_sub_ps(s0, mb));
            let p1v = exp_ps(_mm256_sub_ps(s1, mb));
            _mm256_storeu_ps(p[r].as_mut_ptr(), p0);
            _mm256_storeu_ps(p[r].as_mut_ptr().add(8), p1v);
            let q8 = _mm256_add_ps(p0, p1v);
            let w1 = _mm256_add_ps(q8, _mm256_permute2f128_ps(q8, q8, 1));
            let w2 = _mm256_add_ps(w1, _mm256_shuffle_ps(w1, w1, 0b01001110));
            let w3 = _mm256_add_ps(w2, _mm256_shuffle_ps(w2, w2, 0b10110001));
            l[r] += _mm_cvtss_f32(_mm256_castps256_ps128(w3));
            m[r] = m_new;
        }
    }
    let c_fold = (rdtsc() - t0) as f64 / reps as f64;
    std::hint::black_box((&s, &p, &acc, &m, &l));

    let flops_score = (2 * MR * NR * d_head) as f64;
    let flops_pv = (2 * MR * NR * d_head) as f64;
    println!("# isolated L1-hot ceilings (cycles/tile, flops/cycle):");
    println!("  score: {c_score:7.0} cyc  ({:.1} flops/cyc)", flops_score / c_score);
    println!("  pv:    {c_pv:7.0} cyc  ({:.1} flops/cyc)", flops_pv / c_pv);
    println!("  fold:  {c_fold:7.0} cyc");
}

fn main() {
    assert!(std::arch::is_x86_feature_detected!("avx2"));
    let d_head = 64usize;
    let n_sink = 128usize;
    let n_window = 2048usize;
    let scale = 1.0 / (d_head as f32).sqrt();
    let n_ctx = 16384usize;

    unsafe { ceilings(d_head) };

    let mut sd = 42u64;
    let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
    let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
    let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
    let csr = build_rect_csr(n_ctx, n_sink, n_window);
    let qp = pack_q(&q, n_ctx, d_head);
    let kp = pack_k(&k, n_ctx, d_head);
    let mut out = vec![0f32; n_ctx * d_head];

    // warm
    unsafe { v5_prof(&csr, &qp, &kp, &v, &mut out, n_ctx, d_head, n_sink, n_window, scale); }
    let (ts, tf, tp, to, nf, nb) =
        unsafe { v5_prof(&csr, &qp, &kp, &v, &mut out, n_ctx, d_head, n_sink, n_window, scale) };
    std::hint::black_box(&out);
    let tiles = (nf + nb) as f64;
    let tot = (ts + tf + tp + to) as f64;
    println!("# in-situ phase profile at ctx=16K (tiles: {nf} full, {nb} boundary):");
    println!("  score: {:5.1}%  ({:.0} cyc/tile)", ts as f64 / tot * 100.0, ts as f64 / tiles);
    println!("  fold:  {:5.1}%  ({:.0} cyc/tile)", tf as f64 / tot * 100.0, tf as f64 / tiles);
    println!("  pv:    {:5.1}%  ({:.0} cyc/tile)", tp as f64 / tot * 100.0, tp as f64 / tiles);
    println!("  other: {:5.1}%  (incl. masking, state, loop machinery)", to as f64 / tot * 100.0);
}
