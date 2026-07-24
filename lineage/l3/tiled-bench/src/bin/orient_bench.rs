// Isolate the value of each Nest orientation choice in the attention
// score+fold kernel. Same logical computation, same tile sizes, same
// sink+window pattern; only the tile-interior storage orientation of one
// operand changes per arm.
//
//   K arm:  Row⊗Tile(Row)  vs  Row⊗Tile(Col)   [v2 uses Col]
//   V arm:  Row⊗Tile(Row)  vs  Row⊗Tile(Col)   [v2 uses Row]
//
// Kernel per arm is the natural best-effort for that layout — the point is
// the cost of the layout, expressed through the traversal it forces:
//   K Row (untransposed): dot-product form, horizontal sums (the v1 score path)
//   K Col (kT slabs):     broadcast-FMA GEMM form (the v2 score path)
//   V Row:                p-broadcast, v-row streamed (v2 PV path)
//   V Col (vT slabs):     per-d gather across keys -> requires transposed fold
//
// Everything else held fixed: sink+window 128/2048, d_head=64, online
// softmax, full/boundary tile split, vectorized exp, single thread.

use tiled_bench::attn_v2::{build_sink_window_csr, tile_full, transpose_k, TILE};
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

// ---- score-tile variants -------------------------------------------------

/// K in Row⊗Tile(Row): dot-product form with horizontal sums (v1 path).
#[target_feature(enable = "avx2,fma")]
unsafe fn score_k_rowrow(
    q: &[f32], k: &[f32], s: &mut [[f32; TILE]; TILE],
    qt: usize, kt: usize, d_head: usize, scale: f32,
) {
    use std::arch::x86_64::*;
    for qi in 0..TILE {
        let q_base = q.as_ptr().add((qt * TILE + qi) * d_head);
        let mut acc = [_mm256_setzero_ps(); TILE];
        let mut d = 0usize;
        while d < d_head {
            let qv = _mm256_loadu_ps(q_base.add(d));
            for ki in 0..TILE {
                let kv = _mm256_loadu_ps(k.as_ptr().add((kt * TILE + ki) * d_head + d));
                acc[ki] = _mm256_fmadd_ps(qv, kv, acc[ki]);
            }
            d += 8;
        }
        for ki in 0..TILE {
            let hi = _mm256_extractf128_ps(acc[ki], 1);
            let lo = _mm256_castps256_ps128(acc[ki]);
            let sum4 = _mm_add_ps(lo, hi);
            let sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
            let sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 1));
            s[qi][ki] = _mm_cvtss_f32(sum1) * scale;
        }
    }
}

/// K in Row⊗Tile(Col): broadcast-FMA GEMM form (v2 path).
#[target_feature(enable = "avx2,fma")]
unsafe fn score_k_rowcol(
    q: &[f32], kt_slabs: &[f32], s: &mut [[f32; TILE]; TILE],
    qt: usize, kt: usize, d_head: usize, scale: f32,
) {
    use std::arch::x86_64::*;
    let slab = kt_slabs.as_ptr().add(kt * TILE * d_head);
    let mut acc_v = [_mm256_setzero_ps(); TILE];
    for d in 0..d_head {
        let kv = _mm256_loadu_ps(slab.add(d * TILE));
        for qi in 0..TILE {
            let qb = _mm256_broadcast_ss(&*q.as_ptr().add((qt * TILE + qi) * d_head + d));
            acc_v[qi] = _mm256_fmadd_ps(qb, kv, acc_v[qi]);
        }
    }
    let scale_v = _mm256_set1_ps(scale);
    for qi in 0..TILE {
        _mm256_storeu_ps(s[qi].as_mut_ptr(), _mm256_mul_ps(acc_v[qi], scale_v));
    }
}

// ---- PV-fold variants ----------------------------------------------------

/// V in Row⊗Tile(Row): p broadcast, v row streamed (v2 path).
#[target_feature(enable = "avx2,fma")]
unsafe fn pv_v_rowrow(
    p: &[[f32; TILE]; TILE], v: &[f32], acc: &mut [f32],
    kt: usize, d_head: usize,
) {
    use std::arch::x86_64::*;
    for qi in 0..TILE {
        let a = acc.as_mut_ptr().add(qi * d_head);
        let mut d = 0usize;
        while d < d_head {
            let mut av = _mm256_loadu_ps(a.add(d));
            for ki in 0..TILE {
                let pb = _mm256_set1_ps(p[qi][ki]);
                let vv = _mm256_loadu_ps(v.as_ptr().add((kt * TILE + ki) * d_head + d));
                av = _mm256_fmadd_ps(pb, vv, av);
            }
            _mm256_storeu_ps(a.add(d), av);
            d += 8;
        }
    }
}

/// V in Row⊗Tile(Col): vT slab is [d_head][TILE]. The natural traversal is
/// per-d: load the 8 keys' d-th components as one vector, multiply by the
/// p-row vector, horizontal-sum into acc[d]. Dot-product form returns —
/// this is the orientation mismatch made visible.
#[target_feature(enable = "avx2,fma")]
unsafe fn pv_v_rowcol(
    p: &[[f32; TILE]; TILE], vt_slabs: &[f32], acc: &mut [f32],
    kt: usize, d_head: usize,
) {
    use std::arch::x86_64::*;
    let slab = vt_slabs.as_ptr().add(kt * TILE * d_head);
    for qi in 0..TILE {
        let pv = _mm256_loadu_ps(p[qi].as_ptr());
        let a = acc.as_mut_ptr().add(qi * d_head);
        for d in 0..d_head {
            let vv = _mm256_loadu_ps(slab.add(d * TILE));
            let prod = _mm256_mul_ps(pv, vv);
            // horizontal sum
            let hi = _mm256_extractf128_ps(prod, 1);
            let lo = _mm256_castps256_ps128(prod);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            *a.add(d) += _mm_cvtss_f32(s1);
        }
    }
}

// ---- harness: full attention with pluggable score / pv arms -------------

#[derive(Clone, Copy, Debug)]
enum KArm { RowRow, RowCol }
#[derive(Clone, Copy, Debug)]
enum VArm { RowRow, RowCol }

#[target_feature(enable = "avx2,fma")]
unsafe fn attention_arm(
    csr: &numerical_layout::Csr,
    q: &[f32], k: &[f32], kt_slabs: &[f32], v: &[f32], vt_slabs: &[f32],
    out: &mut [f32],
    n_ctx: usize, d_head: usize, n_sink: usize, n_window: usize, scale: f32,
    k_arm: KArm, v_arm: VArm,
) {
    use std::arch::x86_64::*;
    use tiled_bench::attn_v2::keep;
    let n_tiles = n_ctx / TILE;
    let mut acc = vec![0f32; TILE * d_head];
    let mut m = [f32::NEG_INFINITY; TILE];
    let mut l = [0f32; TILE];
    let mut s = [[0f32; TILE]; TILE];
    let mut p = [[0f32; TILE]; TILE];

    for qt in 0..n_tiles {
        m = [f32::NEG_INFINITY; TILE];
        l = [0f32; TILE];
        acc.iter_mut().for_each(|x| *x = 0.0);
        let lo = csr.row_ptr[qt] as usize;
        let hi = csr.row_ptr[qt + 1] as usize;
        for slot in lo..hi {
            let kt = csr.col_idx[slot] as usize;
            match k_arm {
                KArm::RowRow => score_k_rowrow(q, k, &mut s, qt, kt, d_head, scale),
                KArm::RowCol => score_k_rowcol(q, kt_slabs, &mut s, qt, kt, d_head, scale),
            }
            let full = tile_full(qt, kt, n_sink, n_window);
            if !full {
                for qi in 0..TILE {
                    let qg = qt * TILE + qi;
                    for ki in 0..TILE {
                        if !keep(qg, kt * TILE + ki, n_sink, n_window) {
                            s[qi][ki] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            // softmax fold (scalar-exp boundary handling folded in; full
            // tiles could use the vector path but keep the fold identical
            // across arms so ONLY the score/pv layout varies)
            for qi in 0..TILE {
                let row_max = s[qi].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                if row_max == f32::NEG_INFINITY {
                    p[qi] = [0.0; TILE];
                    continue;
                }
                let m_new = if m[qi] > row_max { m[qi] } else { row_max };
                let correction = if m[qi] == f32::NEG_INFINITY { 0.0 } else { (m[qi] - m_new).exp() };
                if correction != 1.0 {
                    l[qi] *= correction;
                    for d in 0..d_head {
                        acc[qi * d_head + d] *= correction;
                    }
                }
                let mut p_sum = 0f32;
                for ki in 0..TILE {
                    let e = if s[qi][ki] == f32::NEG_INFINITY { 0.0 } else { (s[qi][ki] - m_new).exp() };
                    p[qi][ki] = e;
                    p_sum += e;
                }
                l[qi] += p_sum;
                m[qi] = m_new;
            }
            match v_arm {
                VArm::RowRow => pv_v_rowrow(&p, v, &mut acc, kt, d_head),
                VArm::RowCol => pv_v_rowcol(&p, vt_slabs, &mut acc, kt, d_head),
            }
        }
        for qi in 0..TILE {
            let inv_l = if l[qi] > 0.0 { 1.0 / l[qi] } else { 0.0 };
            let o = &mut out[(qt * TILE + qi) * d_head..][..d_head];
            for d in 0..d_head {
                o[d] = acc[qi * d_head + d] * inv_l;
            }
        }
    }
}

fn main() {
    assert!(std::arch::is_x86_feature_detected!("avx2"));
    let d_head = 64usize;
    let n_sink = 128usize;
    let n_window = 2048usize;
    let scale = 1.0 / (d_head as f32).sqrt();

    println!("# Nest orientation 2x2 for attention operands, sink=128 win=2048 dhead=64, 1 thread");
    println!("# K: Row⊗Tile(Row) = dot+hsum | Row⊗Tile(Col) = broadcast-FMA");
    println!("# V: Row⊗Tile(Row) = p-bcast/v-stream | Row⊗Tile(Col) = dot+hsum returns");

    for &n_ctx in &[16384usize] {
        let mut sd = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut sd)).collect();
        let csr = build_sink_window_csr(n_ctx, n_sink, n_window);
        let kt_slabs = transpose_k(&k, n_ctx, d_head);
        let vt_slabs = transpose_k(&v, n_ctx, d_head); // same slab shape
        let mut out = vec![0f32; n_ctx * d_head];
        let mut reference: Option<Vec<f32>> = None;

        for (k_arm, v_arm) in [
            (KArm::RowRow, VArm::RowRow),
            (KArm::RowRow, VArm::RowCol),
            (KArm::RowCol, VArm::RowRow),
            (KArm::RowCol, VArm::RowCol),
        ] {
            unsafe {
                attention_arm(
                    &csr, &q, &k, &kt_slabs, &v, &vt_slabs, &mut out,
                    n_ctx, d_head, n_sink, n_window, scale, k_arm, v_arm,
                );
            }
            match &reference {
                None => reference = Some(out.clone()),
                Some(r) => {
                    let worst = out.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(worst < 1e-4, "arm {k_arm:?}/{v_arm:?} diverges: {worst:e}");
                }
            }
            let reps = 4;
            let t0 = Instant::now();
            for _ in 0..reps {
                unsafe {
                    attention_arm(
                        &csr, &q, &k, &kt_slabs, &v, &vt_slabs, &mut out,
                        n_ctx, d_head, n_sink, n_window, scale, k_arm, v_arm,
                    );
                }
            }
            let dt = t0.elapsed().as_secs_f64() / reps as f64;
            std::hint::black_box(&out);
            println!("ctx={n_ctx} | K={k_arm:?} V={v_arm:?} | {:7.1} ms/head", dt * 1e3);
        }
    }
}
