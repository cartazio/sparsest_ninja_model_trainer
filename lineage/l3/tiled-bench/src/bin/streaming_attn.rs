// Streaming/sink attention via layout algebra: CSR over 8x8 tile blocks,
// online softmax, dense inner tiles. Only live tiles are loaded or computed.
//
// Structure (inside out):
//   innermost: dense d_head-length dot products, AVX2 FMA
//   tile:      8 queries x 8 keys block
//   CSR:       which (query_tile, key_tile) blocks exist under sink+window
//
// The CSR is exactly numerical_layout::Csr over the tile grid; the traversal
// is its address enumeration (row-major over tile rows, offset within row).
// Softmax is the online (max, sumexp) recurrence per query row, so scores
// never materialize beyond one tile row.

use numerical_layout::{Csr, Layout};
use std::time::Instant;

const TILE: usize = 8;

/// Build the sink+window tile CSR: tile-row q_t attends tile-cols that
/// intersect [0, n_sink) ∪ [q_lo - window + 1, q_hi] under causality.
/// Conservative tile-level over-approximation; exact element mask applied
/// inside the tile.
fn build_sink_window_csr(n_ctx: usize, n_sink: usize, n_window: usize) -> Csr {
    let n_tiles = n_ctx / TILE;
    let sink_tiles = n_sink.div_ceil(TILE);
    let mut row_ptr = Vec::with_capacity(n_tiles + 1);
    let mut col_idx = Vec::new();
    row_ptr.push(0u32);
    for qt in 0..n_tiles {
        let q_hi = qt * TILE + TILE - 1; // last query in tile row
        let q_lo = qt * TILE;
        // window start for the EARLIEST query in the tile (widest reach back)
        let w_lo = q_lo.saturating_sub(n_window - 1);
        let w_lo_tile = w_lo / TILE;
        // causal end: key tile containing q_hi
        let k_end_tile = q_hi / TILE;
        // sinks
        for kt in 0..sink_tiles.min(k_end_tile + 1) {
            if kt < w_lo_tile {
                col_idx.push(kt as u32);
            }
        }
        // window tiles
        for kt in w_lo_tile..=k_end_tile {
            col_idx.push(kt as u32);
        }
        row_ptr.push(col_idx.len() as u32);
    }
    Csr::new(n_tiles as u32, n_tiles as u32, row_ptr, col_idx).expect("valid tile CSR")
}

/// Streaming attention over the tile CSR with online softmax.
///
/// q, k: [n_ctx][d_head] row-major.  v: [n_ctx][d_head] row-major.
/// out: [n_ctx][d_head].
///
/// Per query row: running (m, l, acc[d_head]) online-softmax state.
/// Per live tile: compute the 8x8 score block, apply the exact element
/// mask (causal + sink/window), fold into the online state.
fn sparse_attention(
    csr: &Csr,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_ctx: usize,
    d_head: usize,
    n_sink: usize,
    n_window: usize,
    scale: f32,
) {
    let n_tiles = n_ctx / TILE;
    // Online state for the 8 queries of the current tile row.
    let mut m = [f32::NEG_INFINITY; TILE];
    let mut l = [0f32; TILE];
    let mut acc = vec![0f32; TILE * d_head];

    for qt in 0..n_tiles {
        m = [f32::NEG_INFINITY; TILE];
        l = [0f32; TILE];
        acc.iter_mut().for_each(|x| *x = 0.0);

        // Walk this tile-row's live key tiles via the CSR address structure.
        let lo = csr.row_ptr[qt] as usize;
        let hi = csr.row_ptr[qt + 1] as usize;
        for slot in lo..hi {
            let kt = csr.col_idx[slot] as usize;

            // ---- score tile: s[qi][ki] = scale * <q_row, k_row> ----
            // AVX2: for each query row, compute 8 key dots with d_head-axis
            // FMA. K rows are contiguous [d_head]; process 8 floats/step.
            let mut s = [[0f32; TILE]; TILE];
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                    && d_head % 8 == 0
                {
                    unsafe {
                        score_tile_avx2(
                            q, k, &mut s, qt, kt, d_head, scale,
                        );
                    }
                } else {
                    score_tile_scalar(q, k, &mut s, qt, kt, d_head, scale);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            score_tile_scalar(q, k, &mut s, qt, kt, d_head, scale);

            // ---- exact element mask inside the tile ----
            for qi in 0..TILE {
                let qg = qt * TILE + qi;
                let w_lo = qg.saturating_sub(n_window - 1);
                for ki in 0..TILE {
                    let kg = kt * TILE + ki;
                    let keep = kg <= qg && (kg < n_sink || kg >= w_lo);
                    if !keep {
                        s[qi][ki] = f32::NEG_INFINITY;
                    }
                }
            }

            // ---- online softmax fold ----
            for qi in 0..TILE {
                let row_max = s[qi].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                if row_max == f32::NEG_INFINITY {
                    continue; // fully masked tile row segment
                }
                let m_new = m[qi].max(row_max);
                let correction = if m[qi] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (m[qi] - m_new).exp()
                };
                // rescale accumulated state
                if correction != 1.0 {
                    l[qi] *= correction;
                    for d in 0..d_head {
                        acc[qi * d_head + d] *= correction;
                    }
                }
                // fold this tile's contributions
                let mut p = [0f32; TILE];
                let mut p_sum = 0f32;
                for ki in 0..TILE {
                    let e = if s[qi][ki] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (s[qi][ki] - m_new).exp()
                    };
                    p[ki] = e;
                    p_sum += e;
                }
                l[qi] += p_sum;
                #[cfg(target_arch = "x86_64")]
                {
                    if d_head % 8 == 0 && std::arch::is_x86_feature_detected!("avx2") {
                        unsafe {
                            pv_fold_avx2(
                                &p, v, &mut acc[qi * d_head..(qi + 1) * d_head], kt, d_head,
                            );
                        }
                    } else {
                        pv_fold_scalar(&p, v, &mut acc[qi * d_head..(qi + 1) * d_head], kt, d_head);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                pv_fold_scalar(&p, v, &mut acc[qi * d_head..(qi + 1) * d_head], kt, d_head);
                m[qi] = m_new;
            }
        }

        // ---- finalize this query tile row ----
        for qi in 0..TILE {
            let inv_l = if l[qi] > 0.0 { 1.0 / l[qi] } else { 0.0 };
            let o = &mut out[(qt * TILE + qi) * d_head..][..d_head];
            for d in 0..d_head {
                o[d] = acc[qi * d_head + d] * inv_l;
            }
        }
    }
}

/// Dense reference: full n_ctx x n_ctx scores + mask + softmax + PV.
/// The straight port of the ggml op sequence, used as a correctness oracle
/// at small sizes.
fn dense_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_ctx: usize,
    d_head: usize,
    n_sink: usize,
    n_window: usize,
    scale: f32,
) {
    let mut scores = vec![f32::NEG_INFINITY; n_ctx];
    for qi in 0..n_ctx {
        let q_row = &q[qi * d_head..][..d_head];
        let w_lo = qi.saturating_sub(n_window - 1);
        let mut mx = f32::NEG_INFINITY;
        for ki in 0..n_ctx {
            let keep = ki <= qi && (ki < n_sink || ki >= w_lo);
            scores[ki] = if keep {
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

fn score_tile_scalar(
    q: &[f32],
    k: &[f32],
    s: &mut [[f32; TILE]; TILE],
    qt: usize,
    kt: usize,
    d_head: usize,
    scale: f32,
) {
    for qi in 0..TILE {
        let q_row = &q[(qt * TILE + qi) * d_head..][..d_head];
        for ki in 0..TILE {
            let k_row = &k[(kt * TILE + ki) * d_head..][..d_head];
            let mut dot = 0f32;
            for d in 0..d_head {
                dot += q_row[d] * k_row[d];
            }
            s[qi][ki] = dot * scale;
        }
    }
}

/// AVX2 score tile: one query row against all 8 key rows simultaneously.
/// 8 ymm accumulators (one per key), q broadcast-free (q chunk reloaded per
/// key is wasteful) — instead: load q chunk once, FMA against each key's
/// chunk. 8 accumulators + 1 q vector + 1 k vector = fits ymm budget.
///
/// # Safety
/// Requires AVX2+FMA (checked by caller) and `d_head % 8 == 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn score_tile_avx2(
    q: &[f32],
    k: &[f32],
    s: &mut [[f32; TILE]; TILE],
    qt: usize,
    kt: usize,
    d_head: usize,
    scale: f32,
) {
    use std::arch::x86_64::*;
    for qi in 0..TILE {
        let q_base = q.as_ptr().add((qt * TILE + qi) * d_head);
        let mut acc = [_mm256_setzero_ps(); TILE];
        let mut d = 0usize;
        while d < d_head {
            let qv = _mm256_loadu_ps(q_base.add(d));
            for ki in 0..TILE {
                let k_base = k.as_ptr().add((kt * TILE + ki) * d_head + d);
                let kv = _mm256_loadu_ps(k_base);
                acc[ki] = _mm256_fmadd_ps(qv, kv, acc[ki]);
            }
            d += 8;
        }
        for ki in 0..TILE {
            // horizontal sum of acc[ki]
            let hi = _mm256_extractf128_ps(acc[ki], 1);
            let lo = _mm256_castps256_ps128(acc[ki]);
            let sum4 = _mm_add_ps(lo, hi);
            let sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
            let sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 1));
            s[qi][ki] = _mm_cvtss_f32(sum1) * scale;
        }
    }
}

fn pv_fold_scalar(p: &[f32; TILE], v: &[f32], acc: &mut [f32], kt: usize, d_head: usize) {
    for ki in 0..TILE {
        let pv = p[ki];
        if pv == 0.0 {
            continue;
        }
        let v_row = &v[(kt * TILE + ki) * d_head..][..d_head];
        for d in 0..d_head {
            acc[d] += pv * v_row[d];
        }
    }
}

/// AVX2 PV fold: acc[0..d_head] += Σ_ki p[ki] * v_row(ki).
/// Processes d_head in 8-float chunks; p[ki] broadcast, v streamed.
///
/// # Safety
/// Requires AVX2+FMA (checked by caller) and `d_head % 8 == 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pv_fold_avx2(p: &[f32; TILE], v: &[f32], acc: &mut [f32], kt: usize, d_head: usize) {
    use std::arch::x86_64::*;
    let mut d = 0usize;
    while d < d_head {
        let mut a = _mm256_loadu_ps(acc.as_ptr().add(d));
        for ki in 0..TILE {
            let pv = p[ki];
            if pv == 0.0 {
                continue;
            }
            let pb = _mm256_set1_ps(pv);
            let vv = _mm256_loadu_ps(v.as_ptr().add((kt * TILE + ki) * d_head + d));
            a = _mm256_fmadd_ps(pb, vv, a);
        }
        _mm256_storeu_ps(acc.as_mut_ptr().add(d), a);
        d += 8;
    }
}

fn main() {
    let n_sink = 128usize;
    let n_window = 2048usize;
    let d_head = 64usize;
    let scale = 1.0 / (d_head as f32).sqrt();

    // ---- correctness check at small size ----
    {
        let n_ctx = 512;
        let ns = 32;
        let nw = 128;
        let mut s = 7u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let csr = build_sink_window_csr(n_ctx, ns, nw);
        let mut out_sparse = vec![0f32; n_ctx * d_head];
        let mut out_dense = vec![0f32; n_ctx * d_head];
        sparse_attention(&csr, &q, &k, &v, &mut out_sparse, n_ctx, d_head, ns, nw, scale);
        dense_reference(&q, &k, &v, &mut out_dense, n_ctx, d_head, ns, nw, scale);
        let mut worst = 0f32;
        for i in 0..out_sparse.len() {
            let e = (out_sparse[i] - out_dense[i]).abs();
            if e > worst {
                worst = e;
            }
        }
        println!("# correctness vs dense reference at ctx=512: worst abs err {worst:.3e}");
        assert!(worst < 1e-4, "sparse attention diverges from dense oracle");
    }

    println!("# layout-algebra streaming attention: CSR(tiles) + online softmax + dense 8x8 tiles");
    println!("# sink=128 window=2048 d_head=64, per-head, single-thread");

    for &n_ctx in &[8192usize, 16384, 32768] {
        let mut s = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let csr = build_sink_window_csr(n_ctx, n_sink, n_window);
        let mut out = vec![0f32; n_ctx * d_head];

        let live_tiles: usize = csr.col_idx.len();
        let total_tiles = (n_ctx / TILE) * (n_ctx / TILE);

        // warmup
        sparse_attention(&csr, &q, &k, &v, &mut out, n_ctx, d_head, n_sink, n_window, scale);

        let reps = if n_ctx >= 32768 { 3 } else { 5 };
        let t0 = Instant::now();
        for _ in 0..reps {
            sparse_attention(&csr, &q, &k, &v, &mut out, n_ctx, d_head, n_sink, n_window, scale);
        }
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        std::hint::black_box(&out);

        // FLOPs actually computed: 2 ops/elem for QK + 2 for PV over live tiles.
        let flop_computed = 2.0 * 2.0 * (live_tiles as f64) * (TILE * TILE) as f64 * d_head as f64;
        let flop_dense_equiv = 2.0 * 2.0 * (n_ctx as f64) * (n_ctx as f64) * d_head as f64;

        println!(
            "ctx={n_ctx:6} | {:8.1} ms/head | computed {:6.1} GF/s | dense-equivalent {:7.1} GF/s | live tiles {live_tiles}/{total_tiles} ({:.2}%)",
            dt * 1e3,
            flop_computed / dt / 1e9,
            flop_dense_equiv / dt / 1e9,
            100.0 * live_tiles as f64 / total_tiles as f64,
        );
    }
}
