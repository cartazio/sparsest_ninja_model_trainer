// Fast streaming-attention kernel, v2. Shared by benches and bins.
//
// Deltas from v1 (the "make it not shit" pass):
//   1. K is pre-transposed once per head into per-tile [d_head][TILE] slabs.
//      The score tile is then a GEMM microkernel: 8 ymm accumulators (one
//      per query row, each holding that row's 8 key scores), inner loop over
//      d does 1 kT vector load + 8 q broadcasts + 8 FMAs. No horizontal sums.
//   2. Tiles are classified analytically as FULL (all 64 elements live) or
//      BOUNDARY (intersects causal diagonal / window edge / sink edge).
//      FULL tiles take a branch-free path: no masking, no -inf handling,
//      no p==0 checks.
//   3. exp() is vectorized: 8-wide AVX2 Cephes-style expf. Scalar libm exp
//      only on the boundary path.
//
// Correctness contract: identical results to the v1 kernel up to fp
// reassociation + the vector exp approximation (validated <= 1e-4 vs the
// dense oracle; observed ~1e-6).

pub const TILE: usize = 8;

use numerical_layout::Csr;

#[inline]
pub fn keep(qi: usize, ki: usize, n_sink: usize, n_window: usize) -> bool {
    ki <= qi && (ki < n_sink || ki >= qi.saturating_sub(n_window - 1))
}

/// Sink+window tile CSR (over-approximate at tile level; exact element mask
/// applied on boundary tiles only).
pub fn build_sink_window_csr(n_ctx: usize, n_sink: usize, n_window: usize) -> Csr {
    let n_tiles = n_ctx / TILE;
    let sink_tiles = n_sink.div_ceil(TILE);
    let mut row_ptr = Vec::with_capacity(n_tiles + 1);
    let mut col_idx = Vec::new();
    row_ptr.push(0u32);
    for qt in 0..n_tiles {
        let q_hi = qt * TILE + TILE - 1;
        let q_lo = qt * TILE;
        let w_lo = q_lo.saturating_sub(n_window - 1);
        let w_lo_tile = w_lo / TILE;
        let k_end_tile = q_hi / TILE;
        for kt in 0..sink_tiles.min(k_end_tile + 1) {
            if kt < w_lo_tile {
                col_idx.push(kt as u32);
            }
        }
        for kt in w_lo_tile..=k_end_tile {
            col_idx.push(kt as u32);
        }
        row_ptr.push(col_idx.len() as u32);
    }
    Csr::new(n_tiles as u32, n_tiles as u32, row_ptr, col_idx).expect("valid tile CSR")
}

/// Is tile (qt, kt) fully live? True iff every (qg, kg) in the 8x8 block
/// satisfies keep(). Analytic: worst query row is qg = qt*8 (earliest —
/// tightest window), worst key is kg = kt*8+7 (latest — causality).
#[inline]
pub fn tile_full(qt: usize, kt: usize, n_sink: usize, n_window: usize) -> bool {
    let q_min = qt * TILE;
    let k_max = kt * TILE + TILE - 1;
    // causal for ALL pairs: latest key <= earliest query
    if k_max > q_min {
        return false;
    }
    // fully inside sinks?
    if k_max < n_sink {
        return true;
    }
    // Window containment must hold for EVERY query row; the binding
    // constraint is the LATEST query (largest window lower bound). The
    // earlier q_min form was correct only when the band edge could never
    // be tile-aligned (an artifact of TILE=8 with window 2048).
    let q_max = qt * TILE + TILE - 1;
    let w_lo_of_qmax = q_max.saturating_sub(n_window - 1);
    kt * TILE >= w_lo_of_qmax
}

/// Pre-transpose K into per-tile column-major slabs:
/// kt_slab[kt] is [d_head][TILE]: element (d, ki) = K[kt*TILE + ki][d].
/// One pass over K, done once per head outside the hot loop.
pub fn transpose_k(k: &[f32], n_ctx: usize, d_head: usize) -> Vec<f32> {
    let n_tiles = n_ctx / TILE;
    let mut kt_slabs = vec![0f32; n_ctx * d_head];
    for kt in 0..n_tiles {
        let slab = &mut kt_slabs[kt * TILE * d_head..(kt + 1) * TILE * d_head];
        for ki in 0..TILE {
            let row = &k[(kt * TILE + ki) * d_head..][..d_head];
            for d in 0..d_head {
                slab[d * TILE + ki] = row[d];
            }
        }
    }
    kt_slabs
}

// ---- AVX2 vectorized exp (Cephes-style) ----------------------------------

#[cfg(target_arch = "x86_64")]
mod vexp {
    use std::arch::x86_64::*;

    /// 8-wide expf, Cephes polynomial. Max rel err ~2e-7 over |x| < 88.
    /// Inputs below -87.3 flush to 0 (sufficient: our args are <= 0).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_ps(x: __m256) -> __m256 {
        let exp_hi = _mm256_set1_ps(88.376_26);
        let exp_lo = _mm256_set1_ps(-87.336_54);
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

        let x = _mm256_min_ps(x, exp_hi);
        let x = _mm256_max_ps(x, exp_lo);

        // n = round(x * log2(e))
        let fx = _mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5));
        let fx = _mm256_floor_ps(fx);

        // x -= n * ln2 (two-part for accuracy)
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

        // 2^n
        let n = _mm256_cvtps_epi32(fx);
        let n = _mm256_add_epi32(n, _mm256_set1_epi32(0x7f));
        let n = _mm256_slli_epi32(n, 23);
        let pow2n = _mm256_castsi256_ps(n);

        _mm256_mul_ps(y, pow2n)
    }
}

// ---- the kernel ----------------------------------------------------------

/// Streaming attention v2. `kt_slabs` from `transpose_k`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sparse_attention_v2(
    csr: &Csr,
    q: &[f32],
    kt_slabs: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_ctx: usize,
    d_head: usize,
    n_sink: usize,
    n_window: usize,
    scale: f32,
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(d_head % 8, 0);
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

            // ---- score tile: GEMM microkernel, no horizontal sums ----
            // acc_row[qi] : 8 scores of query row qi against keys kt*8..kt*8+8
            let slab = kt_slabs.as_ptr().add(kt * TILE * d_head);
            let mut acc_v = [_mm256_setzero_ps(); TILE];
            for d in 0..d_head {
                let kv = _mm256_loadu_ps(slab.add(d * TILE)); // kT[d][0..8]
                // 8 broadcasts + 8 FMAs
                for qi in 0..TILE {
                    let qb = _mm256_broadcast_ss(&*q.as_ptr().add((qt * TILE + qi) * d_head + d));
                    acc_v[qi] = _mm256_fmadd_ps(qb, kv, acc_v[qi]);
                }
            }
            let scale_v = _mm256_set1_ps(scale);
            for qi in 0..TILE {
                _mm256_storeu_ps(s[qi].as_mut_ptr(), _mm256_mul_ps(acc_v[qi], scale_v));
            }

            let full = tile_full(qt, kt, n_sink, n_window);

            if full {
                // ---- branch-free fold: all 64 elements live ----
                for qi in 0..TILE {
                    let sv = _mm256_loadu_ps(s[qi].as_ptr());
                    // row max: 3-step reduce
                    let t1 = _mm256_max_ps(sv, _mm256_permute2f128_ps(sv, sv, 1));
                    let t2 = _mm256_max_ps(t1, _mm256_shuffle_ps(t1, t1, 0b01001110));
                    let t3 = _mm256_max_ps(t2, _mm256_shuffle_ps(t2, t2, 0b10110001));
                    let row_max = _mm_cvtss_f32(_mm256_castps256_ps128(t3));

                    let m_new = if m[qi] > row_max { m[qi] } else { row_max };
                    let correction = if m[qi] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (m[qi] - m_new).exp()
                    };
                    if correction != 1.0 {
                        l[qi] *= correction;
                        let cb = _mm256_set1_ps(correction);
                        let a = acc.as_mut_ptr().add(qi * d_head);
                        let mut d = 0usize;
                        while d < d_head {
                            let av = _mm256_loadu_ps(a.add(d));
                            _mm256_storeu_ps(a.add(d), _mm256_mul_ps(av, cb));
                            d += 8;
                        }
                    }
                    // p = exp(s - m_new), vectorized
                    let mb = _mm256_set1_ps(m_new);
                    let pv = vexp::exp_ps(_mm256_sub_ps(sv, mb));
                    _mm256_storeu_ps(p[qi].as_mut_ptr(), pv);
                    // sum of pv
                    let u1 = _mm256_add_ps(pv, _mm256_permute2f128_ps(pv, pv, 1));
                    let u2 = _mm256_add_ps(u1, _mm256_shuffle_ps(u1, u1, 0b01001110));
                    let u3 = _mm256_add_ps(u2, _mm256_shuffle_ps(u2, u2, 0b10110001));
                    l[qi] += _mm_cvtss_f32(_mm256_castps256_ps128(u3));
                    m[qi] = m_new;
                }
                // ---- PV fold, no zero checks ----
                for qi in 0..TILE {
                    let a = acc.as_mut_ptr().add(qi * d_head);
                    let mut d = 0usize;
                    while d < d_head {
                        let mut av = _mm256_loadu_ps(a.add(d));
                        for ki in 0..TILE {
                            let pb = _mm256_set1_ps(p[qi][ki]);
                            let vv =
                                _mm256_loadu_ps(v.as_ptr().add((kt * TILE + ki) * d_head + d));
                            av = _mm256_fmadd_ps(pb, vv, av);
                        }
                        _mm256_storeu_ps(a.add(d), av);
                        d += 8;
                    }
                }
            } else {
                // ---- boundary path: exact element mask, v1 logic ----
                for qi in 0..TILE {
                    let qg = qt * TILE + qi;
                    for ki in 0..TILE {
                        let kg = kt * TILE + ki;
                        if !keep(qg, kg, n_sink, n_window) {
                            s[qi][ki] = f32::NEG_INFINITY;
                        }
                    }
                }
                for qi in 0..TILE {
                    let row_max = s[qi].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    if row_max == f32::NEG_INFINITY {
                        continue;
                    }
                    let m_new = if m[qi] > row_max { m[qi] } else { row_max };
                    let correction = if m[qi] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (m[qi] - m_new).exp()
                    };
                    if correction != 1.0 {
                        l[qi] *= correction;
                        for d in 0..d_head {
                            acc[qi * d_head + d] *= correction;
                        }
                    }
                    let mut p_row = [0f32; TILE];
                    let mut p_sum = 0f32;
                    for ki in 0..TILE {
                        let e = if s[qi][ki] == f32::NEG_INFINITY {
                            0.0
                        } else {
                            (s[qi][ki] - m_new).exp()
                        };
                        p_row[ki] = e;
                        p_sum += e;
                    }
                    l[qi] += p_sum;
                    let a = &mut acc[qi * d_head..(qi + 1) * d_head];
                    for ki in 0..TILE {
                        let pv = p_row[ki];
                        if pv == 0.0 {
                            continue;
                        }
                        let v_row = &v[(kt * TILE + ki) * d_head..][..d_head];
                        for d in 0..d_head {
                            a[d] += pv * v_row[d];
                        }
                    }
                    m[qi] = m_new;
                }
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

// ---- generalized: pattern given purely by tile CSR ------------------------
//
// Liveness semantics: element (qg, kg) is live iff its tile is in the CSR
// AND kg <= qg (causality). No sink/window structure assumed — the CSR can
// hold any pattern (dilated, retrieval-selected landmark blocks, ...).
// tile_full: strictly-below-diagonal tiles need no element mask at all.

/// Streaming attention over an arbitrary tile pattern. Same inner kernels as
/// sparse_attention_v2; only the liveness logic differs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sparse_attention_v2_csr(
    csr: &Csr,
    q: &[f32],
    kt_slabs: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_ctx: usize,
    d_head: usize,
    scale: f32,
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(d_head % 8, 0);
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

            // full iff strictly below the diagonal: every key <= every query
            let full = kt * TILE + TILE - 1 <= qt * TILE;

            if full {
                for qi in 0..TILE {
                    let sv = _mm256_loadu_ps(s[qi].as_ptr());
                    let t1 = _mm256_max_ps(sv, _mm256_permute2f128_ps(sv, sv, 1));
                    let t2 = _mm256_max_ps(t1, _mm256_shuffle_ps(t1, t1, 0b01001110));
                    let t3 = _mm256_max_ps(t2, _mm256_shuffle_ps(t2, t2, 0b10110001));
                    let row_max = _mm_cvtss_f32(_mm256_castps256_ps128(t3));
                    let m_new = if m[qi] > row_max { m[qi] } else { row_max };
                    let correction = if m[qi] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (m[qi] - m_new).exp()
                    };
                    if correction != 1.0 {
                        l[qi] *= correction;
                        let cb = _mm256_set1_ps(correction);
                        let a = acc.as_mut_ptr().add(qi * d_head);
                        let mut d = 0usize;
                        while d < d_head {
                            let av = _mm256_loadu_ps(a.add(d));
                            _mm256_storeu_ps(a.add(d), _mm256_mul_ps(av, cb));
                            d += 8;
                        }
                    }
                    let mb = _mm256_set1_ps(m_new);
                    let pv = vexp::exp_ps(_mm256_sub_ps(sv, mb));
                    _mm256_storeu_ps(p[qi].as_mut_ptr(), pv);
                    let u1 = _mm256_add_ps(pv, _mm256_permute2f128_ps(pv, pv, 1));
                    let u2 = _mm256_add_ps(u1, _mm256_shuffle_ps(u1, u1, 0b01001110));
                    let u3 = _mm256_add_ps(u2, _mm256_shuffle_ps(u2, u2, 0b10110001));
                    l[qi] += _mm_cvtss_f32(_mm256_castps256_ps128(u3));
                    m[qi] = m_new;
                }
                for qi in 0..TILE {
                    let a = acc.as_mut_ptr().add(qi * d_head);
                    let mut d = 0usize;
                    while d < d_head {
                        let mut av = _mm256_loadu_ps(a.add(d));
                        for ki in 0..TILE {
                            let pb = _mm256_set1_ps(p[qi][ki]);
                            let vv =
                                _mm256_loadu_ps(v.as_ptr().add((kt * TILE + ki) * d_head + d));
                            av = _mm256_fmadd_ps(pb, vv, av);
                        }
                        _mm256_storeu_ps(a.add(d), av);
                        d += 8;
                    }
                }
            } else {
                // boundary: causal mask only
                for qi in 0..TILE {
                    let qg = qt * TILE + qi;
                    for ki in 0..TILE {
                        if kt * TILE + ki > qg {
                            s[qi][ki] = f32::NEG_INFINITY;
                        }
                    }
                }
                for qi in 0..TILE {
                    let row_max = s[qi].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    if row_max == f32::NEG_INFINITY {
                        continue;
                    }
                    let m_new = if m[qi] > row_max { m[qi] } else { row_max };
                    let correction = if m[qi] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (m[qi] - m_new).exp()
                    };
                    if correction != 1.0 {
                        l[qi] *= correction;
                        for d in 0..d_head {
                            acc[qi * d_head + d] *= correction;
                        }
                    }
                    let mut p_row = [0f32; TILE];
                    let mut p_sum = 0f32;
                    for ki in 0..TILE {
                        let e = if s[qi][ki] == f32::NEG_INFINITY {
                            0.0
                        } else {
                            (s[qi][ki] - m_new).exp()
                        };
                        p_row[ki] = e;
                        p_sum += e;
                    }
                    l[qi] += p_sum;
                    let a = &mut acc[qi * d_head..(qi + 1) * d_head];
                    for ki in 0..TILE {
                        let pv = p_row[ki];
                        if pv == 0.0 {
                            continue;
                        }
                        let v_row = &v[(kt * TILE + ki) * d_head..][..d_head];
                        for d in 0..d_head {
                            a[d] += pv * v_row[d];
                        }
                    }
                    m[qi] = m_new;
                }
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

/// Dilated window pattern: per query tile row, live tiles are the sinks plus
/// every `stride`-th tile over a reach of `stride * n_window_tiles`, ending
/// at the diagonal. Density matches sink+window when reach = stride * window.
pub fn build_dilated_csr(
    n_ctx: usize,
    n_sink: usize,
    n_window: usize,
    stride: usize,
) -> Csr {
    let n_tiles = n_ctx / TILE;
    let sink_tiles = n_sink.div_ceil(TILE);
    let window_tiles = n_window / TILE;
    let mut row_ptr = Vec::with_capacity(n_tiles + 1);
    let mut col_idx = Vec::new();
    row_ptr.push(0u32);
    for qt in 0..n_tiles {
        let mut cols: Vec<u32> = Vec::new();
        for kt in 0..sink_tiles.min(qt + 1) {
            cols.push(kt as u32);
        }
        // dilated band: window_tiles picks, strided, ending at qt
        for j in 0..window_tiles {
            let back = j * stride;
            if back > qt {
                break;
            }
            let kt = qt - back;
            if kt >= sink_tiles || sink_tiles > qt + 1 {
                cols.push(kt as u32);
            }
        }
        cols.sort_unstable();
        cols.dedup();
        col_idx.extend_from_slice(&cols);
        row_ptr.push(col_idx.len() as u32);
    }
    Csr::new(n_tiles as u32, n_tiles as u32, row_ptr, col_idx).expect("valid dilated CSR")
}

/// Random pattern: per query tile row, the same live-tile count as
/// sink+window at that row, but columns sampled uniformly without
/// replacement from [0, qt]. Models retrieval-selected landmark blocks.
pub fn build_random_csr(n_ctx: usize, n_sink: usize, n_window: usize, seed: u64) -> Csr {
    let reference = build_sink_window_csr(n_ctx, n_sink, n_window);
    let n_tiles = n_ctx / TILE;
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };
    let mut row_ptr = Vec::with_capacity(n_tiles + 1);
    let mut col_idx = Vec::new();
    row_ptr.push(0u32);
    for qt in 0..n_tiles {
        let want =
            (reference.row_ptr[qt + 1] - reference.row_ptr[qt]) as usize;
        let avail = qt + 1; // causal tiles 0..=qt
        let take = want.min(avail);
        // partial Fisher-Yates over 0..=qt
        let mut pool: Vec<u32> = (0..avail as u32).collect();
        for i in 0..take {
            let j = i + (next() as usize) % (avail - i);
            pool.swap(i, j);
        }
        let mut cols: Vec<u32> = pool[..take].to_vec();
        cols.sort_unstable();
        col_idx.extend_from_slice(&cols);
        row_ptr.push(col_idx.len() as u32);
    }
    Csr::new(n_tiles as u32, n_tiles as u32, row_ptr, col_idx).expect("valid random CSR")
}

// ---- v3: cache-hierarchy panel level --------------------------------------
//
// Layout: Row ⊗ Tile_P(panel) ⊗ Tile_8(register).
// A panel of P query tiles sweeps its union K band once; each K/V tile is
// loaded once per PANEL instead of once per query tile — L2->L1 traffic
// divided by the within-panel reuse factor. Per-query-row online-softmax
// state (m, l, acc) is held across the panel's K sweep.
//
// P is chosen from L1d: state (≈2.1KB per query tile row) + K slab tile
// (2KB) + V tile (2KB) must stay L1-resident.

/// v3 kernel. `panel` = P in query tiles. panel=1 reproduces v2's loop
/// order exactly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sparse_attention_v3(
    csr: &Csr,
    q: &[f32],
    kt_slabs: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_ctx: usize,
    d_head: usize,
    n_sink: usize,
    n_window: usize,
    scale: f32,
    panel: usize,
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(d_head % 8, 0);
    debug_assert!(panel >= 1);
    let n_tiles = n_ctx / TILE;

    // Per-panel state: for each of the panel's P*8 query rows.
    let rows = panel * TILE;
    let mut m = vec![f32::NEG_INFINITY; rows];
    let mut l = vec![0f32; rows];
    let mut acc = vec![0f32; rows * d_head];
    let mut s = [[0f32; TILE]; TILE];
    let mut p = [[0f32; TILE]; TILE];

    let mut qp = 0usize;
    while qp < n_tiles {
        let panel_tiles = panel.min(n_tiles - qp);
        let rows_here = panel_tiles * TILE;
        m[..rows_here].iter_mut().for_each(|x| *x = f32::NEG_INFINITY);
        l[..rows_here].iter_mut().for_each(|x| *x = 0.0);
        acc[..rows_here * d_head].iter_mut().for_each(|x| *x = 0.0);

        // Union K band of the panel: merge the CSR rows of the panel's
        // query tiles. Sink+window rows are sorted; the union is the
        // sorted-merge. For arbitrary CSR, collect + sort + dedup.
        let mut band: Vec<u32> = Vec::new();
        for t in 0..panel_tiles {
            let qt = qp + t;
            band.extend_from_slice(
                &csr.col_idx[csr.row_ptr[qt] as usize..csr.row_ptr[qt + 1] as usize],
            );
        }
        band.sort_unstable();
        band.dedup();

        for &kt_u in &band {
            let kt = kt_u as usize;
            let slab = kt_slabs.as_ptr().add(kt * TILE * d_head);

            for t in 0..panel_tiles {
                let qt = qp + t;
                // Does this query tile attend this K tile? (membership in
                // its CSR row; for sink+window this is an O(1) predicate,
                // for general CSR use binary search.)
                let lo = csr.row_ptr[qt] as usize;
                let hi = csr.row_ptr[qt + 1] as usize;
                if csr.col_idx[lo..hi].binary_search(&kt_u).is_err() {
                    continue;
                }

                // ---- score tile (K Row⊗Tile(Col) GEMM form) ----
                let mut acc_v = [_mm256_setzero_ps(); TILE];
                for d in 0..d_head {
                    let kv = _mm256_loadu_ps(slab.add(d * TILE));
                    for qi in 0..TILE {
                        let qb = _mm256_broadcast_ss(
                            &*q.as_ptr().add((qt * TILE + qi) * d_head + d),
                        );
                        acc_v[qi] = _mm256_fmadd_ps(qb, kv, acc_v[qi]);
                    }
                }
                let scale_v = _mm256_set1_ps(scale);
                for qi in 0..TILE {
                    _mm256_storeu_ps(s[qi].as_mut_ptr(), _mm256_mul_ps(acc_v[qi], scale_v));
                }

                let full = tile_full(qt, kt, n_sink, n_window);
                let row0 = t * TILE;

                if full {
                    for qi in 0..TILE {
                        let r = row0 + qi;
                        let sv = _mm256_loadu_ps(s[qi].as_ptr());
                        let t1 = _mm256_max_ps(sv, _mm256_permute2f128_ps(sv, sv, 1));
                        let t2 = _mm256_max_ps(t1, _mm256_shuffle_ps(t1, t1, 0b01001110));
                        let t3 = _mm256_max_ps(t2, _mm256_shuffle_ps(t2, t2, 0b10110001));
                        let row_max = _mm_cvtss_f32(_mm256_castps256_ps128(t3));
                        let m_new = if m[r] > row_max { m[r] } else { row_max };
                        let correction =
                            if m[r] == f32::NEG_INFINITY { 0.0 } else { (m[r] - m_new).exp() };
                        if correction != 1.0 {
                            l[r] *= correction;
                            let cb = _mm256_set1_ps(correction);
                            let a = acc.as_mut_ptr().add(r * d_head);
                            let mut d = 0usize;
                            while d < d_head {
                                let av = _mm256_loadu_ps(a.add(d));
                                _mm256_storeu_ps(a.add(d), _mm256_mul_ps(av, cb));
                                d += 8;
                            }
                        }
                        let mb = _mm256_set1_ps(m_new);
                        let pv = vexp::exp_ps(_mm256_sub_ps(sv, mb));
                        _mm256_storeu_ps(p[qi].as_mut_ptr(), pv);
                        let u1 = _mm256_add_ps(pv, _mm256_permute2f128_ps(pv, pv, 1));
                        let u2 = _mm256_add_ps(u1, _mm256_shuffle_ps(u1, u1, 0b01001110));
                        let u3 = _mm256_add_ps(u2, _mm256_shuffle_ps(u2, u2, 0b10110001));
                        l[r] += _mm_cvtss_f32(_mm256_castps256_ps128(u3));
                        m[r] = m_new;
                    }
                    for qi in 0..TILE {
                        let r = row0 + qi;
                        let a = acc.as_mut_ptr().add(r * d_head);
                        let mut d = 0usize;
                        while d < d_head {
                            let mut av = _mm256_loadu_ps(a.add(d));
                            for ki in 0..TILE {
                                let pb = _mm256_set1_ps(p[qi][ki]);
                                let vv = _mm256_loadu_ps(
                                    v.as_ptr().add((kt * TILE + ki) * d_head + d),
                                );
                                av = _mm256_fmadd_ps(pb, vv, av);
                            }
                            _mm256_storeu_ps(a.add(d), av);
                            d += 8;
                        }
                    }
                } else {
                    for qi in 0..TILE {
                        let qg = qt * TILE + qi;
                        for ki in 0..TILE {
                            if !keep(qg, kt * TILE + ki, n_sink, n_window) {
                                s[qi][ki] = f32::NEG_INFINITY;
                            }
                        }
                    }
                    for qi in 0..TILE {
                        let r = row0 + qi;
                        let row_max = s[qi].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        if row_max == f32::NEG_INFINITY {
                            continue;
                        }
                        let m_new = if m[r] > row_max { m[r] } else { row_max };
                        let correction =
                            if m[r] == f32::NEG_INFINITY { 0.0 } else { (m[r] - m_new).exp() };
                        if correction != 1.0 {
                            l[r] *= correction;
                            for d in 0..d_head {
                                acc[r * d_head + d] *= correction;
                            }
                        }
                        let mut p_row = [0f32; TILE];
                        let mut p_sum = 0f32;
                        for ki in 0..TILE {
                            let e = if s[qi][ki] == f32::NEG_INFINITY {
                                0.0
                            } else {
                                (s[qi][ki] - m_new).exp()
                            };
                            p_row[ki] = e;
                            p_sum += e;
                        }
                        l[r] += p_sum;
                        let a = &mut acc[r * d_head..(r + 1) * d_head];
                        for ki in 0..TILE {
                            let pv = p_row[ki];
                            if pv == 0.0 {
                                continue;
                            }
                            let v_row = &v[(kt * TILE + ki) * d_head..][..d_head];
                            for d in 0..d_head {
                                a[d] += pv * v_row[d];
                            }
                        }
                        m[r] = m_new;
                    }
                }
            }
        }

        // finalize the panel
        for t in 0..panel_tiles {
            let qt = qp + t;
            for qi in 0..TILE {
                let r = t * TILE + qi;
                let inv_l = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
                let o = &mut out[(qt * TILE + qi) * d_head..][..d_head];
                for d in 0..d_head {
                    o[d] = acc[r * d_head + d] * inv_l;
                }
            }
        }

        qp += panel_tiles;
    }
}

// ---- v4: full fitment-derived hierarchy -----------------------------------
//
//   registers (16 ymm)  -> Tile_8 score block            (fixed)
//   L1d (capacity c1)   -> P1 query tiles per panel      (state fitment)
//   L2  (capacity c2)   -> W2-tile K bands               (band fitment)
//   L3                  -> collapses at these shapes (whole problem fits)
//
// Loop order: K bands outermost (each band's K/V slabs stay L2-resident
// across every query panel that attends it), query panels inside (their
// softmax state is the L1-hot set), register tile innermost. Online-softmax
// state (m, l, acc) per query row persists in memory across bands; bands
// ascend in k so each row still folds its tiles in ascending-k order —
// bitwise-identical output to v2.

/// Derive (P1, W2) from cache capacities in bytes. Register tile is TILE.
pub fn derive_tiling(l1d_bytes: usize, l2_bytes: usize, d_head: usize) -> (usize, usize) {
    // L1: K tile slab + V tile (2 * TILE * d_head * 4B) + P1 tile-rows of
    // state (TILE rows x (d_head acc + m + l) floats)
    let tile_kv = 2 * TILE * d_head * 4;
    let state_per_qtile = TILE * (d_head + 2) * 4;
    let l1_budget = l1d_bytes * 3 / 4; // leave room for Q streaming + misc
    let p1 = ((l1_budget.saturating_sub(tile_kv)) / state_per_qtile).clamp(1, 64);
    // L2: W2 K tiles of K slab + V rows resident, plus one panel's state
    let l2_budget = l2_bytes * 3 / 4;
    let per_ktile = 2 * TILE * d_head * 4;
    let w2 = ((l2_budget.saturating_sub(p1 * state_per_qtile)) / per_ktile).clamp(TILE, 1 << 20);
    (p1, w2)
}

/// v4 kernel: K-band (L2) x query-panel (L1) x register tile, extents from
/// `derive_tiling`. Pattern given by the sink+window parameters (uses the
/// same tile_full/keep liveness as v2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sparse_attention_v4(
    csr: &Csr,
    q: &[f32],
    kt_slabs: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_ctx: usize,
    d_head: usize,
    n_sink: usize,
    n_window: usize,
    scale: f32,
    p1: usize,
    w2: usize,
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(d_head % 8, 0);
    let n_tiles = n_ctx / TILE;

    // Whole-problem softmax state, persists across K bands.
    let mut m = vec![f32::NEG_INFINITY; n_ctx];
    let mut l = vec![0f32; n_ctx];
    let mut acc = vec![0f32; n_ctx * d_head];
    let mut s = [[0f32; TILE]; TILE];
    let mut p = [[0f32; TILE]; TILE];

    // Per query tile, cursor into its CSR row (tiles ascend within a row, and
    // bands ascend, so a moving cursor avoids re-searching).
    let mut cursor: Vec<usize> = (0..n_tiles).map(|qt| csr.row_ptr[qt] as usize).collect();

    let mut band_lo = 0usize; // first K tile of the band
    while band_lo < n_tiles {
        let band_hi = (band_lo + w2).min(n_tiles); // exclusive

        // Query panels: only panels whose rows can attend this band.
        // For any pattern, a row attends the band iff its cursor points at a
        // tile < band_hi. Sweep panels over the full range but skip fast.
        let mut qp = 0usize;
        while qp < n_tiles {
            let panel_tiles = p1.min(n_tiles - qp);
            for t in 0..panel_tiles {
                let qt = qp + t;
                let row_end = csr.row_ptr[qt + 1] as usize;
                // fold every tile of this row that lies in the band
                while cursor[qt] < row_end {
                    let kt = csr.col_idx[cursor[qt]] as usize;
                    if kt >= band_hi {
                        break;
                    }
                    cursor[qt] += 1;

                    // ---- register tile ----
                    let slab = kt_slabs.as_ptr().add(kt * TILE * d_head);
                    let mut acc_v = [_mm256_setzero_ps(); TILE];
                    for d in 0..d_head {
                        let kv = _mm256_loadu_ps(slab.add(d * TILE));
                        for qi in 0..TILE {
                            let qb = _mm256_broadcast_ss(
                                &*q.as_ptr().add((qt * TILE + qi) * d_head + d),
                            );
                            acc_v[qi] = _mm256_fmadd_ps(qb, kv, acc_v[qi]);
                        }
                    }
                    let scale_v = _mm256_set1_ps(scale);
                    for qi in 0..TILE {
                        _mm256_storeu_ps(
                            s[qi].as_mut_ptr(),
                            _mm256_mul_ps(acc_v[qi], scale_v),
                        );
                    }

                    let full = tile_full(qt, kt, n_sink, n_window);
                    if full {
                        for qi in 0..TILE {
                            let r = qt * TILE + qi;
                            let sv = _mm256_loadu_ps(s[qi].as_ptr());
                            let t1 = _mm256_max_ps(sv, _mm256_permute2f128_ps(sv, sv, 1));
                            let t2 = _mm256_max_ps(t1, _mm256_shuffle_ps(t1, t1, 0b01001110));
                            let t3 = _mm256_max_ps(t2, _mm256_shuffle_ps(t2, t2, 0b10110001));
                            let row_max = _mm_cvtss_f32(_mm256_castps256_ps128(t3));
                            let m_new = if m[r] > row_max { m[r] } else { row_max };
                            let correction = if m[r] == f32::NEG_INFINITY {
                                0.0
                            } else {
                                (m[r] - m_new).exp()
                            };
                            if correction != 1.0 {
                                l[r] *= correction;
                                let cb = _mm256_set1_ps(correction);
                                let a = acc.as_mut_ptr().add(r * d_head);
                                let mut d = 0usize;
                                while d < d_head {
                                    let av = _mm256_loadu_ps(a.add(d));
                                    _mm256_storeu_ps(a.add(d), _mm256_mul_ps(av, cb));
                                    d += 8;
                                }
                            }
                            let mb = _mm256_set1_ps(m_new);
                            let pv = vexp::exp_ps(_mm256_sub_ps(sv, mb));
                            _mm256_storeu_ps(p[qi].as_mut_ptr(), pv);
                            let u1 = _mm256_add_ps(pv, _mm256_permute2f128_ps(pv, pv, 1));
                            let u2 = _mm256_add_ps(u1, _mm256_shuffle_ps(u1, u1, 0b01001110));
                            let u3 = _mm256_add_ps(u2, _mm256_shuffle_ps(u2, u2, 0b10110001));
                            l[r] += _mm_cvtss_f32(_mm256_castps256_ps128(u3));
                            m[r] = m_new;
                        }
                        for qi in 0..TILE {
                            let r = qt * TILE + qi;
                            let a = acc.as_mut_ptr().add(r * d_head);
                            let mut d = 0usize;
                            while d < d_head {
                                let mut av = _mm256_loadu_ps(a.add(d));
                                for ki in 0..TILE {
                                    let pb = _mm256_set1_ps(p[qi][ki]);
                                    let vv = _mm256_loadu_ps(
                                        v.as_ptr().add((kt * TILE + ki) * d_head + d),
                                    );
                                    av = _mm256_fmadd_ps(pb, vv, av);
                                }
                                _mm256_storeu_ps(a.add(d), av);
                                d += 8;
                            }
                        }
                    } else {
                        for qi in 0..TILE {
                            let qg = qt * TILE + qi;
                            for ki in 0..TILE {
                                if !keep(qg, kt * TILE + ki, n_sink, n_window) {
                                    s[qi][ki] = f32::NEG_INFINITY;
                                }
                            }
                        }
                        for qi in 0..TILE {
                            let r = qt * TILE + qi;
                            let row_max =
                                s[qi].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            if row_max == f32::NEG_INFINITY {
                                continue;
                            }
                            let m_new = if m[r] > row_max { m[r] } else { row_max };
                            let correction = if m[r] == f32::NEG_INFINITY {
                                0.0
                            } else {
                                (m[r] - m_new).exp()
                            };
                            if correction != 1.0 {
                                l[r] *= correction;
                                for d in 0..d_head {
                                    acc[r * d_head + d] *= correction;
                                }
                            }
                            let mut p_row = [0f32; TILE];
                            let mut p_sum = 0f32;
                            for ki in 0..TILE {
                                let e = if s[qi][ki] == f32::NEG_INFINITY {
                                    0.0
                                } else {
                                    (s[qi][ki] - m_new).exp()
                                };
                                p_row[ki] = e;
                                p_sum += e;
                            }
                            l[r] += p_sum;
                            let a = &mut acc[r * d_head..(r + 1) * d_head];
                            for ki in 0..TILE {
                                let pv = p_row[ki];
                                if pv == 0.0 {
                                    continue;
                                }
                                let v_row = &v[(kt * TILE + ki) * d_head..][..d_head];
                                for d in 0..d_head {
                                    a[d] += pv * v_row[d];
                                }
                            }
                            m[r] = m_new;
                        }
                    }
                }
            }
            qp += panel_tiles;
        }
        band_lo = band_hi;
    }

    // finalize
    for r in 0..n_ctx {
        let inv_l = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
        let o = &mut out[r * d_head..][..d_head];
        for d in 0..d_head {
            o[d] = acc[r * d_head + d] * inv_l;
        }
    }
}
