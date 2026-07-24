// v5: BLIS-shaped streaming attention. Rectangular register tile MR=6 x NR=16
// (the bli_sgemm_haswell_asm_6x16 geometry), both operands packed, score and
// PV passes are the same microkernel with different operand bindings.
//
// Register budget per BLIS: 12 ymm accumulators (6 rows x 2 vectors of 8),
// 2 ymm for the B operand row, broadcasts from the packed A operand.
// Per k step: 12 FMA / 8 loads -> FMA-bound (v2's 8x8 was 8 FMA / 9 loads,
// load-bound; that inversion was the 42-vs-60 GF/s gap).
//
// Packing (all one-time, outside the hot loop):
//   Q -> A-format: per 6-row query strip, sliver q_pack[d][0..6] contiguous
//        (broadcasts read sequentially off one cache line).
//   K -> B-format: per 16-key tile, slab kT[d][0..16] contiguous (2 vec loads).
//   V -> natural row-major IS B-format for the PV GEMM (inner dim = keys).
//
// Grid: q-strips of 6 (last strip may be partial -> scalar boundary path),
// k-tiles of 16 (n_ctx must be divisible by 16).

use numerical_layout::Csr;

thread_local! {
    // Prefetch measured NET HARMFUL on this box for both dense (-27%) and
    // sparse (-6.7%) in same-binary A/B; default OFF. The cross-build "+8%"
    // originally attributed to it was box drift. Env V5_PREFETCH re-enables
    // for future A/B on other machines.
    static PREFETCH: bool = std::env::var("V5_PREFETCH").is_ok();
}

pub const MR: usize = 6;
pub const NR: usize = 16;

#[inline]
pub fn keep(qi: usize, ki: usize, n_sink: usize, n_window: usize) -> bool {
    ki <= qi && (ki < n_sink || ki >= qi.saturating_sub(n_window - 1))
}

/// Tile CSR over the rectangular 6x16 grid. Rows = ceil(n_ctx/6) query
/// strips, cols = n_ctx/16 key tiles. A tile is live iff any element in it
/// is live under sink+window+causal.
pub fn build_rect_csr(n_ctx: usize, n_sink: usize, n_window: usize) -> Csr {
    assert_eq!(n_ctx % NR, 0);
    let q_strips = n_ctx.div_ceil(MR);
    let k_tiles = n_ctx / NR;
    let mut row_ptr = Vec::with_capacity(q_strips + 1);
    let mut col_idx = Vec::new();
    row_ptr.push(0u32);
    for qs in 0..q_strips {
        let q_lo = qs * MR;
        let q_hi = ((qs + 1) * MR - 1).min(n_ctx - 1);
        // live key range for this strip: sinks ∪ [window_lo(q_lo), q_hi]
        let w_lo = q_lo.saturating_sub(n_window - 1);
        let sink_end_tile = n_sink.div_ceil(NR).min(k_tiles);
        let w_lo_tile = w_lo / NR;
        let k_end_tile = q_hi / NR;
        for kt in 0..sink_end_tile.min(k_end_tile + 1) {
            if kt < w_lo_tile {
                col_idx.push(kt as u32);
            }
        }
        for kt in w_lo_tile..=k_end_tile.min(k_tiles - 1) {
            col_idx.push(kt as u32);
        }
        row_ptr.push(col_idx.len() as u32);
    }
    Csr::new(q_strips as u32, k_tiles as u32, row_ptr, col_idx).expect("valid rect CSR")
}

/// Is rectangular tile (qs, kt) fully live?
#[inline]
pub fn rect_tile_full(
    qs: usize,
    kt: usize,
    n_ctx: usize,
    n_sink: usize,
    n_window: usize,
) -> bool {
    let q_min = qs * MR;
    let q_max = ((qs + 1) * MR - 1).min(n_ctx - 1);
    if q_max != qs * MR + MR - 1 {
        return false; // partial strip: boundary path
    }
    let k_max = kt * NR + NR - 1;
    if k_max > q_min {
        return false; // causality not uniform
    }
    if k_max < n_sink {
        return true;
    }
    // Window containment must hold for EVERY query row; the binding
    // constraint is the LATEST query (its window starts last).
    let w_lo_of_qmax = q_max.saturating_sub(n_window - 1);
    kt * NR >= w_lo_of_qmax
}

/// Pack Q into A-format slivers: per strip qs, layout [d_head][MR]:
/// q_pack[qs][d * MR + r] = Q[qs*MR + r][d]. Short final strip zero-padded.
pub fn pack_q(q: &[f32], n_ctx: usize, d_head: usize) -> Vec<f32> {
    let q_strips = n_ctx.div_ceil(MR);
    let mut out = vec![0f32; q_strips * d_head * MR];
    for qs in 0..q_strips {
        let sliver = &mut out[qs * d_head * MR..(qs + 1) * d_head * MR];
        for r in 0..MR {
            let row = qs * MR + r;
            if row >= n_ctx {
                break;
            }
            let src = &q[row * d_head..][..d_head];
            for d in 0..d_head {
                sliver[d * MR + r] = src[d];
            }
        }
    }
    out
}

/// Pack K into B-format slabs: per 16-key tile kt, layout [d_head][NR]:
/// k_pack[kt][d * NR + c] = K[kt*NR + c][d].
pub fn pack_k(k: &[f32], n_ctx: usize, d_head: usize) -> Vec<f32> {
    assert_eq!(n_ctx % NR, 0);
    let k_tiles = n_ctx / NR;
    let mut out = vec![0f32; k_tiles * d_head * NR];
    for kt in 0..k_tiles {
        let slab = &mut out[kt * d_head * NR..(kt + 1) * d_head * NR];
        for c in 0..NR {
            let row = kt * NR + c;
            let src = &k[row * d_head..][..d_head];
            for d in 0..d_head {
                slab[d * NR + c] = src[d];
            }
        }
    }
    out
}

// ---- AVX2 exp (shared shape with attn_v2::vexp) --------------------------

#[cfg(target_arch = "x86_64")]
mod vexp {
    use std::arch::x86_64::*;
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
        let fx = _mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5));
        let fx = _mm256_floor_ps(fx);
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
        let n = _mm256_cvtps_epi32(fx);
        let n = _mm256_add_epi32(n, _mm256_set1_epi32(0x7f));
        let n = _mm256_slli_epi32(n, 23);
        _mm256_mul_ps(y, _mm256_castsi256_ps(n))
    }
}

// ---- the v5 kernel --------------------------------------------------------

/// BLIS-shaped streaming attention. q_packed from pack_q, k_packed from
/// pack_k, v natural row-major.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sparse_attention_v5(
    csr: &Csr,
    q_packed: &[f32],
    k_packed: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_ctx: usize,
    d_head: usize,
    n_sink: usize,
    n_window: usize,
    scale: f32,
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(d_head % NR, 0); // PV d-panels of 16
    debug_assert_eq!(n_ctx % NR, 0);
    let q_strips = n_ctx.div_ceil(MR);
    let d_panels = d_head / NR;

    // Per-strip online softmax state.
    let mut m = [f32::NEG_INFINITY; MR];
    let mut l = [0f32; MR];
    let mut acc = vec![0f32; MR * d_head];
    // score / p tiles: 6 rows x 16 cols
    let mut s = [[0f32; NR]; MR];
    let mut p = [[0f32; NR]; MR];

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

            // BLIS-style: prefetch the NEXT tile's operands while computing
            // this one. The CSR hands us the successor tile directly.
            if PREFETCH.with(|p| *p) && slot + 1 < hi {
                let nkt = *csr.col_idx.get_unchecked(slot + 1) as usize;
                let nslab = k_packed.as_ptr().add(nkt * d_head * NR);
                let nv = v.as_ptr().add(nkt * NR * d_head);
                // K slab: d_head*NR floats = 4KB = 64 lines; touch every 2nd
                // line (HW prefetcher fills siblings within the stream).
                let mut off = 0usize;
                while off < d_head * NR {
                    _mm_prefetch::<_MM_HINT_T0>(nslab.add(off) as *const i8);
                    off += 32;
                }
                // V rows: same volume, same stride discipline.
                let mut off = 0usize;
                while off < NR * d_head {
                    _mm_prefetch::<_MM_HINT_T0>(nv.add(off) as *const i8);
                    off += 32;
                }
            }

            // ---- score microkernel: 6x16, 12 acc ymm ----
            // acc[r][half]: r in 0..6, half in {0 (keys 0-7), 1 (keys 8-15)}
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a30 = _mm256_setzero_ps();
            let mut a31 = _mm256_setzero_ps();
            let mut a40 = _mm256_setzero_ps();
            let mut a41 = _mm256_setzero_ps();
            let mut a50 = _mm256_setzero_ps();
            let mut a51 = _mm256_setzero_ps();

            for d in 0..d_head {
                let b0 = _mm256_loadu_ps(slab.add(d * NR));
                let b1 = _mm256_loadu_ps(slab.add(d * NR + 8));
                let ap = sliver.add(d * MR);
                let q0 = _mm256_broadcast_ss(&*ap);
                let q1 = _mm256_broadcast_ss(&*ap.add(1));
                a00 = _mm256_fmadd_ps(q0, b0, a00);
                a01 = _mm256_fmadd_ps(q0, b1, a01);
                a10 = _mm256_fmadd_ps(q1, b0, a10);
                a11 = _mm256_fmadd_ps(q1, b1, a11);
                let q2 = _mm256_broadcast_ss(&*ap.add(2));
                let q3 = _mm256_broadcast_ss(&*ap.add(3));
                a20 = _mm256_fmadd_ps(q2, b0, a20);
                a21 = _mm256_fmadd_ps(q2, b1, a21);
                a30 = _mm256_fmadd_ps(q3, b0, a30);
                a31 = _mm256_fmadd_ps(q3, b1, a31);
                let q4 = _mm256_broadcast_ss(&*ap.add(4));
                let q5 = _mm256_broadcast_ss(&*ap.add(5));
                a40 = _mm256_fmadd_ps(q4, b0, a40);
                a41 = _mm256_fmadd_ps(q4, b1, a41);
                a50 = _mm256_fmadd_ps(q5, b0, a50);
                a51 = _mm256_fmadd_ps(q5, b1, a51);
            }
            let sv = _mm256_set1_ps(scale);
            _mm256_storeu_ps(s[0].as_mut_ptr(), _mm256_mul_ps(a00, sv));
            _mm256_storeu_ps(s[0].as_mut_ptr().add(8), _mm256_mul_ps(a01, sv));
            _mm256_storeu_ps(s[1].as_mut_ptr(), _mm256_mul_ps(a10, sv));
            _mm256_storeu_ps(s[1].as_mut_ptr().add(8), _mm256_mul_ps(a11, sv));
            _mm256_storeu_ps(s[2].as_mut_ptr(), _mm256_mul_ps(a20, sv));
            _mm256_storeu_ps(s[2].as_mut_ptr().add(8), _mm256_mul_ps(a21, sv));
            _mm256_storeu_ps(s[3].as_mut_ptr(), _mm256_mul_ps(a30, sv));
            _mm256_storeu_ps(s[3].as_mut_ptr().add(8), _mm256_mul_ps(a31, sv));
            _mm256_storeu_ps(s[4].as_mut_ptr(), _mm256_mul_ps(a40, sv));
            _mm256_storeu_ps(s[4].as_mut_ptr().add(8), _mm256_mul_ps(a41, sv));
            _mm256_storeu_ps(s[5].as_mut_ptr(), _mm256_mul_ps(a50, sv));
            _mm256_storeu_ps(s[5].as_mut_ptr().add(8), _mm256_mul_ps(a51, sv));

            let full = rect_tile_full(qs, kt, n_ctx, n_sink, n_window);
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

            // ---- online softmax fold: rows processed in PAIRS so the two
            // serial chains (max-reduce -> exp -> sum-reduce) interleave and
            // hide each other's latency. Odd row count handled by a tail.
            let fold_row = |r: usize,
                            m: &mut [f32; MR],
                            l: &mut [f32; MR],
                            p: &mut [[f32; NR]; MR],
                            s: &[[f32; NR]; MR],
                            acc: &mut [f32]| {
                let s0 = _mm256_loadu_ps(s[r].as_ptr());
                let s1 = _mm256_loadu_ps(s[r].as_ptr().add(8));
                let mx8 = _mm256_max_ps(s0, s1);
                let t1 = _mm256_max_ps(mx8, _mm256_permute2f128_ps(mx8, mx8, 1));
                let t2 = _mm256_max_ps(t1, _mm256_shuffle_ps(t1, t1, 0b01001110));
                let t3 = _mm256_max_ps(t2, _mm256_shuffle_ps(t2, t2, 0b10110001));
                let row_max = _mm_cvtss_f32(_mm256_castps256_ps128(t3));
                if row_max == f32::NEG_INFINITY {
                    p[r] = [0.0; NR];
                    return;
                }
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
                let p0 = vexp::exp_ps(_mm256_sub_ps(s0, mb));
                let p1 = vexp::exp_ps(_mm256_sub_ps(s1, mb));
                _mm256_storeu_ps(p[r].as_mut_ptr(), p0);
                _mm256_storeu_ps(p[r].as_mut_ptr().add(8), p1);
                let sum8 = _mm256_add_ps(p0, p1);
                let u1 = _mm256_add_ps(sum8, _mm256_permute2f128_ps(sum8, sum8, 1));
                let u2 = _mm256_add_ps(u1, _mm256_shuffle_ps(u1, u1, 0b01001110));
                let u3 = _mm256_add_ps(u2, _mm256_shuffle_ps(u2, u2, 0b10110001));
                l[r] += _mm_cvtss_f32(_mm256_castps256_ps128(u3));
                m[r] = m_new;
            };
            // Pairwise: the optimizer fuses the two inlined bodies and
            // schedules the independent chains together.
            let mut r = 0usize;
            while r + 1 < rows_here {
                fold_row(r, &mut m, &mut l, &mut p, &s, &mut acc);
                fold_row(r + 1, &mut m, &mut l, &mut p, &s, &mut acc);
                r += 2;
            }
            if r < rows_here {
                fold_row(r, &mut m, &mut l, &mut p, &s, &mut acc);
            }

            // ---- PV: same microkernel shape, P=A (broadcast), V=B ----
            // acc[6][d_panel of 16] += P[6][16] * V[16][d_panel]
            // inner dim = the 16 keys of this tile.
            for dp in 0..d_panels {
                let d0 = dp * NR;
                // load acc panel: 6 rows x 2 vecs
                let ap = acc.as_mut_ptr();
                let mut c00 = _mm256_loadu_ps(ap.add(0 * d_head + d0));
                let mut c01 = _mm256_loadu_ps(ap.add(0 * d_head + d0 + 8));
                let mut c10 = _mm256_loadu_ps(ap.add(1 * d_head + d0));
                let mut c11 = _mm256_loadu_ps(ap.add(1 * d_head + d0 + 8));
                let mut c20 = _mm256_loadu_ps(ap.add(2 * d_head + d0));
                let mut c21 = _mm256_loadu_ps(ap.add(2 * d_head + d0 + 8));
                let mut c30 = _mm256_loadu_ps(ap.add(3 * d_head + d0));
                let mut c31 = _mm256_loadu_ps(ap.add(3 * d_head + d0 + 8));
                let mut c40 = _mm256_loadu_ps(ap.add(4 * d_head + d0));
                let mut c41 = _mm256_loadu_ps(ap.add(4 * d_head + d0 + 8));
                let mut c50 = _mm256_loadu_ps(ap.add(5 * d_head + d0));
                let mut c51 = _mm256_loadu_ps(ap.add(5 * d_head + d0 + 8));
                for c in 0..NR {
                    let vrow = v.as_ptr().add((kt * NR + c) * d_head + d0);
                    let b0 = _mm256_loadu_ps(vrow);
                    let b1 = _mm256_loadu_ps(vrow.add(8));
                    let p0 = _mm256_broadcast_ss(&*p[0].as_ptr().add(c));
                    let p1b = _mm256_broadcast_ss(&*p[1].as_ptr().add(c));
                    c00 = _mm256_fmadd_ps(p0, b0, c00);
                    c01 = _mm256_fmadd_ps(p0, b1, c01);
                    c10 = _mm256_fmadd_ps(p1b, b0, c10);
                    c11 = _mm256_fmadd_ps(p1b, b1, c11);
                    let p2 = _mm256_broadcast_ss(&*p[2].as_ptr().add(c));
                    let p3 = _mm256_broadcast_ss(&*p[3].as_ptr().add(c));
                    c20 = _mm256_fmadd_ps(p2, b0, c20);
                    c21 = _mm256_fmadd_ps(p2, b1, c21);
                    c30 = _mm256_fmadd_ps(p3, b0, c30);
                    c31 = _mm256_fmadd_ps(p3, b1, c31);
                    let p4 = _mm256_broadcast_ss(&*p[4].as_ptr().add(c));
                    let p5 = _mm256_broadcast_ss(&*p[5].as_ptr().add(c));
                    c40 = _mm256_fmadd_ps(p4, b0, c40);
                    c41 = _mm256_fmadd_ps(p4, b1, c41);
                    c50 = _mm256_fmadd_ps(p5, b0, c50);
                    c51 = _mm256_fmadd_ps(p5, b1, c51);
                }
                _mm256_storeu_ps(ap.add(0 * d_head + d0), c00);
                _mm256_storeu_ps(ap.add(0 * d_head + d0 + 8), c01);
                _mm256_storeu_ps(ap.add(1 * d_head + d0), c10);
                _mm256_storeu_ps(ap.add(1 * d_head + d0 + 8), c11);
                _mm256_storeu_ps(ap.add(2 * d_head + d0), c20);
                _mm256_storeu_ps(ap.add(2 * d_head + d0 + 8), c21);
                _mm256_storeu_ps(ap.add(3 * d_head + d0), c30);
                _mm256_storeu_ps(ap.add(3 * d_head + d0 + 8), c31);
                _mm256_storeu_ps(ap.add(4 * d_head + d0), c40);
                _mm256_storeu_ps(ap.add(4 * d_head + d0 + 8), c41);
                _mm256_storeu_ps(ap.add(5 * d_head + d0), c50);
                _mm256_storeu_ps(ap.add(5 * d_head + d0 + 8), c51);
            }
        }

        // finalize
        for r in 0..rows_here {
            let inv_l = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
            let o = &mut out[(qs * MR + r) * d_head..][..d_head];
            for d in 0..d_head {
                o[d] = acc[r * d_head + d] * inv_l;
            }
        }
    }
}

// ---- Paged ⊗ CSR ⊗ Tile: the MVP doc's full 3-level structure ------------
//
// KV lives in PAGES: fixed-size chunks (PAGE_TILES key-tiles each), allocated
// non-contiguously (PagedAttention-style). The kernel's tile lookup goes
// tile -> page table -> in-page offset. K pages hold B-format slabs; V pages
// hold natural rows. One extra indirection per tile; everything else is v5.

/// Page granularity in key-tiles. 4 tiles x 16 keys = 64 tokens/page
/// (a common PagedAttention page size).
pub const PAGE_TILES: usize = 4;

pub struct PagedKv {
    /// page_table[logical_page] = physical page index (scattered on purpose)
    pub page_table: Vec<u32>,
    /// K pages: each page is PAGE_TILES slabs of [d_head][NR]
    pub k_pages: Vec<f32>,
    /// V pages: each page is PAGE_TILES tiles of NR rows x d_head
    pub v_pages: Vec<f32>,
    pub d_head: usize,
}

/// Build a paged KV from flat K/V with a SCRAMBLED physical page order
/// (worst-case allocation; contiguous would be the best case).
pub fn build_paged_kv(k: &[f32], v: &[f32], n_ctx: usize, d_head: usize, seed: u64) -> PagedKv {
    assert_eq!(n_ctx % (NR * PAGE_TILES), 0);
    let n_pages = n_ctx / (NR * PAGE_TILES);
    // scrambled physical placement
    let mut phys: Vec<u32> = (0..n_pages as u32).collect();
    let mut s = seed;
    for i in (1..n_pages).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = (s >> 33) as usize % (i + 1);
        phys.swap(i, j);
    }
    let page_k_elems = PAGE_TILES * d_head * NR;
    let page_v_elems = PAGE_TILES * NR * d_head;
    let mut k_pages = vec![0f32; n_pages * page_k_elems];
    let mut v_pages = vec![0f32; n_pages * page_v_elems];
    for lp in 0..n_pages {
        let pp = phys[lp] as usize;
        for t in 0..PAGE_TILES {
            let kt = lp * PAGE_TILES + t;
            // K slab in B-format
            let slab = &mut k_pages[pp * page_k_elems + t * d_head * NR..][..d_head * NR];
            for c in 0..NR {
                let row = &k[(kt * NR + c) * d_head..][..d_head];
                for d in 0..d_head {
                    slab[d * NR + c] = row[d];
                }
            }
            // V rows natural
            let vd = &mut v_pages[pp * page_v_elems + t * NR * d_head..][..NR * d_head];
            vd.copy_from_slice(&v[kt * NR * d_head..][..NR * d_head]);
        }
    }
    PagedKv { page_table: phys, k_pages, v_pages, d_head }
}

/// v5 kernel over paged KV: identical microkernels; tile lookup goes through
/// the page table. This IS Paged ⊗ Csr ⊗ Tile_{6x16}(mixed orientation).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sparse_attention_v5_paged(
    csr: &Csr,
    q_packed: &[f32],
    kv: &PagedKv,
    out: &mut [f32],
    n_ctx: usize,
    d_head: usize,
    n_sink: usize,
    n_window: usize,
    scale: f32,
) {
    use std::arch::x86_64::*;
    let q_strips = n_ctx.div_ceil(MR);
    let d_panels = d_head / NR;
    let page_k_elems = PAGE_TILES * d_head * NR;
    let page_v_elems = PAGE_TILES * NR * d_head;

    let mut m = [f32::NEG_INFINITY; MR];
    let mut l = [0f32; MR];
    let mut acc = vec![0f32; MR * d_head];
    let mut s = [[0f32; NR]; MR];
    let mut p = [[0f32; NR]; MR];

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
            // ---- the paged hop: tile -> (logical page, in-page tile) -> physical
            let lp = kt / PAGE_TILES;
            let tin = kt % PAGE_TILES;
            let pp = *kv.page_table.get_unchecked(lp) as usize;
            let slab = kv.k_pages.as_ptr().add(pp * page_k_elems + tin * d_head * NR);
            let vbase = kv.v_pages.as_ptr().add(pp * page_v_elems + tin * NR * d_head);

            // ---- score microkernel (identical to v5) ----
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

            let full = rect_tile_full(qs, kt, n_ctx, n_sink, n_window);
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

            // ---- fold (paired, identical to v5) ----
            let fold_row = |r: usize,
                            m: &mut [f32; MR],
                            l: &mut [f32; MR],
                            p: &mut [[f32; NR]; MR],
                            s: &[[f32; NR]; MR],
                            acc: &mut [f32]| {
                let s0 = _mm256_loadu_ps(s[r].as_ptr());
                let s1 = _mm256_loadu_ps(s[r].as_ptr().add(8));
                let mx8 = _mm256_max_ps(s0, s1);
                let t1 = _mm256_max_ps(mx8, _mm256_permute2f128_ps(mx8, mx8, 1));
                let t2 = _mm256_max_ps(t1, _mm256_shuffle_ps(t1, t1, 0b01001110));
                let t3 = _mm256_max_ps(t2, _mm256_shuffle_ps(t2, t2, 0b10110001));
                let row_max = _mm_cvtss_f32(_mm256_castps256_ps128(t3));
                if row_max == f32::NEG_INFINITY {
                    p[r] = [0.0; NR];
                    return;
                }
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
                        let x = _mm256_loadu_ps(a.add(d));
                        _mm256_storeu_ps(a.add(d), _mm256_mul_ps(x, cb));
                        d += 8;
                    }
                }
                let mb = _mm256_set1_ps(m_new);
                let p0 = vexp::exp_ps(_mm256_sub_ps(s0, mb));
                let p1 = vexp::exp_ps(_mm256_sub_ps(s1, mb));
                _mm256_storeu_ps(p[r].as_mut_ptr(), p0);
                _mm256_storeu_ps(p[r].as_mut_ptr().add(8), p1);
                let sum8 = _mm256_add_ps(p0, p1);
                let u1 = _mm256_add_ps(sum8, _mm256_permute2f128_ps(sum8, sum8, 1));
                let u2 = _mm256_add_ps(u1, _mm256_shuffle_ps(u1, u1, 0b01001110));
                let u3 = _mm256_add_ps(u2, _mm256_shuffle_ps(u2, u2, 0b10110001));
                l[r] += _mm_cvtss_f32(_mm256_castps256_ps128(u3));
                m[r] = m_new;
            };
            let mut r = 0usize;
            while r + 1 < rows_here {
                fold_row(r, &mut m, &mut l, &mut p, &s, &mut acc);
                fold_row(r + 1, &mut m, &mut l, &mut p, &s, &mut acc);
                r += 2;
            }
            if r < rows_here {
                fold_row(r, &mut m, &mut l, &mut p, &s, &mut acc);
            }

            // ---- PV (identical, V from the page) ----
            for dp in 0..d_panels {
                let d0 = dp * NR;
                let ap = acc.as_mut_ptr();
                let mut c: [[__m256; 2]; MR] = [[_mm256_setzero_ps(); 2]; MR];
                for r in 0..MR {
                    c[r][0] = _mm256_loadu_ps(ap.add(r * d_head + d0));
                    c[r][1] = _mm256_loadu_ps(ap.add(r * d_head + d0 + 8));
                }
                for col in 0..NR {
                    let vrow = vbase.add(col * d_head + d0);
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

        for r in 0..rows_here {
            let inv_l = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
            let o = &mut out[(qs * MR + r) * d_head..][..d_head];
            for d in 0..d_head {
                o[d] = acc[r * d_head + d] * inv_l;
            }
        }
    }
}
