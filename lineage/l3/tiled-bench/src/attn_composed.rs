// The layout-algebra attention kernel.
//
// Every operand is an Array. Every traversal goes through a Layout method.
// Every fiber is typed. The kernel body computes no addresses.
//
// The attention pattern is `Nest<Csr, Dense<2>, 2>`:
//   base  = Csr over (query_strip, key_tile) — the sparsity pattern
//   fiber = Dense tile — the register block shape
//
// The kernel walks the Nest's outer addresses (= CSR entries). At each
// entry, `base().to_index(&addr)` gives `[kt, qs]` — the tile coordinates.
// `qs` indexes the Q panel; `kt` indexes the K and V stores. The
// microkernels take typed fibers.

use numerical_layout::{Array, Csr, Dense, Fibered, Layout, Nest};
use crate::fiber::{KSlab, KStore, QSliver, VSlab, VStore, MR, NR};

#[cfg(target_arch = "x86_64")]
mod vexp {
    use std::arch::x86_64::*;
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_ps(x: __m256) -> __m256 {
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
        let n = _mm256_slli_epi32(
            _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)),
            23,
        );
        _mm256_mul_ps(y, _mm256_castsi256_ps(n))
    }
}

/// Build the attention pattern as a composed layout: `Nest<Csr, Dense<2>, 2>`.
/// The CSR is the tile-level sparsity; the Dense is the register tile shape.
/// The attention pattern as a composed layout: `Csr ⊗ Tile(Dense::row)`.
///
/// The inner layout is the **score tile**: row-major `[NR, MR]`, because
/// scores are indexed `s[query_row][key_col]` and the microkernel writes
/// them in that order. This IS a specific layout (row-major, not "2D dense")
/// — it names the address map of the score block.
///
/// K and V tiles have their OWN orientations (`KSlab` = column-major,
/// `VSlab` = row-major) expressed through their fiber newtypes. The pattern
/// doesn't dictate operand orientation; it dictates score-tile orientation.
pub fn attention_pattern(
    csr: Csr,
) -> Nest<Csr, Dense<2>, 2> {
    // Score tile: row-major [keys_per_tile, queries_per_strip].
    // Row-major because the softmax fold walks one query row's NR scores
    // contiguously — that's the innermost traversal of the fold.
    let score_tile = Dense::row([NR, MR]);
    Nest::new(csr, score_tile.block_extent(), score_tile)
        .expect("attention pattern: CSR tile extent matches score tile shape")
}

/// The output array: row-major dense, logical [d_head, n_ctx].
pub fn output_array(n_ctx: usize, d_head: usize) -> Array<Dense<2>, f32, 2> {
    Array::zeros(Dense::row([d_head, n_ctx])).expect("output array")
}

/// Score microkernel. Signature enforces orientation: `KSlab` not `VSlab`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn score<const QN: usize, const KN: usize>(
    q: &QSliver<QN>,
    k: &KSlab<KN>,
    d_head: usize,
    scale: f32,
    s: &mut [[f32; NR]; MR],
) {
    use std::arch::x86_64::*;
    let slab = k.as_ptr();
    let sliver = q.as_ptr();
    let mut acc = [[_mm256_setzero_ps(); 2]; MR];
    for d in 0..d_head {
        let b0 = _mm256_loadu_ps(slab.add(d * NR));
        let b1 = _mm256_loadu_ps(slab.add(d * NR + 8));
        let ap = sliver.add(d * MR);
        for r in 0..MR {
            let qb = _mm256_broadcast_ss(&*ap.add(r));
            acc[r][0] = _mm256_fmadd_ps(qb, b0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(qb, b1, acc[r][1]);
        }
    }
    let sv = _mm256_set1_ps(scale);
    for r in 0..MR {
        _mm256_storeu_ps(s[r].as_mut_ptr(), _mm256_mul_ps(acc[r][0], sv));
        _mm256_storeu_ps(s[r].as_mut_ptr().add(8), _mm256_mul_ps(acc[r][1], sv));
    }
}

/// PV microkernel. Signature enforces orientation: `VSlab` not `KSlab`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn pv<const KN: usize>(
    p: &[[f32; NR]; MR],
    v: &VSlab<KN>,
    d_head: usize,
    acc: &mut [f32],
) {
    use std::arch::x86_64::*;
    let vbase = v.as_ptr();
    let d_panels = d_head / NR;
    for dp in 0..d_panels {
        let d0 = dp * NR;
        let ap = acc.as_mut_ptr();
        let mut c = [[_mm256_setzero_ps(); 2]; MR];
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

/// Element-level causal predicate. Only called on boundary tiles.
#[inline]
fn causal(qg: usize, kg: usize) -> bool {
    kg <= qg
}

/// Streaming attention. The pattern layout drives the traversal.
///
/// `pattern`: `Nest<Csr, Dense<2>, 2>` — the composed layout
/// `q_panel`: one `QSliver` per query strip
/// `k_store`: `Array<TileStore, KSlab>` — K in B-format, placed by the paged layout
/// `v_store`: `Array<TileStore, VSlab>` — V in row-format, same tile layout
/// `out`:     `Array<Dense<2>, f32>` — output, row-major [d_head, n_ctx]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn attention<const QN: usize, const KN: usize>(
    pattern: &Nest<Csr, Dense<2>, 2>,
    q_panel: &[QSliver<QN>],
    k_store: &KStore<KN>,
    v_store: &VStore<KN>,
    out: &mut Array<Dense<2>, f32, 2>,
    n_ctx: usize,
    d_head: usize,
    n_sink: usize,
    n_window: usize,
    scale: f32,
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(d_head % NR, 0, "d_head must be a multiple of NR for the PV panel loop");
    let base: &Csr = Fibered::base(pattern);
    let q_strips = n_ctx.div_ceil(MR);

    let mut m = [f32::NEG_INFINITY; MR];
    let mut l = [0f32; MR];
    let mut acc = vec![0f32; MR * d_head];
    let mut s = [[0f32; NR]; MR];
    let mut p = [[0f32; NR]; MR];

    // Iterate query strips via the CSR's row structure.
    // Within each row: walk CSR entries via seek + next_addr, staying in the
    // same row. The layout resolves tile coordinates; we never touch row_ptr
    // or col_idx.
    for qs in 0..q_strips {
        let rows_here = (n_ctx - qs * MR).min(MR);
        m = [f32::NEG_INFINITY; MR];
        l = [0f32; MR];
        acc.iter_mut().for_each(|x| *x = 0.0);

        let q_fiber = &q_panel[qs];

        // Seek to the first entry in this row. The layout finds it.
        let mut cursor = base.seek_ge_from([0, qs], None).map(|(_, a)| a);

        // Walk entries via next_addr; to_index gives us the coordinates.
        // When the row coordinate changes, we've left this strip.
        while let Some(ref addr) = cursor {
            let [kt, row] = base.to_index(addr);
            if row != qs {
                break;
            }

            // Operands by tile coordinate. The stores are flat arrays of
            // fibers; kt IS the index. No address resolution per tile.
            let k_fiber: &KSlab<KN> = &k_store.as_slice()[kt];
            let v_fiber: &VSlab<KN> = &v_store.as_slice()[kt];

            score(q_fiber, k_fiber, d_head, scale, &mut s);

            // Boundary detection: tile is full iff every element satisfies
            // the sink+window+causal predicate.
            let k_last = kt * NR + NR - 1;
            let q_first = qs * MR;
            let q_last = qs * MR + MR - 1;
            let full = rows_here == MR
                && k_last <= q_first   // causal for all pairs
                && (k_last < n_sink    // all keys are sinks
                    || kt * NR >= q_last.saturating_sub(n_window - 1)); // all in window
            if !full {
                for r in 0..rows_here {
                    let qg = qs * MR + r;
                    let w_lo = qg.saturating_sub(n_window - 1);
                    for c in 0..NR {
                        let kg = kt * NR + c;
                        let live = kg <= qg && (kg < n_sink || kg >= w_lo);
                        if !live {
                            s[r][c] = f32::NEG_INFINITY;
                        }
                    }
                }
                for r in rows_here..MR {
                    s[r] = [f32::NEG_INFINITY; NR];
                }
            }

            // Online softmax fold, rows in pairs for ILP.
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
                let p1v = vexp::exp_ps(_mm256_sub_ps(s1, mb));
                _mm256_storeu_ps(p[r].as_mut_ptr(), p0);
                _mm256_storeu_ps(p[r].as_mut_ptr().add(8), p1v);
                let sum8 = _mm256_add_ps(p0, p1v);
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

            pv(&p, v_fiber, d_head, &mut acc);

            // Step to the next entry via the layout.
            cursor = base.next_addr(addr);
        }

        // Write results: get the output row as a contiguous slice via the
        // layout, then write with SIMD. Dense row-major output guarantees
        // contiguity along the d axis.
        for r in 0..rows_here {
            let inv_l = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
            let row = qs * MR + r;
            let out_offset = out.ordinal([0, row]).expect("output row base");
            let out_slice = &mut out.as_mut_slice()[out_offset..out_offset + d_head];
            let inv_v = _mm256_set1_ps(inv_l);
            let src = acc.as_ptr().add(r * d_head);
            let dst = out_slice.as_mut_ptr();
            let mut d = 0usize;
            while d < d_head {
                let v = _mm256_loadu_ps(src.add(d));
                _mm256_storeu_ps(dst.add(d), _mm256_mul_ps(v, inv_v));
                d += 8;
            }
        }
    }
}
