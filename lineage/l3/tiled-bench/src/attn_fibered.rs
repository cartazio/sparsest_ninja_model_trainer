// v5 microkernels, operands sourced from the fibered stores.
//
// The kernel body computes no addresses. Every operand arrives as a fiber:
//   query strip qs -> &QSliver   (A-format [d][row])
//   key tile   kt -> &KSlab      (B-format [d][key])
//   value tile kt -> &VSlab      (row-major [key][d])
// The paged tile layout places them; the newtypes guarantee orientation.

use crate::attn_v5::{keep, rect_tile_full};
use crate::fiber::{KSlab, KStore, QSliver, VSlab, VStore, MR, NR};
use numerical_layout::Csr;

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

/// Score microkernel: 6x16 accumulators from one Q sliver and one K slab.
///
/// The signature is the guarantee: a `VSlab` cannot be passed here, so the
/// orientation that cost 13% when swapped is now unrepresentable.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn score_fiber<const QN: usize, const KN: usize>(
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

/// PV microkernel: same 6x16 shape, P as the broadcast operand and the V
/// fiber as the streamed one.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn pv_fiber<const KN: usize>(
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

/// Streaming attention over fibered stores.
///
/// `lookup_hoisted`: if true, tile fibers are resolved once into a slice of
/// references before the sweep (the layout still decides placement; the
/// resolution just isn't repeated per visit). If false, every tile visit
/// goes through `Array::get`, which is the pure form and prices the paged
/// address lookup honestly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn attention_fibered<const QN: usize, const KN: usize>(
    csr: &Csr,
    q_panel: &[QSliver<QN>],
    k_store: &KStore<KN>,
    v_store: &VStore<KN>,
    out: &mut [f32],
    n_ctx: usize,
    d_head: usize,
    n_sink: usize,
    n_window: usize,
    scale: f32,
    lookup_hoisted: bool,
) {
    use std::arch::x86_64::*;
    let q_strips = n_ctx.div_ceil(MR);
    let n_tiles = n_ctx / NR;

    // Optional hoist: ask the layout once per tile instead of once per visit.
    let k_fibers: Vec<&KSlab<KN>> = if lookup_hoisted {
        (0..n_tiles).map(|kt| k_store.get([0, kt]).expect("k fiber")).collect()
    } else {
        Vec::new()
    };
    let v_fibers: Vec<&VSlab<KN>> = if lookup_hoisted {
        (0..n_tiles).map(|kt| v_store.get([0, kt]).expect("v fiber")).collect()
    } else {
        Vec::new()
    };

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

        let q_fiber = &q_panel[qs];
        let lo = csr.row_ptr[qs] as usize;
        let hi = csr.row_ptr[qs + 1] as usize;

        for slot in lo..hi {
            let kt = csr.col_idx[slot] as usize;

            // Operands arrive as fibers. No offset is computed here.
            let k_fiber: &KSlab<KN> = if lookup_hoisted {
                k_fibers[kt]
            } else {
                k_store.get([0, kt]).expect("k fiber")
            };
            let v_fiber: &VSlab<KN> = if lookup_hoisted {
                v_fibers[kt]
            } else {
                v_store.get([0, kt]).expect("v fiber")
            };

            score_fiber(q_fiber, k_fiber, d_head, scale, &mut s);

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

            // online softmax fold, rows in pairs
            let mut fold_row = |r: usize,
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

            pv_fiber(&p, v_fiber, d_head, &mut acc);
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
