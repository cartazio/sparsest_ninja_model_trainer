// Criterion benchmark: ggml flash_attn_ext (FFI) vs layout-algebra sparse.
// Proper statistics: warmup, sampling, outlier detection, confidence intervals.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::hint::black_box;
use std::ffi::c_void;
use std::os::raw::{c_int, c_uint};

// ---- ggml FFI (same surface as three_way) --------------------------------

#[repr(C)]
struct ggml_init_params {
    mem_size: usize,
    mem_buffer: *mut c_void,
    no_alloc: bool,
}

type GgmlCtx = c_void;
type GgmlTensor = c_void;
type GgmlGraph = c_void;

const GGML_TYPE_F32: c_uint = 0;
const GGML_TYPE_F16: c_uint = 1;
const GGML_KQ_MASK_PAD: usize = 64;
const TILE: usize = 8;

#[link(name = "ggml")]
#[link(name = "ggml-base")]
#[link(name = "ggml-cpu")]
unsafe extern "C" {
    fn ggml_init(params: ggml_init_params) -> *mut GgmlCtx;
    fn ggml_free(ctx: *mut GgmlCtx);
    fn ggml_new_tensor_2d(ctx: *mut GgmlCtx, type_: c_uint, ne0: i64, ne1: i64) -> *mut GgmlTensor;
    fn ggml_new_tensor_4d(
        ctx: *mut GgmlCtx, type_: c_uint, ne0: i64, ne1: i64, ne2: i64, ne3: i64,
    ) -> *mut GgmlTensor;
    fn ggml_flash_attn_ext(
        ctx: *mut GgmlCtx, q: *mut GgmlTensor, k: *mut GgmlTensor, v: *mut GgmlTensor,
        mask: *mut GgmlTensor, scale: f32, max_bias: f32, logit_softcap: f32,
    ) -> *mut GgmlTensor;
    fn ggml_new_graph(ctx: *mut GgmlCtx) -> *mut GgmlGraph;
    fn ggml_build_forward_expand(graph: *mut GgmlGraph, tensor: *mut GgmlTensor);
    fn ggml_graph_compute_with_ctx(ctx: *mut GgmlCtx, graph: *mut GgmlGraph, n_threads: c_int) -> c_int;
    fn ggml_get_data(tensor: *mut GgmlTensor) -> *mut c_void;
    fn ggml_fp32_to_fp16_row(x: *const f32, y: *mut u16, n: i64);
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
fn keep(qi: usize, ki: usize, n_sink: usize, n_window: usize) -> bool {
    ki <= qi && (ki < n_sink || ki >= qi.saturating_sub(n_window - 1))
}

// ---- sparse kernel (same as three_way) -----------------------------------

use numerical_layout::Csr;
use tiled_bench::attn_v2::{build_sink_window_csr as build_csr_v2, sparse_attention_v2, transpose_k};
use tiled_bench::attn_v5::{build_paged_kv, build_rect_csr, pack_k, pack_q, sparse_attention_v5, sparse_attention_v5_paged};
use tiled_bench::attn_fibered::attention_fibered;
use tiled_bench::fiber::{build_k_store, build_q_panel, build_v_store};

fn build_sink_window_csr(n_ctx: usize, n_sink: usize, n_window: usize) -> Csr {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn score_tile_avx2(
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

fn sparse_attention(
    csr: &Csr, q: &[f32], k: &[f32], v: &[f32], out: &mut [f32],
    n_ctx: usize, d_head: usize, n_sink: usize, n_window: usize, scale: f32,
) {
    let n_tiles = n_ctx / TILE;
    let mut acc = vec![0f32; TILE * d_head];
    for qt in 0..n_tiles {
        let mut m = [f32::NEG_INFINITY; TILE];
        let mut l = [0f32; TILE];
        acc.iter_mut().for_each(|x| *x = 0.0);
        let lo = csr.row_ptr[qt] as usize;
        let hi = csr.row_ptr[qt + 1] as usize;
        for slot in lo..hi {
            let kt = csr.col_idx[slot] as usize;
            let mut s = [[0f32; TILE]; TILE];
            unsafe {
                score_tile_avx2(q, k, &mut s, qt, kt, d_head, scale);
            }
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
                let m_new = m[qi].max(row_max);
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
                unsafe {
                    pv_fold_avx2(&p, v, &mut acc[qi * d_head..(qi + 1) * d_head], kt, d_head);
                }
                m[qi] = m_new;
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

// ---- FA graph holder: build once, compute many ---------------------------

struct FaGraph {
    ctx: *mut GgmlCtx,
    gf: *mut GgmlGraph,
}

impl FaGraph {
    fn new(
        n_ctx: usize, d_head: usize, n_sink: usize, n_window: usize, scale: f32,
        q_data: &[f32], k_data: &[f32], v_data: &[f32],
    ) -> Option<Self> {
        unsafe {
            let mask_rows = n_ctx.div_ceil(GGML_KQ_MASK_PAD) * GGML_KQ_MASK_PAD;
            let mem = 3 * n_ctx * d_head * 4
                + mask_rows * n_ctx * 2
                + n_ctx * d_head * 4 * 2
                + 512 * 1024 * 1024;
            let ctx = ggml_init(ggml_init_params {
                mem_size: mem,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: false,
            });
            if ctx.is_null() {
                return None;
            }
            let q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head as i64, n_ctx as i64, 1, 1);
            let k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head as i64, n_ctx as i64, 1, 1);
            let v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head as i64, n_ctx as i64, 1, 1);
            let mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_ctx as i64, mask_rows as i64);
            let copy = |t: *mut GgmlTensor, d: &[f32]| {
                std::ptr::copy_nonoverlapping(d.as_ptr(), ggml_get_data(t) as *mut f32, d.len());
            };
            copy(q, q_data);
            copy(k, k_data);
            copy(v, v_data);
            {
                let mp = ggml_get_data(mask) as *mut u16;
                let mut row = vec![0f32; n_ctx];
                for qi in 0..mask_rows {
                    for ki in 0..n_ctx {
                        row[ki] = if qi < n_ctx && keep(qi, ki, n_sink, n_window) {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                    ggml_fp32_to_fp16_row(row.as_ptr(), mp.add(qi * n_ctx), n_ctx as i64);
                }
            }
            let out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0, 0.0);
            let gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            Some(FaGraph { ctx, gf })
        }
    }

    fn compute(&self, n_threads: i32) {
        unsafe {
            ggml_graph_compute_with_ctx(self.ctx, self.gf, n_threads);
        }
    }
}

impl Drop for FaGraph {
    fn drop(&mut self) {
        unsafe {
            ggml_free(self.ctx);
        }
    }
}

// ---- benchmark -----------------------------------------------------------

fn bench_attention(c: &mut Criterion) {
    let n_sink = 128usize;
    let n_window = 2048usize;
    let d_head = 64usize;
    let scale = 1.0 / (d_head as f32).sqrt();

    let mut group = c.benchmark_group("streaming_attention");
    group.sample_size(20); // criterion default is 100; these are slow iterations

    // causal-dense arms: sink=n_ctx makes keep() = causality only; the tile
    // CSR becomes the full lower triangle. This is "dense attention" in the
    // decoder-LLM sense.
    for n_ctx in [8192usize, 16384] {
        let mut s = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let dense_sink = n_ctx;
        let dense_window = n_ctx;
        let fa = FaGraph::new(n_ctx, d_head, dense_sink, dense_window, scale, &q, &k, &v);
        if let Some(fa) = &fa {
            group.bench_function(BenchmarkId::new("CAUSAL_DENSE_ggml_fa", n_ctx), |b| {
                b.iter(|| fa.compute(1));
            });
        }
        let csr2 = build_csr_v2(n_ctx, dense_sink, dense_window);
        let kt_slabs = transpose_k(&k, n_ctx, d_head);
        let mut out2 = vec![0f32; n_ctx * d_head];
        group.bench_function(BenchmarkId::new("CAUSAL_DENSE_sparse_v2", n_ctx), |b| {
            b.iter(|| unsafe {
                sparse_attention_v2(
                    black_box(&csr2), black_box(&q), black_box(&kt_slabs), black_box(&v),
                    black_box(&mut out2), n_ctx, d_head, dense_sink, dense_window, scale,
                );
            });
        });
        let csr5 = build_rect_csr(n_ctx, dense_sink, dense_window);
        let qp = pack_q(&q, n_ctx, d_head);
        let kp = pack_k(&k, n_ctx, d_head);
        let mut out5 = vec![0f32; n_ctx * d_head];
        group.bench_function(BenchmarkId::new("CAUSAL_DENSE_sparse_v5", n_ctx), |b| {
            b.iter(|| unsafe {
                sparse_attention_v5(
                    black_box(&csr5), black_box(&qp), black_box(&kp), black_box(&v),
                    black_box(&mut out5), n_ctx, d_head, dense_sink, dense_window, scale,
                );
            });
        });
        drop(fa);
    }

    for &n_ctx in &[8192usize, 16384, 32768] {
        let mut s = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();

        // FA graph built once per size; compute() re-runs the graph.
        let fa = FaGraph::new(n_ctx, d_head, n_sink, n_window, scale, &q, &k, &v);

        if let Some(fa) = &fa {
            group.bench_function(BenchmarkId::new("ggml_flash_attn_ext", n_ctx), |b| {
                b.iter(|| {
                    fa.compute(1);
                });
            });
        } else {
            eprintln!("# FA graph OOM at ctx={n_ctx}; skipping FA arm");
        }

        let csr = build_sink_window_csr(n_ctx, n_sink, n_window);
        let mut out = vec![0f32; n_ctx * d_head];
        group.bench_function(BenchmarkId::new("layout_algebra_sparse", n_ctx), |b| {
            b.iter(|| {
                sparse_attention(
                    black_box(&csr),
                    black_box(&q),
                    black_box(&k),
                    black_box(&v),
                    black_box(&mut out),
                    n_ctx,
                    d_head,
                    n_sink,
                    n_window,
                    scale,
                );
            });
        });

        let csr2 = build_csr_v2(n_ctx, n_sink, n_window);
        let kt_slabs = transpose_k(&k, n_ctx, d_head);
        let mut out2 = vec![0f32; n_ctx * d_head];
        group.bench_function(BenchmarkId::new("layout_algebra_sparse_v2", n_ctx), |b| {
            b.iter(|| unsafe {
                sparse_attention_v2(
                    black_box(&csr2),
                    black_box(&q),
                    black_box(&kt_slabs),
                    black_box(&v),
                    black_box(&mut out2),
                    n_ctx,
                    d_head,
                    n_sink,
                    n_window,
                    scale,
                );
            });
        });

        let csr5 = build_rect_csr(n_ctx, n_sink, n_window);
        let qp = pack_q(&q, n_ctx, d_head);
        let kp = pack_k(&k, n_ctx, d_head);
        let mut out5 = vec![0f32; n_ctx * d_head];
        group.bench_function(BenchmarkId::new("layout_algebra_sparse_v5", n_ctx), |b| {
            b.iter(|| unsafe {
                sparse_attention_v5(
                    black_box(&csr5), black_box(&qp), black_box(&kp), black_box(&v),
                    black_box(&mut out5), n_ctx, d_head, n_sink, n_window, scale,
                );
            });
        });

        // Fibered: every operand from the paged fiber store.
        const KN: usize = 64 * 16;
        const QN: usize = 64 * 6;
        let qpanel = build_q_panel::<QN>(&q, n_ctx, d_head);
        let kstore = build_k_store::<KN>(&k, n_ctx, d_head);
        let vstore = build_v_store::<KN>(&v, n_ctx, d_head);
        let mut outf = vec![0f32; n_ctx * d_head];
        group.bench_function(BenchmarkId::new("FIBERED_layout_algebra", n_ctx), |b| {
            b.iter(|| unsafe {
                attention_fibered(
                    black_box(&csr5), black_box(&qpanel), black_box(&kstore),
                    black_box(&vstore), black_box(&mut outf),
                    n_ctx, d_head, n_sink, n_window, scale, true,
                );
            });
        });

        let paged = build_paged_kv(&k, &v, n_ctx, d_head, 0xC0FFEE);
        let mut outp = vec![0f32; n_ctx * d_head];
        group.bench_function(BenchmarkId::new("layout_algebra_v5_PAGED", n_ctx), |b| {
            b.iter(|| unsafe {
                sparse_attention_v5_paged(
                    black_box(&csr5), black_box(&qp), black_box(&paged),
                    black_box(&mut outp), n_ctx, d_head, n_sink, n_window, scale,
                );
            });
        });

        drop(fa);
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().warm_up_time(std::time::Duration::from_secs(2)).measurement_time(std::time::Duration::from_secs(12));
    targets = bench_attention
}
criterion_main!(benches);
