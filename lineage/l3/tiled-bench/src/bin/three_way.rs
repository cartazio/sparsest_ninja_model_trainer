// Three-way single-process benchmark:
//   A. ggml unfused:  mul_mat -> soft_max_ext(mask) -> mul_mat   (FFI)
//   B. ggml fused:    flash_attn_ext(q,k,v,mask)                  (FFI)
//   C. layout-algebra sparse: CSR(tiles) + online softmax          (native)
//
// Same shapes, same sink+window mask semantics, same thread count (1),
// same process, same timer.

#![allow(non_camel_case_types)]

use std::ffi::c_void;
use std::os::raw::{c_int, c_uint};
use std::time::Instant;

// ---- minimal ggml FFI ----------------------------------------------------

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

#[link(name = "ggml")]
#[link(name = "ggml-base")]
#[link(name = "ggml-cpu")]
unsafe extern "C" {
    fn ggml_init(params: ggml_init_params) -> *mut GgmlCtx;
    fn ggml_free(ctx: *mut GgmlCtx);
    fn ggml_new_tensor_2d(ctx: *mut GgmlCtx, type_: c_uint, ne0: i64, ne1: i64) -> *mut GgmlTensor;
    fn ggml_new_tensor_3d(
        ctx: *mut GgmlCtx, type_: c_uint, ne0: i64, ne1: i64, ne2: i64,
    ) -> *mut GgmlTensor;
    fn ggml_new_tensor_4d(
        ctx: *mut GgmlCtx, type_: c_uint, ne0: i64, ne1: i64, ne2: i64, ne3: i64,
    ) -> *mut GgmlTensor;
    fn ggml_mul_mat(ctx: *mut GgmlCtx, a: *mut GgmlTensor, b: *mut GgmlTensor) -> *mut GgmlTensor;
    fn ggml_soft_max_ext(
        ctx: *mut GgmlCtx, a: *mut GgmlTensor, mask: *mut GgmlTensor, scale: f32, max_bias: f32,
    ) -> *mut GgmlTensor;
    fn ggml_flash_attn_ext(
        ctx: *mut GgmlCtx,
        q: *mut GgmlTensor,
        k: *mut GgmlTensor,
        v: *mut GgmlTensor,
        mask: *mut GgmlTensor,
        scale: f32,
        max_bias: f32,
        logit_softcap: f32,
    ) -> *mut GgmlTensor;
    fn ggml_new_graph(ctx: *mut GgmlCtx) -> *mut GgmlGraph;
    fn ggml_build_forward_expand(graph: *mut GgmlGraph, tensor: *mut GgmlTensor);
    fn ggml_graph_compute_with_ctx(ctx: *mut GgmlCtx, graph: *mut GgmlGraph, n_threads: c_int) -> c_int;
    fn ggml_get_data(tensor: *mut GgmlTensor) -> *mut c_void;
    fn ggml_fp32_to_fp16_row(x: *const f32, y: *mut u16, n: i64);
}

// ---- shared problem setup ------------------------------------------------

const TILE: usize = 8;
// ggml pads the KQ mask's n_batch dimension to a multiple of this.
const GGML_KQ_MASK_PAD: usize = 64;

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

fn mask_density(n_ctx: usize, n_sink: usize, n_window: usize) -> f64 {
    let mut kept = 0usize;
    for q in 0..n_ctx {
        for k in 0..n_ctx {
            if keep(q, k, n_sink, n_window) {
                kept += 1;
            }
        }
    }
    kept as f64 / (n_ctx as f64 * n_ctx as f64)
}

// ---- kernel C: layout-algebra sparse (same as streaming_attn.rs) --------

use numerical_layout::Csr;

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

fn score_tile_scalar(
    q: &[f32], k: &[f32], s: &mut [[f32; TILE]; TILE],
    qt: usize, kt: usize, d_head: usize, scale: f32,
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
    let have_avx2 = cfg!(target_arch = "x86_64")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && d_head % 8 == 0;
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
            if have_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    score_tile_avx2(q, k, &mut s, qt, kt, d_head, scale);
                }
            } else {
                score_tile_scalar(q, k, &mut s, qt, kt, d_head, scale);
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
                if have_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        pv_fold_avx2(&p, v, &mut acc[qi * d_head..(qi + 1) * d_head], kt, d_head);
                    }
                } else {
                    pv_fold_scalar(&p, v, &mut acc[qi * d_head..(qi + 1) * d_head], kt, d_head);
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

// ---- ggml runners --------------------------------------------------------

/// Fill an F32 tensor with data.
unsafe fn fill_f32(t: *mut GgmlTensor, data: &[f32]) {
    unsafe {
        let p = ggml_get_data(t) as *mut f32;
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
    }
}

struct BenchResult {
    ms_per_pass: f64,
}

/// A: unfused mul_mat -> soft_max_ext -> mul_mat, one head.
fn ggml_unfused(
    n_ctx: usize, d_head: usize, n_sink: usize, n_window: usize, scale: f32,
    q_data: &[f32], k_data: &[f32], v_t_data: &[f32], reps: usize,
) -> Option<BenchResult> {
    unsafe {
        let mem = 3 * n_ctx * d_head * 4
            + n_ctx * n_ctx * 4 * 3
            + 512 * 1024 * 1024;
        let ctx = ggml_init(ggml_init_params {
            mem_size: mem,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: false,
        });
        if ctx.is_null() {
            return None;
        }
        let q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_head as i64, n_ctx as i64, 1);
        let k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_head as i64, n_ctx as i64, 1);
        let v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ctx as i64, d_head as i64, 1);
        let mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ctx as i64, n_ctx as i64);
        fill_f32(q, q_data);
        fill_f32(k, k_data);
        fill_f32(v, v_t_data);
        {
            let mp = ggml_get_data(mask) as *mut f32;
            for qi in 0..n_ctx {
                for ki in 0..n_ctx {
                    *mp.add(qi * n_ctx + ki) = if keep(qi, ki, n_sink, n_window) {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            }
        }
        let kq = ggml_mul_mat(ctx, k, q);
        let kqsm = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0);
        let kqv = ggml_mul_mat(ctx, v, kqsm);
        let gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, kqv);
        ggml_graph_compute_with_ctx(ctx, gf, 1); // warmup
        let t0 = Instant::now();
        for _ in 0..reps {
            ggml_graph_compute_with_ctx(ctx, gf, 1);
        }
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        ggml_free(ctx);
        Some(BenchResult { ms_per_pass: dt * 1e3 })
    }
}

/// B: fused flash_attn_ext, one head. Mask must be F16 and n_batch-padded.
fn ggml_fused(
    n_ctx: usize, d_head: usize, n_sink: usize, n_window: usize, scale: f32,
    q_data: &[f32], k_data: &[f32], v_rows_data: &[f32], reps: usize,
) -> Option<BenchResult> {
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
        // q: [d_head, n_batch, n_head, 1]; k: [d_head, n_kv, n_head_kv, 1]
        // v: [d_head, n_kv, n_head_kv, 1]  (NOT transposed for FA)
        let q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head as i64, n_ctx as i64, 1, 1);
        let k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head as i64, n_ctx as i64, 1, 1);
        let v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head as i64, n_ctx as i64, 1, 1);
        // mask: [n_kv, n_batch_padded] F16
        let mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_ctx as i64, mask_rows as i64);
        fill_f32(q, q_data);
        fill_f32(k, k_data);
        fill_f32(v, v_rows_data);
        {
            // Build one f32 row then convert; -inf survives fp16 conversion.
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
        ggml_graph_compute_with_ctx(ctx, gf, 1); // warmup
        let t0 = Instant::now();
        for _ in 0..reps {
            ggml_graph_compute_with_ctx(ctx, gf, 1);
        }
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        ggml_free(ctx);
        Some(BenchResult { ms_per_pass: dt * 1e3 })
    }
}

fn main() {
    let n_sink = 128usize;
    let n_window = 2048usize;
    let d_head = 64usize;
    let scale = 1.0 / (d_head as f32).sqrt();

    println!("# three-way, one process, one thread, per-head, sink=128 window=2048 dhead=64");
    println!("# A = ggml unfused (mul_mat/softmax/mul_mat)   B = ggml flash_attn_ext   C = layout-algebra sparse");

    for &n_ctx in &[16384usize, 32768] {
        let mut s = 42u64;
        let q: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        let v_rows: Vec<f32> = (0..n_ctx * d_head).map(|_| rand_f32(&mut s)).collect();
        // ggml unfused needs v transposed: [n_ctx, d_head] -> v_t[d][t] layout
        let mut v_t = vec![0f32; n_ctx * d_head];
        for t in 0..n_ctx {
            for d in 0..d_head {
                v_t[d * n_ctx + t] = v_rows[t * d_head + d];
            }
        }

        let reps = 2;

        let a = if n_ctx <= 16384 { ggml_unfused(n_ctx, d_head, n_sink, n_window, scale, &q, &k, &v_t, reps) } else { None };
        let b = ggml_fused(n_ctx, d_head, n_sink, n_window, scale, &q, &k, &v_rows, reps);

        let csr = build_sink_window_csr(n_ctx, n_sink, n_window);
        let mut out = vec![0f32; n_ctx * d_head];
        sparse_attention(&csr, &q, &k, &v_rows, &mut out, n_ctx, d_head, n_sink, n_window, scale); // warmup
        let t0 = Instant::now();
        for _ in 0..reps {
            sparse_attention(&csr, &q, &k, &v_rows, &mut out, n_ctx, d_head, n_sink, n_window, scale);
        }
        let c_ms = t0.elapsed().as_secs_f64() / reps as f64 * 1e3;
        std::hint::black_box(&out);

        let dens = mask_density(n_ctx, n_sink, n_window);
        let a_s = a.map(|r| format!("{:8.1}", r.ms_per_pass)).unwrap_or_else(|| "     OOM".into());
        let b_s = b.map(|r| format!("{:8.1}", r.ms_per_pass)).unwrap_or_else(|| "     OOM".into());
        println!(
            "ctx={n_ctx:6} | A {a_s} ms | B {b_s} ms | C {c_ms:8.1} ms | mask keeps {:5.2}%",
            dens * 100.0
        );
    }
}
