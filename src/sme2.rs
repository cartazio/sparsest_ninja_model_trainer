//! Apple M4 SME2 FP32 kernel probes.
//!
//! The M4 reports a 512-bit streaming vector: sixteen FP32 lanes and therefore
//! a 16x16 FP32 ZA tile. `outer16_add` is deliberately a small leaf primitive:
//! it proves real ZA arithmetic against the scalar localized definition before
//! SME entry/exit is hoisted around a complete block-row traversal.

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
use std::arch::global_asm;

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
global_asm!(
    r#"
    .text
    .arch armv9.2-a+sme2
    .p2align 2
    .private_extern _nightroad_sme_outer16_add
_nightroad_sme_outer16_add:
    // A normal AArch64 caller expects the low 64 bits of v8-v15 to survive.
    // Streaming-mode transitions do not preserve their ordinary-mode state.
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart sm
    smstart za
    ptrue p0.s
    zero {za}

    mov x3, #16
1:
    ld1w {z0.s}, p0/z, [x0]
    ld1w {z1.s}, p0/z, [x1]
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne 1b

    mov w12, #0
2:
    mov z0.s, p0/m, za0h.s[w12, 0]
    ld1w {z1.s}, p0/z, [x2]
    fadd z0.s, p0/m, z0.s, z1.s
    st1w {z0.s}, p0, [x2]
    add x2, x2, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 2b

    smstop za
    smstop sm
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp d8, d9, [sp], #64
    ret

    .p2align 2
    .private_extern _nightroad_sme_outer32x32_k4_add
_nightroad_sme_outer32x32_k4_add:
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart sm
    smstart za
    ptrue p0.s
    zero {za}

    // x0: packed A, x1: packed B, x2: row-major C, x3: K/4.
    // Each K position owns 32 contiguous FP32 values in both packed panels.
    cbz x3, 2f
1:
    // K + 0.
    ld1w {z16.s}, p0/z, [x0]
    add x0, x0, #64
    ld1w {z17.s}, p0/z, [x0]
    add x0, x0, #64
    ld1w {z18.s}, p0/z, [x1]
    add x1, x1, #64
    ld1w {z19.s}, p0/z, [x1]
    add x1, x1, #64

    // K + 1. Load ahead of the first group of outer products.
    ld1w {z20.s}, p0/z, [x0]
    add x0, x0, #64
    ld1w {z21.s}, p0/z, [x0]
    add x0, x0, #64
    ld1w {z22.s}, p0/z, [x1]
    add x1, x1, #64
    ld1w {z23.s}, p0/z, [x1]
    add x1, x1, #64

    fmopa za0.s, p0/m, p0/m, z16.s, z18.s
    fmopa za1.s, p0/m, p0/m, z17.s, z18.s
    fmopa za2.s, p0/m, p0/m, z16.s, z19.s
    fmopa za3.s, p0/m, p0/m, z17.s, z19.s

    // K + 2.
    ld1w {z24.s}, p0/z, [x0]
    add x0, x0, #64
    ld1w {z25.s}, p0/z, [x0]
    add x0, x0, #64
    ld1w {z26.s}, p0/z, [x1]
    add x1, x1, #64
    ld1w {z27.s}, p0/z, [x1]
    add x1, x1, #64

    fmopa za0.s, p0/m, p0/m, z20.s, z22.s
    fmopa za1.s, p0/m, p0/m, z21.s, z22.s
    fmopa za2.s, p0/m, p0/m, z20.s, z23.s
    fmopa za3.s, p0/m, p0/m, z21.s, z23.s

    // K + 3.
    ld1w {z28.s}, p0/z, [x0]
    add x0, x0, #64
    ld1w {z29.s}, p0/z, [x0]
    add x0, x0, #64
    ld1w {z30.s}, p0/z, [x1]
    add x1, x1, #64
    ld1w {z31.s}, p0/z, [x1]
    add x1, x1, #64

    fmopa za0.s, p0/m, p0/m, z24.s, z26.s
    fmopa za1.s, p0/m, p0/m, z25.s, z26.s
    fmopa za2.s, p0/m, p0/m, z24.s, z27.s
    fmopa za3.s, p0/m, p0/m, z25.s, z27.s

    fmopa za0.s, p0/m, p0/m, z28.s, z30.s
    fmopa za1.s, p0/m, p0/m, z29.s, z30.s
    fmopa za2.s, p0/m, p0/m, z28.s, z31.s
    fmopa za3.s, p0/m, p0/m, z29.s, z31.s

    prfm pldl2strm, [x0, #1024]
    prfm pldl2strm, [x1, #1024]
    subs x3, x3, #1
    b.ne 1b

    // C[0..16, 0..32] += [ZA0 ZA2].
2:
    mov w12, #0
3:
    mov z0.s, p0/m, za0h.s[w12, 0]
    mov z1.s, p0/m, za2h.s[w12, 0]
    ld1w {z2.s}, p0/z, [x2]
    fadd z0.s, p0/m, z0.s, z2.s
    st1w {z0.s}, p0, [x2]
    add x2, x2, #64
    ld1w {z3.s}, p0/z, [x2]
    fadd z1.s, p0/m, z1.s, z3.s
    st1w {z1.s}, p0, [x2]
    add x2, x2, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 3b

    // C[16..32, 0..32] += [ZA1 ZA3].
    mov w12, #0
4:
    mov z0.s, p0/m, za1h.s[w12, 0]
    mov z1.s, p0/m, za3h.s[w12, 0]
    ld1w {z2.s}, p0/z, [x2]
    fadd z0.s, p0/m, z0.s, z2.s
    st1w {z0.s}, p0, [x2]
    add x2, x2, #64
    ld1w {z3.s}, p0/z, [x2]
    fadd z1.s, p0/m, z1.s, z3.s
    st1w {z1.s}, p0, [x2]
    add x2, x2, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 4b

    smstop za
    smstop sm
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp d8, d9, [sp], #64
    ret
"#,
    options(raw)
);

/// `y[16x16] += w_colmajor[16x16] * x_rows[16x16]`.
///
/// `w_colmajor[k*16 + row]` is the kth weight column. `x_rows[k*16 + token]`
/// is the kth input-feature row. `y` is output-row major. All three buffers are
/// contiguous FP32 arrays of length 256.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub unsafe fn outer16_add(w_colmajor: &[f32], x_rows: &[f32], y_rows: &mut [f32]) {
    assert_eq!(w_colmajor.len(), 256);
    assert_eq!(x_rows.len(), 256);
    assert_eq!(y_rows.len(), 256);
    unsafe extern "C" {
        fn nightroad_sme_outer16_add(w: *const f32, x: *const f32, y: *mut f32);
    }
    unsafe {
        nightroad_sme_outer16_add(w_colmajor.as_ptr(), x_rows.as_ptr(), y_rows.as_mut_ptr());
    }
}

/// Accumulate one packed `32 x K` by `K x 32` product into a row-major
/// `32 x 32` destination using all four FP32 ZA accumulator tiles.
///
/// For every reduction coordinate `q`, `a[q * 32..][0..32]` and
/// `b[q * 32..][0..32]` are contiguous. `K` is padded to a multiple of four;
/// the kernel therefore has no scalar or masked reduction trailer.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub unsafe fn outer32x32_add(a: &[f32], b: &[f32], c: &mut [f32], k: usize) {
    assert_eq!(k % 4, 0, "SME2 K must be physically padded to four");
    assert_eq!(a.len(), k.checked_mul(32).expect("A panel length overflow"));
    assert_eq!(b.len(), k.checked_mul(32).expect("B panel length overflow"));
    assert_eq!(c.len(), 32 * 32);
    unsafe extern "C" {
        fn nightroad_sme_outer32x32_k4_add(
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            k_groups: usize,
        );
    }
    unsafe {
        nightroad_sme_outer32x32_k4_add(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), k / 4);
    }
}

#[cfg(test)]
mod tests {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn fixture() -> ([f32; 256], [f32; 256], [f32; 256]) {
        let mut w = [0.0f32; 256];
        let mut x = [0.0f32; 256];
        let mut y = [0.0f32; 256];
        for k in 0..16 {
            for r in 0..16 {
                w[k * 16 + r] = ((k * 17 + r * 7 + 3) as f32).sin() * 0.02;
            }
            for token in 0..16 {
                x[k * 16 + token] = ((k * 11 + token * 5 + 1) as f32).cos();
            }
        }
        for (i, yi) in y.iter_mut().enumerate() {
            *yi = i as f32 * 1.0e-4;
        }
        (w, x, y)
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn scalar_outer16_add(w: &[f32; 256], x: &[f32; 256], y: &mut [f32; 256]) {
        for r in 0..16 {
            for token in 0..16 {
                let mut acc = y[r * 16 + token];
                for k in 0..16 {
                    acc += w[k * 16 + r] * x[k * 16 + token];
                }
                y[r * 16 + token] = acc;
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn fixture32(k: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut a = vec![0.0f32; k * 32];
        let mut b = vec![0.0f32; k * 32];
        let mut c = vec![0.0f32; 32 * 32];
        for q in 0..k {
            for i in 0..32 {
                a[q * 32 + i] = ((q * 37 + i * 13 + 3) as f32).sin() * 0.02;
                b[q * 32 + i] = ((q * 19 + i * 7 + 1) as f32).cos() * 0.5;
            }
        }
        for (i, ci) in c.iter_mut().enumerate() {
            *ci = (i as f32 - 511.0) * 1.0e-5;
        }
        (a, b, c)
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn scalar_outer32x32_add(a: &[f32], b: &[f32], c: &mut [f32], k: usize) {
        for q in 0..k {
            for i in 0..32 {
                let av = a[q * 32 + i];
                for j in 0..32 {
                    c[i * 32 + j] += av * b[q * 32 + j];
                }
            }
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn sme2_outer16_matches_local_scalar_tile() {
        let (w, x, mut actual) = fixture();
        let mut expected = actual;
        scalar_outer16_add(&w, &x, &mut expected);
        unsafe {
            super::outer16_add(&w, &x, &mut actual);
        }
        for i in 0..256 {
            assert!(
                (actual[i] - expected[i]).abs() < 2.0e-6,
                "SME2 mismatch at {i}: {} != {}",
                actual[i],
                expected[i]
            );
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn sme2_outer32x32_matches_tiled_scalar_reduction() {
        let k = 68;
        let (a, b, mut actual) = fixture32(k);
        let mut expected = actual.clone();
        scalar_outer32x32_add(&a, &b, &mut expected, k);
        unsafe {
            super::outer32x32_add(&a, &b, &mut actual, k);
        }
        for i in 0..actual.len() {
            assert!(
                (actual[i] - expected[i]).abs() < 8.0e-6,
                "SME2 2x2-tile mismatch at {i}: {} != {}",
                actual[i],
                expected[i]
            );
        }
    }

    #[test]
    #[ignore]
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn bench_sme2_outer16() {
        let (w, x, mut y) = fixture();
        let iters = 500_000usize;
        let flop = (2 * 16 * 16 * 16 * iters) as f64;
        let start = std::time::Instant::now();
        for _ in 0..iters {
            unsafe {
                super::outer16_add(&w, &x, &mut y);
            }
        }
        let sme = start.elapsed().as_secs_f64();
        std::hint::black_box(y[0]);

        let (_, _, mut ys) = fixture();
        let start = std::time::Instant::now();
        for _ in 0..iters {
            scalar_outer16_add(&w, &x, &mut ys);
        }
        let scalar = start.elapsed().as_secs_f64();
        std::hint::black_box(ys[0]);
        println!(
            "SME2 outer16+entry={:.2} GF/s scalar-tile={:.2} GF/s speedup={:.2}x",
            flop / sme / 1e9,
            flop / scalar / 1e9,
            scalar / sme
        );
    }

    #[test]
    #[ignore]
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn bench_sme2_outer32x32() {
        for k in [16usize, 32, 64, 128, 256, 512, 2048] {
            let (a, b, mut c) = fixture32(k);
            let flop_per_call = 2 * 32 * 32 * k;
            let iters = (2_000_000_000usize / flop_per_call).max(500);
            let flop = (flop_per_call * iters) as f64;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                unsafe {
                    super::outer32x32_add(&a, &b, &mut c, k);
                }
            }
            let sme = start.elapsed().as_secs_f64();
            std::hint::black_box(c[0]);

            let (_, _, mut scalar_c) = fixture32(k);
            let start = std::time::Instant::now();
            for _ in 0..iters {
                scalar_outer32x32_add(&a, &b, &mut scalar_c, k);
            }
            let scalar = start.elapsed().as_secs_f64();
            std::hint::black_box(scalar_c[0]);
            println!(
                "SME2 outer32x32 K={k:4} calls={iters:6}: {:7.2} GF/s scalar={:6.2} GF/s speedup={:5.2}x",
                flop / sme / 1e9,
                flop / scalar / 1e9,
                scalar / sme
            );
        }
    }
}
