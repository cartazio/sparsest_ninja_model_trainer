//! Tiled sparse substrate — support atom = 8×8 dense tile, kernels vectorized
//! over the TOKEN axis (feature-major activations [features][T]), so random
//! tile placement costs nothing: every live tile is a dense 8×8×T micro-GEMM.
//!
//! Kernel lineage (Carter: "look at BLIS and OpenBLAS for nice kernels"):
//! BLIS organizes GEMM as a register-blocked microkernel (m_r × n_r panel of
//! accumulators, A broadcast, B streamed) inside cache-blocking loops. The
//! haswell sgemm ukernel is 6×16 — 12 ymm accumulators — sized so the two FMA
//! ports' 4-5 cycle latency is hidden by independent chains. axis_b's 4×8
//! kernel carried only 4 accumulators (latency-bound); here the microkernel is
//! 4 rows × 2×8 lanes = 8 accumulator registers per pass, two passes per 8-row
//! tile, with W broadcast via set1 (the BLIS "A broadcast" scheme) and x
//! streamed. Packing is inherent: tile payload is contiguous [8][8] row-major;
//! activations are feature-major so the 16-token panel is two contiguous ymm
//! loads. No gathers anywhere — that is the entire point of tile atoms over
//! scalar CSR at random support.
//!
//! Layout (axis_b RaggedTiles, specialized to B=8): block-CSR over an
//! (rows/8)×(cols/8) tile grid; payload = colidx-parallel [64]f32 blocks.

use numerical_layout::{Dense, Layout};

pub const B: usize = 8; // legacy/default tile edge
pub const BB: usize = B * B; // scalars per default tile
pub const TOKEN_PANEL: usize = 16;

/// Physical token extent for a logical context. Edge panels are real, padded
/// layout tiles; kernels never execute a remainder traversal.
pub fn padded_token_extent(logical: usize) -> usize {
    logical.div_ceil(TOKEN_PANEL) * TOKEN_PANEL
}

impl<const TILE: usize> TiledMatN<TILE> {
    /// Outer layout view: block-CSR over the tile grid.
    /// Addr = tile slot index into colidx/val. Strictly sorted columns per row
    /// give canonical (injective-decode) addressing.
    pub fn outer_lookup(&self, br: u32, bc: u32) -> Option<u32> {
        let lo = self.rowptr[br as usize] as usize;
        let hi = self.rowptr[br as usize + 1] as usize;
        self.colidx[lo..hi]
            .binary_search(&bc)
            .ok()
            .map(|k| (lo + k) as u32)
    }
    pub fn outer_decode(&self, slot: u32) -> (u32, u32) {
        let br = self.rowptr.partition_point(|&p| p <= slot) - 1;
        (br as u32, self.colidx[slot as usize])
    }
    /// Product lookup/decode over scalar coordinates.
    pub fn coord_lookup(&self, r: u32, c: u32) -> Option<(u32, u32)> {
        let slot = self.outer_lookup(r / TILE as u32, c / TILE as u32)?;
        let inner = (r % TILE as u32) * TILE as u32 + c % TILE as u32;
        Some((slot, inner))
    }
    pub fn coord_decode(&self, (slot, inner): (u32, u32)) -> (u32, u32) {
        let (br, bc) = self.outer_decode(slot);
        let (r, c) = (inner / TILE as u32, inner % TILE as u32);
        (br * TILE as u32 + r, bc * TILE as u32 + c)
    }
}

pub struct TiledMatN<const TILE: usize> {
    pub brows: usize,     // rows / TILE
    pub bcols: usize,     // cols / TILE
    pub rowptr: Vec<u32>, // len brows+1
    pub colidx: Vec<u32>, // block-column per live tile, sorted per row
    pub val: Vec<f32>,    // [ntiles][TILE*TILE], row-major inside a tile
}

pub type TiledMat = TiledMatN<B>;

impl<const TILE: usize> TiledMatN<TILE> {
    const TILE_SCALARS: usize = TILE * TILE;

    pub fn ntiles(&self) -> usize {
        self.colidx.len()
    }
    pub fn nnz_scalars(&self) -> usize {
        self.ntiles() * Self::TILE_SCALARS
    }

    /// Build from a coordinate list (any order); coords sharing a tile merge.
    pub fn from_coords(rows: usize, cols: usize, coords: &[(u32, u32, f32)]) -> Self {
        assert!(TILE > 0 && rows % TILE == 0 && cols % TILE == 0);
        let (brows, bcols) = (rows / TILE, cols / TILE);
        use std::collections::BTreeMap;
        let mut tiles: BTreeMap<(u32, u32), Vec<f32>> = BTreeMap::new();
        for &(r, c, w) in coords {
            let e = tiles
                .entry((r / TILE as u32, c / TILE as u32))
                .or_insert_with(|| vec![0.0; Self::TILE_SCALARS]);
            e[(r as usize % TILE) * TILE + (c as usize % TILE)] += w;
        }
        let mut rowptr = vec![0u32; brows + 1];
        let mut colidx = Vec::with_capacity(tiles.len());
        let mut val = Vec::with_capacity(tiles.len() * Self::TILE_SCALARS);
        for (&(br, bc), payload) in &tiles {
            rowptr[br as usize + 1] += 1;
            colidx.push(bc);
            val.extend_from_slice(payload);
        }
        for i in 0..brows {
            rowptr[i + 1] += rowptr[i];
        }
        Self {
            brows,
            bcols,
            rowptr,
            colidx,
            val,
        }
    }

    /// y[rows×T] += W · x[cols×T], feature-major. `T` is the physical
    /// padded token extent, not the logical context length.
    /// Microkernel: per tile, 4 rows × (2×8 lanes) = 8 ymm accumulators, W
    /// broadcast, x streamed — two row-passes cover the 8-row tile.
    pub fn forward_add(&self, x: &[f32], y: &mut [f32], t: usize) {
        assert_eq!(t % TOKEN_PANEL, 0, "token extent must contain whole panels");
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: the feature check establishes NEON; the layout assertion
            // establishes that every physical panel is complete.
            unsafe {
                return self.forward_neon_4x16(x, y, t);
            }
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                return self.forward_avx2(x, y, t);
            }
        }
        self.forward_scalar(x, y, t);
    }

    pub fn forward_scalar(&self, x: &[f32], y: &mut [f32], t: usize) {
        for br in 0..self.brows {
            for ti in self.rowptr[br] as usize..self.rowptr[br + 1] as usize {
                let bc = self.colidx[ti] as usize;
                let w = &self.val[ti * Self::TILE_SCALARS..(ti + 1) * Self::TILE_SCALARS];
                for r in 0..TILE {
                    for c in 0..TILE {
                        let wv = w[r * TILE + c];
                        if wv == 0.0 {
                            continue;
                        }
                        let xrow = &x[(bc * TILE + c) * t..(bc * TILE + c + 1) * t];
                        let yrow = &mut y[(br * TILE + r) * t..(br * TILE + r + 1) * t];
                        for k in 0..t {
                            yrow[k] += wv * xrow[k];
                        }
                    }
                }
            }
        }
    }

    /// Apple/Arm register kernel: 4 output rows x 16 tokens.  AArch64 has 32
    /// 128-bit vector registers; this shape uses 16 accumulators plus four input
    /// vectors, leaving headroom for weights, pointers, and loop state without
    /// requiring spills. Each block row is accumulated across all of its live
    /// tiles before the four output rows are written back.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn forward_neon_4x16(&self, x: &[f32], y: &mut [f32], t: usize) {
        use std::arch::aarch64::*;

        unsafe {
            for br in 0..self.brows {
                for r0 in (0..TILE).step_by(4) {
                    for token in (0..t).step_by(TOKEN_PANEL) {
                        let yo0 = (br * TILE + r0) * t + token;
                        let yo1 = yo0 + t;
                        let yo2 = yo1 + t;
                        let yo3 = yo2 + t;

                        let mut a00 = vld1q_f32(y.as_ptr().add(yo0));
                        let mut a01 = vld1q_f32(y.as_ptr().add(yo0 + 4));
                        let mut a02 = vld1q_f32(y.as_ptr().add(yo0 + 8));
                        let mut a03 = vld1q_f32(y.as_ptr().add(yo0 + 12));
                        let mut a10 = vld1q_f32(y.as_ptr().add(yo1));
                        let mut a11 = vld1q_f32(y.as_ptr().add(yo1 + 4));
                        let mut a12 = vld1q_f32(y.as_ptr().add(yo1 + 8));
                        let mut a13 = vld1q_f32(y.as_ptr().add(yo1 + 12));
                        let mut a20 = vld1q_f32(y.as_ptr().add(yo2));
                        let mut a21 = vld1q_f32(y.as_ptr().add(yo2 + 4));
                        let mut a22 = vld1q_f32(y.as_ptr().add(yo2 + 8));
                        let mut a23 = vld1q_f32(y.as_ptr().add(yo2 + 12));
                        let mut a30 = vld1q_f32(y.as_ptr().add(yo3));
                        let mut a31 = vld1q_f32(y.as_ptr().add(yo3 + 4));
                        let mut a32 = vld1q_f32(y.as_ptr().add(yo3 + 8));
                        let mut a33 = vld1q_f32(y.as_ptr().add(yo3 + 12));

                        for ti in self.rowptr[br] as usize..self.rowptr[br + 1] as usize {
                            let bc = self.colidx[ti] as usize;
                            let w = self.val.as_ptr().add(ti * Self::TILE_SCALARS);
                            for c in 0..TILE {
                                let xi = (bc * TILE + c) * t + token;
                                let x0 = vld1q_f32(x.as_ptr().add(xi));
                                let x1 = vld1q_f32(x.as_ptr().add(xi + 4));
                                let x2 = vld1q_f32(x.as_ptr().add(xi + 8));
                                let x3 = vld1q_f32(x.as_ptr().add(xi + 12));
                                let w0 = *w.add(r0 * TILE + c);
                                let w1 = *w.add((r0 + 1) * TILE + c);
                                let w2 = *w.add((r0 + 2) * TILE + c);
                                let w3 = *w.add((r0 + 3) * TILE + c);
                                a00 = vfmaq_n_f32(a00, x0, w0);
                                a01 = vfmaq_n_f32(a01, x1, w0);
                                a02 = vfmaq_n_f32(a02, x2, w0);
                                a03 = vfmaq_n_f32(a03, x3, w0);
                                a10 = vfmaq_n_f32(a10, x0, w1);
                                a11 = vfmaq_n_f32(a11, x1, w1);
                                a12 = vfmaq_n_f32(a12, x2, w1);
                                a13 = vfmaq_n_f32(a13, x3, w1);
                                a20 = vfmaq_n_f32(a20, x0, w2);
                                a21 = vfmaq_n_f32(a21, x1, w2);
                                a22 = vfmaq_n_f32(a22, x2, w2);
                                a23 = vfmaq_n_f32(a23, x3, w2);
                                a30 = vfmaq_n_f32(a30, x0, w3);
                                a31 = vfmaq_n_f32(a31, x1, w3);
                                a32 = vfmaq_n_f32(a32, x2, w3);
                                a33 = vfmaq_n_f32(a33, x3, w3);
                            }
                        }

                        vst1q_f32(y.as_mut_ptr().add(yo0), a00);
                        vst1q_f32(y.as_mut_ptr().add(yo0 + 4), a01);
                        vst1q_f32(y.as_mut_ptr().add(yo0 + 8), a02);
                        vst1q_f32(y.as_mut_ptr().add(yo0 + 12), a03);
                        vst1q_f32(y.as_mut_ptr().add(yo1), a10);
                        vst1q_f32(y.as_mut_ptr().add(yo1 + 4), a11);
                        vst1q_f32(y.as_mut_ptr().add(yo1 + 8), a12);
                        vst1q_f32(y.as_mut_ptr().add(yo1 + 12), a13);
                        vst1q_f32(y.as_mut_ptr().add(yo2), a20);
                        vst1q_f32(y.as_mut_ptr().add(yo2 + 4), a21);
                        vst1q_f32(y.as_mut_ptr().add(yo2 + 8), a22);
                        vst1q_f32(y.as_mut_ptr().add(yo2 + 12), a23);
                        vst1q_f32(y.as_mut_ptr().add(yo3), a30);
                        vst1q_f32(y.as_mut_ptr().add(yo3 + 4), a31);
                        vst1q_f32(y.as_mut_ptr().add(yo3 + 8), a32);
                        vst1q_f32(y.as_mut_ptr().add(yo3 + 12), a33);
                    }
                }
            }
        }
    }

    /// Competing Apple/Arm register shape: 8 output rows x 8 tokens. It carries
    /// the same 16 accumulator registers as 4x16, but trades half as many input
    /// vector loads for twice as many scalar weight operands per inner step.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn forward_neon_8x8(&self, x: &[f32], y: &mut [f32], t: usize) {
        use std::arch::aarch64::*;

        unsafe {
            for br in 0..self.brows {
                for r0 in (0..TILE).step_by(8) {
                    for token in (0..t).step_by(8) {
                        let yo0 = (br * TILE + r0) * t + token;
                        let yo1 = yo0 + t;
                        let yo2 = yo1 + t;
                        let yo3 = yo2 + t;
                        let yo4 = yo3 + t;
                        let yo5 = yo4 + t;
                        let yo6 = yo5 + t;
                        let yo7 = yo6 + t;

                        let mut a00 = vld1q_f32(y.as_ptr().add(yo0));
                        let mut a01 = vld1q_f32(y.as_ptr().add(yo0 + 4));
                        let mut a10 = vld1q_f32(y.as_ptr().add(yo1));
                        let mut a11 = vld1q_f32(y.as_ptr().add(yo1 + 4));
                        let mut a20 = vld1q_f32(y.as_ptr().add(yo2));
                        let mut a21 = vld1q_f32(y.as_ptr().add(yo2 + 4));
                        let mut a30 = vld1q_f32(y.as_ptr().add(yo3));
                        let mut a31 = vld1q_f32(y.as_ptr().add(yo3 + 4));
                        let mut a40 = vld1q_f32(y.as_ptr().add(yo4));
                        let mut a41 = vld1q_f32(y.as_ptr().add(yo4 + 4));
                        let mut a50 = vld1q_f32(y.as_ptr().add(yo5));
                        let mut a51 = vld1q_f32(y.as_ptr().add(yo5 + 4));
                        let mut a60 = vld1q_f32(y.as_ptr().add(yo6));
                        let mut a61 = vld1q_f32(y.as_ptr().add(yo6 + 4));
                        let mut a70 = vld1q_f32(y.as_ptr().add(yo7));
                        let mut a71 = vld1q_f32(y.as_ptr().add(yo7 + 4));

                        for ti in self.rowptr[br] as usize..self.rowptr[br + 1] as usize {
                            let bc = self.colidx[ti] as usize;
                            let w = self.val.as_ptr().add(ti * Self::TILE_SCALARS);
                            for c in 0..TILE {
                                let xi = (bc * TILE + c) * t + token;
                                let x0 = vld1q_f32(x.as_ptr().add(xi));
                                let x1 = vld1q_f32(x.as_ptr().add(xi + 4));
                                let w0 = *w.add(r0 * TILE + c);
                                let w1 = *w.add((r0 + 1) * TILE + c);
                                let w2 = *w.add((r0 + 2) * TILE + c);
                                let w3 = *w.add((r0 + 3) * TILE + c);
                                let w4 = *w.add((r0 + 4) * TILE + c);
                                let w5 = *w.add((r0 + 5) * TILE + c);
                                let w6 = *w.add((r0 + 6) * TILE + c);
                                let w7 = *w.add((r0 + 7) * TILE + c);
                                a00 = vfmaq_n_f32(a00, x0, w0);
                                a01 = vfmaq_n_f32(a01, x1, w0);
                                a10 = vfmaq_n_f32(a10, x0, w1);
                                a11 = vfmaq_n_f32(a11, x1, w1);
                                a20 = vfmaq_n_f32(a20, x0, w2);
                                a21 = vfmaq_n_f32(a21, x1, w2);
                                a30 = vfmaq_n_f32(a30, x0, w3);
                                a31 = vfmaq_n_f32(a31, x1, w3);
                                a40 = vfmaq_n_f32(a40, x0, w4);
                                a41 = vfmaq_n_f32(a41, x1, w4);
                                a50 = vfmaq_n_f32(a50, x0, w5);
                                a51 = vfmaq_n_f32(a51, x1, w5);
                                a60 = vfmaq_n_f32(a60, x0, w6);
                                a61 = vfmaq_n_f32(a61, x1, w6);
                                a70 = vfmaq_n_f32(a70, x0, w7);
                                a71 = vfmaq_n_f32(a71, x1, w7);
                            }
                        }

                        vst1q_f32(y.as_mut_ptr().add(yo0), a00);
                        vst1q_f32(y.as_mut_ptr().add(yo0 + 4), a01);
                        vst1q_f32(y.as_mut_ptr().add(yo1), a10);
                        vst1q_f32(y.as_mut_ptr().add(yo1 + 4), a11);
                        vst1q_f32(y.as_mut_ptr().add(yo2), a20);
                        vst1q_f32(y.as_mut_ptr().add(yo2 + 4), a21);
                        vst1q_f32(y.as_mut_ptr().add(yo3), a30);
                        vst1q_f32(y.as_mut_ptr().add(yo3 + 4), a31);
                        vst1q_f32(y.as_mut_ptr().add(yo4), a40);
                        vst1q_f32(y.as_mut_ptr().add(yo4 + 4), a41);
                        vst1q_f32(y.as_mut_ptr().add(yo5), a50);
                        vst1q_f32(y.as_mut_ptr().add(yo5 + 4), a51);
                        vst1q_f32(y.as_mut_ptr().add(yo6), a60);
                        vst1q_f32(y.as_mut_ptr().add(yo6 + 4), a61);
                        vst1q_f32(y.as_mut_ptr().add(yo7), a70);
                        vst1q_f32(y.as_mut_ptr().add(yo7 + 4), a71);
                    }
                }
            }
        }
    }

    #[cfg(all(test, target_arch = "aarch64"))]
    fn forward_neon_8x8_for_bench(&self, x: &[f32], y: &mut [f32], t: usize) {
        // SAFETY: AArch64 Apple silicon always provides NEON and this helper is
        // test-only; production dispatch still performs the explicit feature check.
        unsafe {
            self.forward_neon_8x8(x, y, t);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_avx2(&self, x: &[f32], y: &mut [f32], t: usize) {
        use std::arch::x86_64::*;
        let nch = t / 16;
        for br in 0..self.brows {
            for ti in self.rowptr[br] as usize..self.rowptr[br + 1] as usize {
                let bc = self.colidx[ti] as usize;
                let w = self.val.as_ptr().add(ti * Self::TILE_SCALARS);
                for half in 0..TILE / 4 {
                    // rows r0..r0+4 of the tile
                    let r0 = half * 4;
                    for ch in 0..nch {
                        let base = ch * 16;
                        let ybase = y.as_mut_ptr();
                        let yo = |r: usize| (br * TILE + r0 + r) * t + base;
                        let mut a00 = _mm256_loadu_ps(ybase.add(yo(0)));
                        let mut a01 = _mm256_loadu_ps(ybase.add(yo(0) + 8));
                        let mut a10 = _mm256_loadu_ps(ybase.add(yo(1)));
                        let mut a11 = _mm256_loadu_ps(ybase.add(yo(1) + 8));
                        let mut a20 = _mm256_loadu_ps(ybase.add(yo(2)));
                        let mut a21 = _mm256_loadu_ps(ybase.add(yo(2) + 8));
                        let mut a30 = _mm256_loadu_ps(ybase.add(yo(3)));
                        let mut a31 = _mm256_loadu_ps(ybase.add(yo(3) + 8));
                        for c in 0..TILE {
                            let xr = x.as_ptr().add((bc * TILE + c) * t + base);
                            let x0 = _mm256_loadu_ps(xr);
                            let x1 = _mm256_loadu_ps(xr.add(8));
                            let w0 = _mm256_set1_ps(*w.add(r0 * TILE + c));
                            let w1 = _mm256_set1_ps(*w.add((r0 + 1) * TILE + c));
                            let w2 = _mm256_set1_ps(*w.add((r0 + 2) * TILE + c));
                            let w3 = _mm256_set1_ps(*w.add((r0 + 3) * TILE + c));
                            a00 = _mm256_fmadd_ps(w0, x0, a00);
                            a01 = _mm256_fmadd_ps(w0, x1, a01);
                            a10 = _mm256_fmadd_ps(w1, x0, a10);
                            a11 = _mm256_fmadd_ps(w1, x1, a11);
                            a20 = _mm256_fmadd_ps(w2, x0, a20);
                            a21 = _mm256_fmadd_ps(w2, x1, a21);
                            a30 = _mm256_fmadd_ps(w3, x0, a30);
                            a31 = _mm256_fmadd_ps(w3, x1, a31);
                        }
                        _mm256_storeu_ps(ybase.add(yo(0)), a00);
                        _mm256_storeu_ps(ybase.add(yo(0) + 8), a01);
                        _mm256_storeu_ps(ybase.add(yo(1)), a10);
                        _mm256_storeu_ps(ybase.add(yo(1) + 8), a11);
                        _mm256_storeu_ps(ybase.add(yo(2)), a20);
                        _mm256_storeu_ps(ybase.add(yo(2) + 8), a21);
                        _mm256_storeu_ps(ybase.add(yo(3)), a30);
                        _mm256_storeu_ps(ybase.add(yo(3) + 8), a31);
                    }
                }
            }
        }
    }

    /// dx[cols×T] += Wᵀ·dy[rows×T] and gW[tile] += dy_tile · x_tileᵀ.
    ///
    /// Production dispatch keeps forward and backward on the same architecture
    /// family. The scalar implementation remains public as the localized oracle
    /// used by differential tests and architecture benchmarks.
    pub fn backward(&self, gval: &mut [f32], x: &[f32], dy: &[f32], dx: &mut [f32], t: usize) {
        assert_eq!(t % TOKEN_PANEL, 0, "token extent must contain whole panels");
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: the feature check establishes NEON and the physical tiled
            // extent contains only complete vectors.
            unsafe {
                return self.backward_neon(gval, x, dy, dx, t);
            }
        }
        self.backward_scalar(gval, x, dy, dx, t);
    }

    pub fn backward_scalar(
        &self,
        gval: &mut [f32],
        x: &[f32],
        dy: &[f32],
        dx: &mut [f32],
        t: usize,
    ) {
        debug_assert_eq!(gval.len(), self.val.len());
        for br in 0..self.brows {
            for ti in self.rowptr[br] as usize..self.rowptr[br + 1] as usize {
                let bc = self.colidx[ti] as usize;
                let w = &self.val[ti * Self::TILE_SCALARS..(ti + 1) * Self::TILE_SCALARS];
                let g = &mut gval[ti * Self::TILE_SCALARS..(ti + 1) * Self::TILE_SCALARS];
                for r in 0..TILE {
                    let dyrow = &dy[(br * TILE + r) * t..(br * TILE + r + 1) * t];
                    for c in 0..TILE {
                        let xrow = &x[(bc * TILE + c) * t..(bc * TILE + c + 1) * t];
                        let dxrow = &mut dx[(bc * TILE + c) * t..(bc * TILE + c + 1) * t];
                        let wv = w[r * TILE + c];
                        let mut acc = 0.0f32;
                        for k in 0..t {
                            acc += dyrow[k] * xrow[k];
                            dxrow[k] += wv * dyrow[k];
                        }
                        g[r * TILE + c] += acc;
                    }
                }
            }
        }
    }

    /// NEON backward register shape: one output-feature row × TILE input
    /// features × four tokens. One dy vector is reused across all input rows;
    /// TILE independent vector accumulators hold the dW dot products while dX is
    /// updated in place. For the default 8×8 support atom this consumes eight
    /// dW accumulators and leaves ample register headroom on AArch64.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn backward_neon(
        &self,
        gval: &mut [f32],
        x: &[f32],
        dy: &[f32],
        dx: &mut [f32],
        t: usize,
    ) {
        use std::arch::aarch64::*;

        debug_assert_eq!(gval.len(), self.val.len());
        unsafe {
            for br in 0..self.brows {
                for ti in self.rowptr[br] as usize..self.rowptr[br + 1] as usize {
                    let bc = self.colidx[ti] as usize;
                    let w = self.val.as_ptr().add(ti * Self::TILE_SCALARS);
                    let g = gval.as_mut_ptr().add(ti * Self::TILE_SCALARS);
                    for r in 0..TILE {
                        let dy_base = (br * TILE + r) * t;
                        let mut gacc = [vdupq_n_f32(0.0); TILE];
                        for token in (0..t).step_by(4) {
                            let dyv = vld1q_f32(dy.as_ptr().add(dy_base + token));
                            for c in 0..TILE {
                                let xoff = (bc * TILE + c) * t + token;
                                let xv = vld1q_f32(x.as_ptr().add(xoff));
                                gacc[c] = vfmaq_f32(gacc[c], dyv, xv);

                                let dxp = dx.as_mut_ptr().add(xoff);
                                let dxv = vld1q_f32(dxp);
                                let dxv = vfmaq_n_f32(dxv, dyv, *w.add(r * TILE + c));
                                vst1q_f32(dxp, dxv);
                            }
                        }
                        for c in 0..TILE {
                            *g.add(r * TILE + c) += vaddvq_f32(gacc[c]);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore] // run explicitly: cargo test --release bench_tile -- --ignored --nocapture
    fn bench_tile_kernel_program_shape() {
        use super::*;
        use crate::sampling::Rng;
        // Program shape: one attn matrix's live budget as tiles.
        // 512x512 grid = 64x64 tiles; 3745 live scalars ~= 58 tiles of 64.
        let (rows, cols, ntile) = (512usize, 512usize, 58usize);
        let mut rng = Rng::new(23);
        let coords: Vec<(u32, u32, f32)> = (0..ntile)
            .flat_map(|_| {
                let br = rng.uniform_below((rows / B) as u64) as u32 * B as u32;
                let bc = rng.uniform_below((cols / B) as u64) as u32 * B as u32;
                (0..BB)
                    .map(move |k| (br + (k / B) as u32, bc + (k % B) as u32, 0.01))
                    .collect::<Vec<_>>()
            })
            .collect();
        let m = TiledMat::from_coords(rows, cols, &coords);
        println!("tiles={} scalars={}", m.ntiles(), m.nnz_scalars());
        // Logical powers of two and nearby primes. Every logical extent is
        // realized as whole physical token tiles; there is no kernel trailer.
        for logical in [
            16usize, 17, 32, 31, 64, 61, 128, 127, 256, 251, 512, 509, 1024, 1021,
        ] {
            let t = padded_token_extent(logical);
            let mut x = vec![0.0f32; cols * t];
            for c in 0..cols {
                for token in 0..logical {
                    x[c * t + token] = ((c * logical + token) as f32).sin();
                }
            }
            let mut y = vec![0.0f32; rows * t];
            // Approximately constant arithmetic per timing point while keeping
            // even the longest-context sample long enough to escape timer noise.
            let iters = (64 * 3000 / t).max(128);
            let physical_flop = (2 * m.nnz_scalars() * t * iters) as f64;
            let useful_flop = (2 * m.nnz_scalars() * logical * iters) as f64;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                m.forward_add(&x, &mut y, t);
            }
            let dt_4x16 = t0.elapsed().as_secs_f64();
            #[cfg(target_arch = "aarch64")]
            let dt_8x8 = {
                y.fill(0.0);
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    m.forward_neon_8x8_for_bench(&x, &mut y, t);
                }
                t0.elapsed().as_secs_f64()
            };
            y.fill(0.0);
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                m.forward_scalar(&x, &mut y, t);
            }
            let dt_s = t0.elapsed().as_secs_f64();
            std::hint::black_box(y[0]);
            print!("logical={logical:4} physical={t:4} iters={iters:5}  neon-4x16={:7.2} physical {:7.2} useful GF/s  scalar={:7.2}  speedup={:4.1}x",
                   physical_flop / dt_4x16 / 1e9, useful_flop / dt_4x16 / 1e9,
                   physical_flop / dt_s / 1e9, dt_s / dt_4x16);
            #[cfg(target_arch = "aarch64")]
            print!(
                "  neon-8x8={:7.2} physical GF/s  speedup={:4.1}x",
                physical_flop / dt_8x8 / 1e9,
                dt_s / dt_8x8
            );
            println!();
        }
    }

    #[test]
    #[ignore] // run explicitly: cargo test --release bench_tile_backward -- --ignored --nocapture
    fn bench_tile_backward_program_shape() {
        use super::*;
        use crate::sampling::Rng;

        let (rows, cols, ntile) = (512usize, 512usize, 58usize);
        let mut rng = Rng::new(29);
        let coords: Vec<(u32, u32, f32)> = (0..ntile)
            .flat_map(|_| {
                let br = rng.uniform_below((rows / B) as u64) as u32 * B as u32;
                let bc = rng.uniform_below((cols / B) as u64) as u32 * B as u32;
                (0..BB)
                    .map(move |k| (br + (k / B) as u32, bc + (k % B) as u32, 0.01))
                    .collect::<Vec<_>>()
            })
            .collect();
        let m = TiledMat::from_coords(rows, cols, &coords);
        println!("tiles={} scalars={}", m.ntiles(), m.nnz_scalars());
        // Same logical-prime/physical-tile ablation as forward.
        for logical in [
            16usize, 17, 32, 31, 64, 61, 128, 127, 256, 251, 512, 509, 1024, 1021,
        ] {
            let t = padded_token_extent(logical);
            let mut x = vec![0.0f32; cols * t];
            let mut dy = vec![0.0f32; rows * t];
            for c in 0..cols {
                for token in 0..logical {
                    x[c * t + token] = ((c * logical + token) as f32 * 0.01).sin();
                }
            }
            for r in 0..rows {
                for token in 0..logical {
                    dy[r * t + token] = ((r * logical + token) as f32 * 0.03).cos();
                }
            }
            let iters = (64 * 1500 / t).max(64);
            // One dW FMA and one dX FMA per localized scalar and token.
            let physical_flop = (4 * m.nnz_scalars() * t * iters) as f64;
            let useful_flop = (4 * m.nnz_scalars() * logical * iters) as f64;

            let mut gv = vec![0.0f32; m.val.len()];
            let mut dx = vec![0.0f32; cols * t];
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                m.backward(&mut gv, &x, &dy, &mut dx, t);
            }
            let dt_neon = t0.elapsed().as_secs_f64();

            gv.fill(0.0);
            dx.fill(0.0);
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                m.backward_scalar(&mut gv, &x, &dy, &mut dx, t);
            }
            let dt_scalar = t0.elapsed().as_secs_f64();
            std::hint::black_box((gv[0], dx[0]));
            println!("logical={logical:4} physical={t:4} iters={iters:5}  neon-bwd={:7.2} physical {:7.2} useful GF/s  scalar-bwd={:7.2}  speedup={:4.1}x",
                     physical_flop / dt_neon / 1e9, useful_flop / dt_neon / 1e9,
                     physical_flop / dt_scalar / 1e9,
                     dt_scalar / dt_neon);
        }
    }

    use super::*;
    use crate::sampling::Rng;

    fn dense_from(m: &TiledMat, rows: usize, cols: usize) -> Vec<f32> {
        let mut d = vec![0.0f32; rows * cols];
        for br in 0..m.brows {
            for ti in m.rowptr[br] as usize..m.rowptr[br + 1] as usize {
                let bc = m.colidx[ti] as usize;
                for r in 0..B {
                    for c in 0..B {
                        d[(br * B + r) * cols + bc * B + c] = m.val[ti * BB + r * B + c];
                    }
                }
            }
        }
        d
    }

    #[test]
    fn layout_laws_roundtrip_and_enumeration() {
        let (rows, cols) = (64usize, 96usize);
        let mut rng = Rng::new(17);
        let coords: Vec<(u32, u32, f32)> = (0..200)
            .map(|_| {
                (
                    rng.uniform_below(rows as u64) as u32,
                    rng.uniform_below(cols as u64) as u32,
                    1.0,
                )
            })
            .collect();
        let m = TiledMat::from_coords(rows, cols, &coords);
        // Retraction law on the product layout, over every logical coordinate.
        for r in 0..rows as u32 {
            for c in 0..cols as u32 {
                if let Some(a) = m.coord_lookup(r, c) {
                    assert_eq!(
                        m.coord_decode(a),
                        (r, c),
                        "retraction violated at ({r},{c})"
                    );
                }
            }
        }
        // Enumeration law: outer slots 0..ntiles decode to distinct (br,bc),
        // and every present coordinate is reachable exactly once.
        let mut seen = std::collections::HashSet::new();
        for slot in 0..m.ntiles() as u32 {
            assert!(seen.insert(m.outer_decode(slot)), "duplicate outer decode");
        }
        // Inner layout total-order walk covers BB addresses once.
        let inner = Dense::row([B, B]);
        let (mut n, mut a) = (0usize, inner.address_range().map(|range| range.least));
        while let Some(x) = a {
            n += 1;
            a = inner.next_addr(&x);
        }
        assert_eq!(n, BB);
    }

    #[test]
    fn tiled_forward_matches_dense_oracle() {
        let (rows, cols, t) = (64usize, 96usize, 32usize);
        let mut rng = Rng::new(11);
        let coords: Vec<(u32, u32, f32)> = (0..300)
            .map(|_| {
                (
                    rng.uniform_below(rows as u64) as u32,
                    rng.uniform_below(cols as u64) as u32,
                    rng.next_normal() * 0.1,
                )
            })
            .collect();
        let m = TiledMat::from_coords(rows, cols, &coords);
        let d = dense_from(&m, rows, cols);
        let x: Vec<f32> = (0..cols * t).map(|_| rng.next_normal()).collect();
        // oracle: dense matmul, feature-major
        let mut y_ref = vec![0.0f32; rows * t];
        for r in 0..rows {
            for c in 0..cols {
                let w = d[r * cols + c];
                if w != 0.0 {
                    for k in 0..t {
                        y_ref[r * t + k] += w * x[c * t + k];
                    }
                }
            }
        }
        let mut y_s = vec![0.0f32; rows * t];
        m.forward_scalar(&x, &mut y_s, t);
        let mut y_v = vec![0.0f32; rows * t];
        m.forward_add(&x, &mut y_v, t);
        for i in 0..y_ref.len() {
            assert!((y_ref[i] - y_s[i]).abs() < 1e-4, "scalar mismatch at {i}");
            assert!((y_ref[i] - y_v[i]).abs() < 1e-4, "kernel mismatch at {i}");
        }
    }

    #[test]
    fn tiled_forward_realizes_prime_context_as_a_whole_edge_tile() {
        let (rows, cols, logical) = (16usize, 16usize, 19usize);
        let t = padded_token_extent(logical);
        let coords = vec![(0u32, 0u32, 2.0f32), (8, 8, -0.5)];
        let m = TiledMat::from_coords(rows, cols, &coords);
        let mut x = vec![0.0f32; cols * t];
        for c in 0..cols {
            for token in 0..logical {
                x[c * t + token] = (c * logical + token) as f32 * 0.01;
            }
        }
        let mut expected = vec![0.0f32; rows * t];
        m.forward_scalar(&x, &mut expected, t);
        let mut actual = vec![0.0f32; rows * t];
        m.forward_add(&x, &mut actual, t);
        assert_eq!(actual, expected);
        for r in 0..rows {
            assert!(actual[r * t + logical..(r + 1) * t]
                .iter()
                .all(|&v| v == 0.0));
        }
    }

    #[test]
    fn tiled_backward_matches_dense_oracle() {
        // Prime logical T is represented by one complete padded edge tile.
        let (rows, cols, logical) = (32usize, 40usize, 17usize);
        let t = padded_token_extent(logical);
        let mut rng = Rng::new(13);
        let coords: Vec<(u32, u32, f32)> = (0..150)
            .map(|_| {
                (
                    rng.uniform_below(rows as u64) as u32,
                    rng.uniform_below(cols as u64) as u32,
                    rng.next_normal() * 0.1,
                )
            })
            .collect();
        let m = TiledMat::from_coords(rows, cols, &coords);
        let d = dense_from(&m, rows, cols);
        let mut x = vec![0.0f32; cols * t];
        let mut dy = vec![0.0f32; rows * t];
        for c in 0..cols {
            for token in 0..logical {
                x[c * t + token] = rng.next_normal();
            }
        }
        for r in 0..rows {
            for token in 0..logical {
                dy[r * t + token] = rng.next_normal();
            }
        }
        let mut dx_ref = vec![0.0f32; cols * t];
        for r in 0..rows {
            for c in 0..cols {
                let w = d[r * cols + c];
                if w != 0.0 {
                    for k in 0..t {
                        dx_ref[c * t + k] += w * dy[r * t + k];
                    }
                }
            }
        }
        let mut gv = vec![0.0f32; m.val.len()];
        let mut dx = vec![0.0f32; cols * t];
        m.backward(&mut gv, &x, &dy, &mut dx, t);
        for i in 0..dx_ref.len() {
            assert!((dx_ref[i] - dx[i]).abs() < 1e-4, "dx mismatch at {i}");
        }
        // spot-check one gradient block against the definition
        if m.ntiles() > 0 {
            let (br, ti) = (0..m.brows)
                .find_map(|br| {
                    let lo = m.rowptr[br] as usize;
                    if lo < m.rowptr[br + 1] as usize {
                        Some((br, lo))
                    } else {
                        None
                    }
                })
                .unwrap();
            let bc = m.colidx[ti] as usize;
            for r in 0..B {
                for c in 0..B {
                    let mut acc = 0.0f32;
                    for k in 0..t {
                        acc += dy[(br * B + r) * t + k] * x[(bc * B + c) * t + k];
                    }
                    assert!((gv[ti * BB + r * B + c] - acc).abs() < 1e-4);
                }
            }
        }
    }
}
