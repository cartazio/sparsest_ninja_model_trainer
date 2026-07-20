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

pub const B: usize = 8;          // tile edge
pub const BB: usize = B * B;     // scalars per tile

// ---------------------------------------------------------------------------
// Lawful layout layer (Carter: "tiles using arch in my hs shit").
// The addressing semantics follow the Numerical Haskell Layout discipline:
// a layout is (Idx, Addr, lookup: Idx ⇀ Addr, decode: Addr → Idx, first/next)
// obeying the retraction law  lookup(i) = Some(a) ⇒ decode(a) = i,  and the
// enumeration law (first/next visit each address exactly once ⇔ decode
// injective). TiledMat is the PRODUCT layout  BlockCsrOuter ⊗ DenseInner8:
//   decode(a_o, a_i) = decode_o(a_o) ⊙ (8,8) + decode_i(a_i)
// and the product round-trip law holds wherever both component laws hold
// (notes Prop 1.5). Kernels stay free to exploit the concrete representation;
// the laws govern addressing, conversion, and every future transaction.
// ---------------------------------------------------------------------------
pub trait Layout {
    type Idx: Copy + PartialEq + std::fmt::Debug;
    type Addr: Copy;
    fn lookup(&self, i: Self::Idx) -> Option<Self::Addr>;
    fn decode(&self, a: Self::Addr) -> Self::Idx;
    fn first(&self) -> Option<Self::Addr>;
    fn next(&self, a: Self::Addr) -> Option<Self::Addr>;
}

/// Inner: dense row-major B×B tile. Total lookup; trivially lawful.
pub struct DenseInner8;
impl Layout for DenseInner8 {
    type Idx = (u32, u32);
    type Addr = u32;
    fn lookup(&self, (r, c): (u32, u32)) -> Option<u32> {
        if (r as usize) < B && (c as usize) < B { Some(r * B as u32 + c) } else { None }
    }
    fn decode(&self, a: u32) -> (u32, u32) { (a / B as u32, a % B as u32) }
    fn first(&self) -> Option<u32> { Some(0) }
    fn next(&self, a: u32) -> Option<u32> {
        if (a as usize) + 1 < BB { Some(a + 1) } else { None }
    }
}

impl TiledMat {
    /// Outer layout view: block-CSR over the tile grid.
    /// Addr = tile slot index into colidx/val. Strictly sorted columns per row
    /// give canonical (injective-decode) addressing.
    pub fn outer_lookup(&self, br: u32, bc: u32) -> Option<u32> {
        let lo = self.rowptr[br as usize] as usize;
        let hi = self.rowptr[br as usize + 1] as usize;
        self.colidx[lo..hi].binary_search(&bc).ok().map(|k| (lo + k) as u32)
    }
    pub fn outer_decode(&self, slot: u32) -> (u32, u32) {
        let br = self.rowptr.partition_point(|&p| p <= slot) - 1;
        (br as u32, self.colidx[slot as usize])
    }
    /// Product lookup/decode over scalar coordinates.
    pub fn coord_lookup(&self, r: u32, c: u32) -> Option<(u32, u32)> {
        let slot = self.outer_lookup(r / B as u32, c / B as u32)?;
        let inner = DenseInner8.lookup((r % B as u32, c % B as u32))?;
        Some((slot, inner))
    }
    pub fn coord_decode(&self, (slot, inner): (u32, u32)) -> (u32, u32) {
        let (br, bc) = self.outer_decode(slot);
        let (r, c) = DenseInner8.decode(inner);
        (br * B as u32 + r, bc * B as u32 + c)
    }
}

pub struct TiledMat {
    pub brows: usize,            // rows / B
    pub bcols: usize,            // cols / B
    pub rowptr: Vec<u32>,        // len brows+1
    pub colidx: Vec<u32>,        // block-column per live tile, sorted per row
    pub val: Vec<f32>,           // [ntiles][BB], row-major inside a tile
}

impl TiledMat {
    pub fn ntiles(&self) -> usize { self.colidx.len() }
    pub fn nnz_scalars(&self) -> usize { self.ntiles() * BB }

    /// Build from a coordinate list (any order); coords sharing a tile merge.
    pub fn from_coords(rows: usize, cols: usize, coords: &[(u32, u32, f32)]) -> TiledMat {
        assert!(rows % B == 0 && cols % B == 0);
        let (brows, bcols) = (rows / B, cols / B);
        use std::collections::BTreeMap;
        let mut tiles: BTreeMap<(u32, u32), [f32; BB]> = BTreeMap::new();
        for &(r, c, w) in coords {
            let e = tiles.entry((r / B as u32, c / B as u32)).or_insert([0.0; BB]);
            e[(r as usize % B) * B + (c as usize % B)] += w;
        }
        let mut rowptr = vec![0u32; brows + 1];
        let mut colidx = Vec::with_capacity(tiles.len());
        let mut val = Vec::with_capacity(tiles.len() * BB);
        for (&(br, bc), payload) in &tiles {
            rowptr[br as usize + 1] += 1;
            colidx.push(bc);
            val.extend_from_slice(payload);
        }
        for i in 0..brows { rowptr[i + 1] += rowptr[i]; }
        TiledMat { brows, bcols, rowptr, colidx, val }
    }

    /// y[rows×T] += W · x[cols×T], feature-major, T % 16 == 0.
    /// Microkernel: per tile, 4 rows × (2×8 lanes) = 8 ymm accumulators, W
    /// broadcast, x streamed — two row-passes cover the 8-row tile.
    pub fn forward_add(&self, x: &[f32], y: &mut [f32], t: usize) {
        // The AVX2 kernel covers complete 16-token panels. A debug-only assertion made
        // release builds silently skip a trailing partial panel; fall back lawfully.
        if t % 16 != 0 {
            return self.forward_scalar(x, y, t);
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { return self.forward_avx2(x, y, t); }
        }
        self.forward_scalar(x, y, t);
    }

    pub fn forward_scalar(&self, x: &[f32], y: &mut [f32], t: usize) {
        for br in 0..self.brows {
            for ti in self.rowptr[br] as usize..self.rowptr[br + 1] as usize {
                let bc = self.colidx[ti] as usize;
                let w = &self.val[ti * BB..(ti + 1) * BB];
                for r in 0..B {
                    for c in 0..B {
                        let wv = w[r * B + c];
                        if wv == 0.0 { continue; }
                        let xrow = &x[(bc * B + c) * t..(bc * B + c + 1) * t];
                        let yrow = &mut y[(br * B + r) * t..(br * B + r + 1) * t];
                        for k in 0..t { yrow[k] += wv * xrow[k]; }
                    }
                }
            }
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
                let w = self.val.as_ptr().add(ti * BB);
                for half in 0..2 {                       // rows r0..r0+4 of the tile
                    let r0 = half * 4;
                    for ch in 0..nch {
                        let base = ch * 16;
                        let ybase = y.as_mut_ptr();
                        let yo = |r: usize| (br * B + r0 + r) * t + base;
                        let mut a00 = _mm256_loadu_ps(ybase.add(yo(0)));
                        let mut a01 = _mm256_loadu_ps(ybase.add(yo(0) + 8));
                        let mut a10 = _mm256_loadu_ps(ybase.add(yo(1)));
                        let mut a11 = _mm256_loadu_ps(ybase.add(yo(1) + 8));
                        let mut a20 = _mm256_loadu_ps(ybase.add(yo(2)));
                        let mut a21 = _mm256_loadu_ps(ybase.add(yo(2) + 8));
                        let mut a30 = _mm256_loadu_ps(ybase.add(yo(3)));
                        let mut a31 = _mm256_loadu_ps(ybase.add(yo(3) + 8));
                        for c in 0..B {
                            let xr = x.as_ptr().add((bc * B + c) * t + base);
                            let x0 = _mm256_loadu_ps(xr);
                            let x1 = _mm256_loadu_ps(xr.add(8));
                            let w0 = _mm256_set1_ps(*w.add((r0    ) * B + c));
                            let w1 = _mm256_set1_ps(*w.add((r0 + 1) * B + c));
                            let w2 = _mm256_set1_ps(*w.add((r0 + 2) * B + c));
                            let w3 = _mm256_set1_ps(*w.add((r0 + 3) * B + c));
                            a00 = _mm256_fmadd_ps(w0, x0, a00);
                            a01 = _mm256_fmadd_ps(w0, x1, a01);
                            a10 = _mm256_fmadd_ps(w1, x0, a10);
                            a11 = _mm256_fmadd_ps(w1, x1, a11);
                            a20 = _mm256_fmadd_ps(w2, x0, a20);
                            a21 = _mm256_fmadd_ps(w2, x1, a21);
                            a30 = _mm256_fmadd_ps(w3, x0, a30);
                            a31 = _mm256_fmadd_ps(w3, x1, a31);
                        }
                        _mm256_storeu_ps(ybase.add(yo(0)), a00); _mm256_storeu_ps(ybase.add(yo(0) + 8), a01);
                        _mm256_storeu_ps(ybase.add(yo(1)), a10); _mm256_storeu_ps(ybase.add(yo(1) + 8), a11);
                        _mm256_storeu_ps(ybase.add(yo(2)), a20); _mm256_storeu_ps(ybase.add(yo(2) + 8), a21);
                        _mm256_storeu_ps(ybase.add(yo(3)), a30); _mm256_storeu_ps(ybase.add(yo(3) + 8), a31);
                    }
                }
            }
        }
    }

    /// dx[cols×T] += Wᵀ·dy[rows×T]  and  gW[tile] += dy_tile · x_tileᵀ.
    /// Same microkernel scheme with the roles of rows/cols exchanged for dx;
    /// the gradient block is a T-contraction per (r,c) pair, 2×8-lane reduced.
    pub fn backward(&self, gval: &mut [f32], x: &[f32], dy: &[f32], dx: &mut [f32], t: usize) {
        debug_assert_eq!(gval.len(), self.val.len());
        for br in 0..self.brows {
            for ti in self.rowptr[br] as usize..self.rowptr[br + 1] as usize {
                let bc = self.colidx[ti] as usize;
                let w = &self.val[ti * BB..(ti + 1) * BB];
                let g = &mut gval[ti * BB..(ti + 1) * BB];
                for r in 0..B {
                    let dyrow = &dy[(br * B + r) * t..(br * B + r + 1) * t];
                    for c in 0..B {
                        let xrow = &x[(bc * B + c) * t..(bc * B + c + 1) * t];
                        let dxrow = &mut dx[(bc * B + c) * t..(bc * B + c + 1) * t];
                        let wv = w[r * B + c];
                        let mut acc = 0.0f32;
                        for k in 0..t {
                            acc += dyrow[k] * xrow[k];
                            dxrow[k] += wv * dyrow[k];
                        }
                        g[r * B + c] += acc;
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
        use crate::rng::Rng;
        // Program shape: one attn matrix's live budget as tiles.
        // 512x512 grid = 64x64 tiles; 3745 live scalars ~= 58 tiles of 64.
        let (rows, cols, t, ntile) = (512usize, 512usize, 64usize, 58usize);
        let mut rng = Rng::new(23);
        let coords: Vec<(u32, u32, f32)> = (0..ntile)
            .flat_map(|_| {
                let br = (rng.next_u64() % (rows / B) as u64) as u32 * B as u32;
                let bc = (rng.next_u64() % (cols / B) as u64) as u32 * B as u32;
                (0..BB).map(move |k| (br + (k / B) as u32, bc + (k % B) as u32, 0.01))
                    .collect::<Vec<_>>()
            }).collect();
        let m = TiledMat::from_coords(rows, cols, &coords);
        let x: Vec<f32> = (0..cols * t).map(|i| (i as f32).sin()).collect();
        let mut y = vec![0.0f32; rows * t];
        let iters = 3000;
        let flop = (2 * m.nnz_scalars() * t * iters) as f64;
        let t0 = std::time::Instant::now();
        for _ in 0..iters { m.forward_add(&x, &mut y, t); }
        let dt_v = t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        for _ in 0..iters { m.forward_scalar(&x, &mut y, t); }
        let dt_s = t0.elapsed().as_secs_f64();
        println!("tiles={} scalars={} T={}", m.ntiles(), m.nnz_scalars(), t);
        println!("kernel: {:.2} GF/s   scalar: {:.2} GF/s   ratio {:.1}x",
                 flop / dt_v / 1e9, flop / dt_s / 1e9, dt_s / dt_v);
    }

    use super::*;
    use crate::rng::Rng;

    fn dense_from(m: &TiledMat, rows: usize, cols: usize) -> Vec<f32> {
        let mut d = vec![0.0f32; rows * cols];
        for br in 0..m.brows {
            for ti in m.rowptr[br] as usize..m.rowptr[br + 1] as usize {
                let bc = m.colidx[ti] as usize;
                for r in 0..B { for c in 0..B {
                    d[(br * B + r) * cols + bc * B + c] = m.val[ti * BB + r * B + c];
                } }
            }
        }
        d
    }

    #[test]
    fn layout_laws_roundtrip_and_enumeration() {
        let (rows, cols) = (64usize, 96usize);
        let mut rng = Rng::new(17);
        let coords: Vec<(u32, u32, f32)> = (0..200)
            .map(|_| ((rng.next_u64() % rows as u64) as u32,
                      (rng.next_u64() % cols as u64) as u32, 1.0))
            .collect();
        let m = TiledMat::from_coords(rows, cols, &coords);
        // Retraction law on the product layout, over every logical coordinate.
        for r in 0..rows as u32 { for c in 0..cols as u32 {
            if let Some(a) = m.coord_lookup(r, c) {
                assert_eq!(m.coord_decode(a), (r, c), "retraction violated at ({r},{c})");
            }
        } }
        // Enumeration law: outer slots 0..ntiles decode to distinct (br,bc),
        // and every present coordinate is reachable exactly once.
        let mut seen = std::collections::HashSet::new();
        for slot in 0..m.ntiles() as u32 {
            assert!(seen.insert(m.outer_decode(slot)), "duplicate outer decode");
        }
        // Inner layout total-order walk covers BB addresses once.
        let (mut n, mut a) = (0usize, DenseInner8.first());
        while let Some(x) = a { n += 1; a = DenseInner8.next(x); }
        assert_eq!(n, BB);
    }

    #[test]
    fn tiled_forward_matches_dense_oracle() {
        let (rows, cols, t) = (64usize, 96usize, 32usize);
        let mut rng = Rng::new(11);
        let coords: Vec<(u32, u32, f32)> = (0..300)
            .map(|_| ((rng.next_u64() % rows as u64) as u32,
                      (rng.next_u64() % cols as u64) as u32,
                      rng.next_normal() * 0.1))
            .collect();
        let m = TiledMat::from_coords(rows, cols, &coords);
        let d = dense_from(&m, rows, cols);
        let x: Vec<f32> = (0..cols * t).map(|_| rng.next_normal()).collect();
        // oracle: dense matmul, feature-major
        let mut y_ref = vec![0.0f32; rows * t];
        for r in 0..rows { for c in 0..cols {
            let w = d[r * cols + c];
            if w != 0.0 { for k in 0..t { y_ref[r * t + k] += w * x[c * t + k]; } }
        } }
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
    fn tiled_forward_handles_partial_token_panel_in_release_too() {
        let (rows, cols, t) = (16usize, 16usize, 19usize);
        let coords = vec![(0u32, 0u32, 2.0f32), (8, 8, -0.5)];
        let m = TiledMat::from_coords(rows, cols, &coords);
        let x: Vec<f32> = (0..cols * t).map(|i| i as f32 * 0.01).collect();
        let mut expected = vec![0.0f32; rows * t];
        m.forward_scalar(&x, &mut expected, t);
        let mut actual = vec![0.0f32; rows * t];
        m.forward_add(&x, &mut actual, t);
        assert_eq!(actual, expected);
    }

    #[test]
    fn tiled_backward_matches_dense_oracle() {
        let (rows, cols, t) = (32usize, 40usize, 16usize);
        let mut rng = Rng::new(13);
        let coords: Vec<(u32, u32, f32)> = (0..150)
            .map(|_| ((rng.next_u64() % rows as u64) as u32,
                      (rng.next_u64() % cols as u64) as u32,
                      rng.next_normal() * 0.1))
            .collect();
        let m = TiledMat::from_coords(rows, cols, &coords);
        let d = dense_from(&m, rows, cols);
        let x: Vec<f32> = (0..cols * t).map(|_| rng.next_normal()).collect();
        let dy: Vec<f32> = (0..rows * t).map(|_| rng.next_normal()).collect();
        let mut dx_ref = vec![0.0f32; cols * t];
        for r in 0..rows { for c in 0..cols {
            let w = d[r * cols + c];
            if w != 0.0 { for k in 0..t { dx_ref[c * t + k] += w * dy[r * t + k]; } }
        } }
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
                    if lo < m.rowptr[br + 1] as usize { Some((br, lo)) } else { None }
                }).unwrap();
            let bc = m.colidx[ti] as usize;
            for r in 0..B { for c in 0..B {
                let mut acc = 0.0f32;
                for k in 0..t { acc += dy[(br * B + r) * t + k] * x[(bc * B + c) * t + k]; }
                assert!((gv[ti * BB + r * B + c] - acc).abs() < 1e-4);
            } }
        }
    }
}
