//! Fibered KV store: the array's **value domain is tiles**, not floats.
//!
//! A layout over tile coordinates whose element type is a slab newtype means
//! indexing gives you a fiber — never an offset, never a bare pointer, never
//! a raw `&[f32]` that could be the wrong operand in the wrong orientation.
//!
//! ```text
//!   Array<KvTileStore, KSlab>   index [_, kt] -> &KSlab   (B-format [d][key])
//!   Array<KvTileStore, VSlab>   index [_, kt] -> &VSlab   (row-major [key][d])
//!   QPanel                       index qs      -> &QSliver (A-format [d][row])
//! ```
//!
//! `KSlab` and `VSlab` are *different types* holding the same element count,
//! because the score microkernel wants `[d][key]` and the PV microkernel
//! wants `[key][d]`. The measured 1.5x penalty for swapping them is now a
//! compile error instead of a benchmark result.
//!
//! The tile layout underneath is the same `Dense`/`Nest`/`PagedRowTile`
//! algebra; paging is over tile slots, so a page is `PAGE_TILES` fibers.

use numerical_layout::{
    AddressRange, Array, Dense, Index, Layout, MajorOrientation, PagedRow,
    RectilinearLayout,
};

/// Keys per tile (microkernel NR).
pub const NR: usize = 16;
/// Query rows per sliver (microkernel MR).
pub const MR: usize = 6;
/// Tile slots per page.
pub const PAGE_TILES: usize = 4;

// =========================================================================
// The value domain: fibers
// =========================================================================

/// B-format key tile: interior is `[d][key]`, so `row(d)` is 16 contiguous
/// keys — the two vector loads the score microkernel issues per `d` step.
///
/// `N` is `d_head * NR`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct KSlab<const N: usize>([f32; N]);

impl<const N: usize> Default for KSlab<N> {
    fn default() -> Self {
        Self([0.0; N])
    }
}

impl<const N: usize> KSlab<N> {
    /// The layout this fiber's interior implements. The newtype is the
    /// static face of exactly this map; `layout_agrees` proves they agree.
    pub fn fiber_layout(d_head: usize) -> Dense<2> {
        Dense::column([d_head, NR])
    }

    /// Build from logical `(d, key) -> value`.
    pub fn from_fn(d_head: usize, mut f: impl FnMut(usize, usize) -> f32) -> Self {
        debug_assert_eq!(N, d_head * NR);
        let mut buf = [0.0f32; N];
        for d in 0..d_head {
            for c in 0..NR {
                buf[d * NR + c] = f(d, c);
            }
        }
        Self(buf)
    }

    /// The 16 keys' components at depth `d`. The microkernel's B operand.
    #[inline]
    pub fn depth_row(&self, d: usize) -> &[f32; NR] {
        let start = d * NR;
        self.0[start..start + NR].try_into().expect("slab row")
    }

    /// Raw base for intrinsic loads. Callers stay inside this fiber.
    #[inline]
    pub fn as_ptr(&self) -> *const f32 {
        self.0.as_ptr()
    }
}

/// Row-major value tile: interior is `[key][d]`, so `key_row(c)` is one
/// key's `d_head` components — what the PV microkernel streams while
/// broadcasting `p`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct VSlab<const N: usize>([f32; N]);

impl<const N: usize> Default for VSlab<N> {
    fn default() -> Self {
        Self([0.0; N])
    }
}

impl<const N: usize> VSlab<N> {
    /// V's interior is the *other* orientation. Same Rust type as K's
    /// layout (`Dense<2>`) — which is why the newtype, not the layout,
    /// is what keeps the two operands apart at compile time.
    pub fn fiber_layout(d_head: usize) -> Dense<2> {
        Dense::row([d_head, NR])
    }

    pub fn from_fn(d_head: usize, mut f: impl FnMut(usize, usize) -> f32) -> Self {
        debug_assert_eq!(N, d_head * NR);
        let mut buf = [0.0f32; N];
        for c in 0..NR {
            for d in 0..d_head {
                buf[c * d_head + d] = f(d, c);
            }
        }
        Self(buf)
    }

    /// One key's full depth vector. The PV microkernel's B operand.
    #[inline]
    pub fn key_row(&self, c: usize, d_head: usize) -> &[f32] {
        &self.0[c * d_head..(c + 1) * d_head]
    }

    #[inline]
    pub fn as_ptr(&self) -> *const f32 {
        self.0.as_ptr()
    }
}

/// A-format query sliver: interior is `[d][row]`, so the 6 broadcasts at
/// depth `d` read one contiguous line.
///
/// `N` is `d_head * MR`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct QSliver<const N: usize>([f32; N]);

impl<const N: usize> Default for QSliver<N> {
    fn default() -> Self {
        Self([0.0; N])
    }
}

impl<const N: usize> QSliver<N> {
    /// A-format: `[d][row]`, MR rows per sliver.
    pub fn fiber_layout(d_head: usize) -> Dense<2> {
        Dense::column([d_head, MR])
    }

    pub fn from_fn(d_head: usize, mut f: impl FnMut(usize, usize) -> f32) -> Self {
        debug_assert_eq!(N, d_head * MR);
        let mut buf = [0.0f32; N];
        for d in 0..d_head {
            for r in 0..MR {
                buf[d * MR + r] = f(d, r);
            }
        }
        Self(buf)
    }

    /// The 6 query rows' components at depth `d`.
    #[inline]
    pub fn depth_row(&self, d: usize) -> &[f32; MR] {
        let start = d * MR;
        self.0[start..start + MR].try_into().expect("sliver row")
    }

    #[inline]
    pub fn as_ptr(&self) -> *const f32 {
        self.0.as_ptr()
    }
}

// =========================================================================
// The layout: over TILE coordinates, elements are fibers
// =========================================================================

macro_rules! fiber_layout {
    ($name:ident, $inner:ty) => {
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct $name(pub $inner);

        impl Layout<2> for $name {
            type Address = <$inner as Layout<2>>::Address;
            type LogicalForm = <$inner as Layout<2>>::LogicalForm;
            #[inline]
            fn logical_shape(&self) -> Index<2> {
                self.0.logical_shape()
            }
            #[inline]
            fn block_extent(&self) -> Index<2> {
                self.0.block_extent()
            }
            #[inline]
            fn logical_form(&self) -> Self::LogicalForm {
                self.0.logical_form()
            }
            #[inline]
            fn compare_index(&self, l: &Index<2>, r: &Index<2>) -> std::cmp::Ordering {
                self.0.compare_index(l, r)
            }
            #[inline]
            fn to_address(&self, i: Index<2>) -> Option<Self::Address> {
                self.0.to_address(i)
            }
            #[inline]
            fn to_index(&self, a: &Self::Address) -> Index<2> {
                self.0.to_index(a)
            }
            #[inline]
            fn address_range(&self) -> Option<AddressRange<Self::Address>> {
                self.0.address_range()
            }
            #[inline]
            fn next_addr(&self, a: &Self::Address) -> Option<Self::Address> {
                self.0.next_addr(a)
            }
            #[inline]
            fn prev_addr(&self, a: &Self::Address) -> Option<Self::Address> {
                self.0.prev_addr(a)
            }
            #[inline]
            fn seek_ge_from(
                &self,
                f: Index<2>,
                h: Option<&Self::Address>,
            ) -> Option<(Index<2>, Self::Address)> {
                self.0.seek_ge_from(f, h)
            }
            #[inline]
            fn seek_le_from(
                &self,
                f: Index<2>,
                h: Option<&Self::Address>,
            ) -> Option<(Index<2>, Self::Address)> {
                self.0.seek_le_from(f, h)
            }
            #[inline]
            fn address_pop_count(&self, r: &AddressRange<Self::Address>) -> usize {
                self.0.address_pop_count(r)
            }
            #[inline]
            fn affine_address_shift(&self, a: &Self::Address, d: isize) -> Option<Self::Address> {
                self.0.affine_address_shift(a, d)
            }
            #[inline]
            fn address_rank(&self, a: &Self::Address) -> Option<usize> {
                self.0.address_rank(a)
            }
        }

        impl RectilinearLayout<2> for $name {
            #[inline]
            fn major_orientation(&self) -> MajorOrientation {
                self.0.major_orientation()
            }
            #[inline]
            fn rectilinear_shape(&self) -> Index<2> {
                self.0.rectilinear_shape()
            }
        }
    };
}

/// One page's tile slots: `PAGE_TILES` fibers along the token axis.
fiber_layout!(PageOfTiles, Dense<2>);
/// The store: pages of tile slots, paged along the token axis. Pages are
/// flat runs of fibers (the tile IS the element), so this is `PagedRow`,
/// not the `*Tile` variant — that one wants blocked chunks.
fiber_layout!(TileStore, PagedRow<PageOfTiles, 2>);

pub fn page_of_tiles() -> PageOfTiles {
    PageOfTiles(Dense::row([1usize, PAGE_TILES]))
}

/// Tile-coordinate store for `n_ctx` tokens: `n_ctx / NR` tile slots,
/// grouped `PAGE_TILES` per page.
pub fn tile_store(n_ctx: usize) -> TileStore {
    assert_eq!(n_ctx % (NR * PAGE_TILES), 0, "context must fill whole pages");
    let n_pages = n_ctx / (NR * PAGE_TILES);
    TileStore(PagedRow::new(vec![page_of_tiles(); n_pages]).expect("tile store"))
}

/// K side: array of B-format fibers over the paged tile layout.
pub type KStore<const N: usize> = Array<TileStore, KSlab<N>, 2>;
/// V side: array of row-major fibers over the same tile layout.
pub type VStore<const N: usize> = Array<TileStore, VSlab<N>, 2>;

/// Build the K store from flat row-major K. The orientation flip lives in
/// `KSlab::from_fn`; the layout places the fibers.
pub fn build_k_store<const N: usize>(k: &[f32], n_ctx: usize, d_head: usize) -> KStore<N> {
    Array::from_index_fn(tile_store(n_ctx), |[_, kt]| {
        KSlab::<N>::from_fn(d_head, |d, c| k[(kt * NR + c) * d_head + d])
    })
    .expect("K store")
}

/// Build the V store from flat row-major V.
pub fn build_v_store<const N: usize>(v: &[f32], n_ctx: usize, d_head: usize) -> VStore<N> {
    Array::from_index_fn(tile_store(n_ctx), |[_, kt]| {
        VSlab::<N>::from_fn(d_head, |d, c| v[(kt * NR + c) * d_head + d])
    })
    .expect("V store")
}

/// Query panel: one A-format sliver per 6-row strip. Plain vector; the
/// query axis has no paging.
pub fn build_q_panel<const N: usize>(
    q: &[f32],
    n_ctx: usize,
    d_head: usize,
) -> Vec<QSliver<N>> {
    let strips = n_ctx.div_ceil(MR);
    (0..strips)
        .map(|qs| {
            QSliver::<N>::from_fn(d_head, |d, r| {
                let row = qs * MR + r;
                if row < n_ctx {
                    q[row * d_head + d]
                } else {
                    0.0
                }
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: usize = 8;
    const KN: usize = D * NR;
    const QN: usize = D * MR;

    #[test]
    fn store_yields_fibers_not_floats() {
        let n_ctx = NR * PAGE_TILES * 2; // two pages
        let k: Vec<f32> = (0..n_ctx * D).map(|i| i as f32).collect();
        let store = build_k_store::<KN>(&k, n_ctx, D);
        // index by TILE coordinate; the value is a fiber
        let slab: &KSlab<KN> = store.get([0, 3]).expect("tile 3");
        // fiber interior is [d][key]
        for d in 0..D {
            let row = slab.depth_row(d);
            for c in 0..NR {
                assert_eq!(row[c], k[(3 * NR + c) * D + d]);
            }
        }
    }

    #[test]
    fn k_and_v_fibers_are_distinct_types_with_distinct_interiors() {
        let n_ctx = NR * PAGE_TILES;
        let data: Vec<f32> = (0..n_ctx * D).map(|i| i as f32).collect();
        let ks = build_k_store::<KN>(&data, n_ctx, D);
        let vs = build_v_store::<KN>(&data, n_ctx, D);
        let kslab = ks.get([0, 1]).unwrap();
        let vslab = vs.get([0, 1]).unwrap();
        // same logical content
        for d in 0..D {
            for c in 0..NR {
                assert_eq!(kslab.depth_row(d)[c], vslab.key_row(c, D)[d]);
            }
        }
        // different storage order — the per-operand orientation, as types
        let kflat: &[f32] = unsafe { std::slice::from_raw_parts(kslab.as_ptr(), KN) };
        let vflat: &[f32] = unsafe { std::slice::from_raw_parts(vslab.as_ptr(), KN) };
        assert_ne!(kflat, vflat);
    }

    #[test]
    fn q_sliver_packs_a_format() {
        let n_ctx = 24usize;
        let q: Vec<f32> = (0..n_ctx * D).map(|i| i as f32).collect();
        let panel = build_q_panel::<QN>(&q, n_ctx, D);
        assert_eq!(panel.len(), 4);
        let s = &panel[1];
        for d in 0..D {
            let row = s.depth_row(d);
            for r in 0..MR {
                assert_eq!(row[r], q[(MR + r) * D + d]);
            }
        }
    }

    /// The newtype and the layout are the same map. If this fails, the
    /// static face and the dynamic face have diverged and the newtype is
    /// lying about what it holds.
    #[test]
    fn kslab_interior_agrees_with_its_fiber_layout() {
        let layout = KSlab::<KN>::fiber_layout(D);
        let slab = KSlab::<KN>::from_fn(D, |d, c| (d * 100 + c) as f32);
        let flat: &[f32] = unsafe { std::slice::from_raw_parts(slab.as_ptr(), KN) };
        for d in 0..D {
            for c in 0..NR {
                let address = layout.to_address([d, c]).expect("manifest");
                let ordinal = layout.address_rank(&address).expect("flat");
                assert_eq!(flat[ordinal], (d * 100 + c) as f32, "K at (d={d}, c={c})");
            }
        }
    }

    #[test]
    fn vslab_interior_agrees_with_its_fiber_layout() {
        let layout = VSlab::<KN>::fiber_layout(D);
        let slab = VSlab::<KN>::from_fn(D, |d, c| (d * 100 + c) as f32);
        let flat: &[f32] = unsafe { std::slice::from_raw_parts(slab.as_ptr(), KN) };
        for d in 0..D {
            for c in 0..NR {
                let address = layout.to_address([d, c]).expect("manifest");
                let ordinal = layout.address_rank(&address).expect("flat");
                assert_eq!(flat[ordinal], (d * 100 + c) as f32, "V at (d={d}, c={c})");
            }
        }
    }

    #[test]
    fn qsliver_interior_agrees_with_its_fiber_layout() {
        let layout = QSliver::<QN>::fiber_layout(D);
        let sliver = QSliver::<QN>::from_fn(D, |d, r| (d * 100 + r) as f32);
        let flat: &[f32] = unsafe { std::slice::from_raw_parts(sliver.as_ptr(), QN) };
        for d in 0..D {
            for r in 0..MR {
                let address = layout.to_address([d, r]).expect("manifest");
                let ordinal = layout.address_rank(&address).expect("flat");
                assert_eq!(flat[ordinal], (d * 100 + r) as f32, "Q at (d={d}, r={r})");
            }
        }
    }

    /// The two fiber layouts are the SAME Rust type, so only the newtype
    /// separates the operands. This test documents the hole the newtype
    /// plugs: nothing here is a type error.
    #[test]
    fn fiber_layouts_are_indistinguishable_by_type() {
        let k: Dense<2> = KSlab::<KN>::fiber_layout(D);
        let v: Dense<2> = VSlab::<KN>::fiber_layout(D);
        assert_ne!(k, v, "different maps");
        // ...yet interchangeable as values: the descriptor cannot protect
        // the microkernel. `KSlab` vs `VSlab` is what does.
        let _either: [Dense<2>; 2] = [k, v];
    }

    #[test]
    fn paged_tile_store_has_one_slot_per_tile() {
        let n_ctx = NR * PAGE_TILES * 3;
        let store = tile_store(n_ctx);
        assert_eq!(store.logical_shape(), [1, n_ctx / NR]);
    }
}

// =========================================================================
// Triply-nested operand layouts: Page ⊗ Row ⊗ Col (K) / Page ⊗ Row ⊗ Row (V)
// =========================================================================
//
// The BLIS panel structure as a composed layout expression:
//
//   K store: Row ⊗ Tile_page(Row) ⊗ Tile_NR(Col)
//            ^-- tile grid          ^-- page of tiles  ^-- B-format slab
//            outermost: which page   middle: which tile  innermost: column-major
//
//   V store: Row ⊗ Tile_page(Row) ⊗ Tile_NR(Row)
//            same structure, different innermost orientation
//
// The innermost orientation difference (Col vs Row) is the per-operand
// asymmetry from the 2×2 experiment — now in the type.

use numerical_layout::Nest;

/// K store layout: depth-2 Nest = Row(pages) ⊗ Row(tiles/page) ⊗ Col(d,NR).
/// This IS `Row ⊗ Tile(Row) ⊗ Tile(Col)`.
pub type KStoreLayout = Nest<Dense<2>, Nest<Dense<2>, Dense<2>, 2>, 2>;

/// V store layout: same structure, innermost Row instead of Col.
pub type VStoreLayout = Nest<Dense<2>, Nest<Dense<2>, Dense<2>, 2>, 2>;

/// Build the K store layout: n_pages pages, PAGE_TILES tiles/page, Col slab.
pub fn k_store_layout(d_head: usize, n_ctx: usize) -> KStoreLayout {
    assert_eq!(n_ctx % (NR * PAGE_TILES), 0);
    let n_pages = n_ctx / (NR * PAGE_TILES);
    let slab = Dense::column([d_head, NR]); // innermost: Col
    let page_grid = Dense::row([1usize, PAGE_TILES]);
    let page = Nest::new(page_grid, slab.block_extent(), slab)
        .expect("K page: grid × slab");
    let store_grid = Dense::row([1usize, n_pages]);
    Nest::new(store_grid, page.block_extent(), page)
        .expect("K store: pages × page")
}

/// Build the V store layout: same structure, Row slab.
pub fn v_store_layout(d_head: usize, n_ctx: usize) -> VStoreLayout {
    assert_eq!(n_ctx % (NR * PAGE_TILES), 0);
    let n_pages = n_ctx / (NR * PAGE_TILES);
    let slab = Dense::row([d_head, NR]); // innermost: Row (the OTHER one)
    let page_grid = Dense::row([1usize, PAGE_TILES]);
    let page = Nest::new(page_grid, slab.block_extent(), slab)
        .expect("V page: grid × slab");
    let store_grid = Dense::row([1usize, n_pages]);
    Nest::new(store_grid, page.block_extent(), page)
        .expect("V store: pages × page")
}

/// Build K Array over the triply-nested layout.
pub fn build_k_nested(k: &[f32], n_ctx: usize, d_head: usize) -> Array<KStoreLayout, f32, 2> {
    let layout = k_store_layout(d_head, n_ctx);
    Array::from_index_fn(layout, |[d, token]| k[token * d_head + d])
        .expect("K nested array")
}

/// Build V Array over the triply-nested layout.
pub fn build_v_nested(v: &[f32], n_ctx: usize, d_head: usize) -> Array<VStoreLayout, f32, 2> {
    let layout = v_store_layout(d_head, n_ctx);
    Array::from_index_fn(layout, |[d, token]| v[token * d_head + d])
        .expect("V nested array")
}

// =========================================================================
// Q panel as a nested layout: the BLIS A-panel complement to the K B-panel
// =========================================================================
//
// BLIS packs A and B as COMPLEMENTARY micro-panels:
//   A (Q): [d_head][MR] per strip — broadcasts   (Col at leaf, MR wide)
//   B (K): [d_head][NR] per tile  — vector loads  (Col at leaf, NR wide)
//
// Same structure: depth-outer, tile-inner, column-major leaf.
// Different widths: MR=6 (broadcasts, 6 FMA) vs NR=16 (loads, 2 ymm).
// The ratio MR:NR = 6:16 comes from the register file: 12 acc ymm,
// 6 broadcast slots, 2 load ports → 12 FMA / 8 loads → FMA-bound.
//
// The layout expressions make the complement explicit:
//   Q: Dense::row([1, n_strips]) ⊗ Dense::column([d_head, MR])
//   K: Dense::row([1, n_pages]) ⊗ Dense::row([1, PAGE_TILES]) ⊗ Dense::column([d_head, NR])
//      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
//      same structure (row of tiles), different leaf width and depth

/// Q panel layout: row of column-major slivers.
pub type QPanelLayout = Nest<Dense<2>, Dense<2>, 2>;

pub fn q_panel_layout(d_head: usize, n_ctx: usize) -> QPanelLayout {
    let n_strips = n_ctx.div_ceil(MR);
    let sliver = Dense::column([d_head, MR]); // A-format: Col leaf
    let grid = Dense::row([1usize, n_strips]);
    Nest::new(grid, sliver.block_extent(), sliver)
        .expect("Q panel layout")
}

/// Build Q as a nested Array. The layout IS the A-format pack.
pub fn build_q_nested(q: &[f32], n_ctx: usize, d_head: usize) -> Array<QPanelLayout, f32, 2> {
    let layout = q_panel_layout(d_head, n_ctx);
    Array::from_index_fn(layout, |[d, row]| {
        if row < n_ctx { q[row * d_head + d] } else { 0.0 }
    }).expect("Q panel array")
}
