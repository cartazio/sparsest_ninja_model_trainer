//! The KV store as a newtype fiber tower.
//!
//! Each nesting level gets its own type. The composition is the same
//! `Dense`/`Nest`/`PagedRowTile` algebra underneath, but the newtype at each
//! level names the fiber, so a function that consumes a tile slab cannot be
//! handed a page, and the microkernel's contract is visible in its signature.
//!
//! ```text
//!   KvSlab   = Dense::column([d_head, NR])      B-format tile: [d][key]
//!   KvPage   = Nest<Dense::row, KvSlab>          PAGE_TILES slabs
//!   KvStore  = PagedRowTile<KvPage>              pages, allocated per page
//! ```
//!
//! Logical index throughout is `[d, token]`. Nothing in the kernel computes
//! an offset: it asks the layout.

use numerical_layout::{
    AddressRange, Dense, Index, Layout, MajorOrientation, Nest, PagedRowTile,
    RectilinearLayout,
};

/// Delegate `Layout` and `RectilinearLayout` through a single-field newtype.
/// This is the fibering mechanism: a new type per level, zero runtime cost,
/// every level still a lawful layout.
macro_rules! fiber {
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
            fn to_address(&self, index: Index<2>) -> Option<Self::Address> {
                self.0.to_address(index)
            }
            #[inline]
            fn to_index(&self, address: &Self::Address) -> Index<2> {
                self.0.to_index(address)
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
                from: Index<2>,
                hint: Option<&Self::Address>,
            ) -> Option<(Index<2>, Self::Address)> {
                self.0.seek_ge_from(from, hint)
            }
            #[inline]
            fn seek_le_from(
                &self,
                from: Index<2>,
                hint: Option<&Self::Address>,
            ) -> Option<(Index<2>, Self::Address)> {
                self.0.seek_le_from(from, hint)
            }
            #[inline]
            fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
                self.0.address_pop_count(range)
            }
            #[inline]
            fn affine_address_shift(
                &self,
                a: &Self::Address,
                d: isize,
            ) -> Option<Self::Address> {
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

/// Keys per tile (the microkernel's NR).
pub const NR: usize = 16;
/// Tiles per page.
pub const PAGE_TILES: usize = 4;

// ---- the tower ----------------------------------------------------------

fiber!(KvSlab, Dense<2>);
fiber!(KvPage, Nest<Dense<2>, KvSlab, 2>);
fiber!(KvStore, PagedRowTile<KvPage, 2>);

/// B-format tile: logical `[d, key]`, column-major so `d` is the slow axis
/// and a tile's storage is `[d][0..NR]` — exactly what the score
/// microkernel's two vector loads want.
pub fn kv_slab(d_head: usize) -> KvSlab {
    KvSlab(Dense::column([d_head, NR]))
}

/// A page: PAGE_TILES slabs stacked along the token axis.
pub fn kv_page(d_head: usize) -> KvPage {
    let slab = kv_slab(d_head);
    let grid = Dense::row([1usize, PAGE_TILES]);
    KvPage(Nest::new(grid, slab.block_extent(), slab).expect("page nest well-formed"))
}

/// The store: `n_pages` pages, paged along the token axis.
pub fn kv_store(d_head: usize, n_ctx: usize) -> KvStore {
    assert_eq!(n_ctx % (NR * PAGE_TILES), 0, "context must fill whole pages");
    let n_pages = n_ctx / (NR * PAGE_TILES);
    let pages = vec![kv_page(d_head); n_pages];
    KvStore(PagedRowTile::new(pages).expect("paged store well-formed"))
}

/// V-side tile: logical `[d, key]` but row-major, so storage is `[key][d]` —
/// what the PV microkernel wants (broadcast p, stream a V row). Same fiber
/// tower, one orientation flipped: the per-operand asymmetry as types.
pub fn v_slab(d_head: usize) -> KvSlab {
    KvSlab(Dense::row([d_head, NR]))
}

pub fn v_page(d_head: usize) -> KvPage {
    let slab = v_slab(d_head);
    let grid = Dense::row([1usize, PAGE_TILES]);
    KvPage(Nest::new(grid, slab.block_extent(), slab).expect("page nest well-formed"))
}

pub fn v_store(d_head: usize, n_ctx: usize) -> KvStore {
    assert_eq!(n_ctx % (NR * PAGE_TILES), 0);
    let n_pages = n_ctx / (NR * PAGE_TILES);
    KvStore(PagedRowTile::new(vec![v_page(d_head); n_pages]).expect("paged store well-formed"))
}
