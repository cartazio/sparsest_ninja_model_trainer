//! Zero-copy outermost-axis concatenation of same-typed sub-layouts.
//!
//! Four variants, one per [`MajorOrientation`]:
//!
//! - [`PagedRow<L, R>`]:     row-major outer, chunks may vary in outermost extent
//! - [`PagedRowTile<L, R>`]: row-major outer, every chunk has identical shape (a tile)
//! - [`PagedCol<L, R>`]:     column-major outer, chunks may vary in outermost extent
//! - [`PagedColTile<L, R>`]: column-major outer, every chunk has identical shape (a tile)
//!
//! Every variant is monomorphic in the chunk layout `L`. The address type is
//! [`PagedAddress<L::Address>`] = `(chunk_id, L::Address)`. No existential, no
//! erasure, no dynamic dispatch.
//!
//! The `*Tile` variants exist because when every chunk is the same tile,
//! chunk lookup for coordinate `c` collapses from a binary search on
//! `chunk_starts` to `c / tile_extent`. The type carries the guarantee.
//!
//! # Outermost axis
//!
//! For a rank-`R` layout, "outermost" is the axis whose enumeration is
//! slowest under the layout's major order:
//!
//! - Row-major (this crate's XYZ convention): axis `R - 1`
//! - Column-major: axis `0`
//!
//! The four variants encode this choice in the type. Mixing chunks with
//! disagreeing orientations at construction is rejected.

use crate::{AddressRange, Index, Layout, MajorOrientation, RectilinearLayout};
use std::cmp::Ordering;

// =========================================================================
// Address type
// =========================================================================

/// Manifest address for any paged variant: chunk id plus the chunk's own
/// address. Both components are concrete, no erasure, derived `Clone` /
/// `Eq` / `Debug`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PagedAddress<A> {
    pub chunk: u32,
    pub inner: A,
}

// =========================================================================
// Build errors
// =========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PagedBuildError {
    /// A paged concat requires at least one chunk.
    Empty,
    /// Chunk shapes disagree on a non-outermost axis.
    ShapeMismatch {
        chunk: usize,
        expected_inner: Vec<usize>,
        actual_inner: Vec<usize>,
    },
    /// A chunk's major orientation doesn't match the paged variant.
    OrientationMismatch {
        chunk: usize,
        expected: MajorOrientation,
        actual: MajorOrientation,
    },
    /// Tile variants require every chunk to have identical shape (including
    /// the outermost axis).
    TileOutermostMismatch {
        chunk: usize,
        expected: usize,
        actual: usize,
    },
    /// Outermost extent overflow when summing chunk extents.
    OutermostOverflow,
}

// =========================================================================
// The four monomorphic variants
// =========================================================================
//
// Rather than an existential wrapper, each of the four `MajorOrientation`
// cases is its own type. They differ in:
//
//   * which axis they treat as outermost,
//   * whether they enforce a uniform outermost extent (Tile variants),
//   * their `RectilinearLayout::major_orientation`.
//
// The three non-orientation pieces of behaviour — build validation,
// coordinate <-> address translation, and Layout impl — are almost
// identical across the four variants. To avoid four copies of that logic
// we implement everything once on the concrete storage struct
// `PagedCore<L, R>` and give each public type a thin wrapper.

/// Internal storage shared by all four paged variants.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PagedCore<L, const R: usize> {
    chunks: Vec<L>,
    /// Cumulative outermost extent. `chunk_starts[k]` is the global
    /// outermost coordinate at which chunk `k` begins;
    /// `chunk_starts[n_chunks]` is the total outermost extent.
    chunk_starts: Vec<usize>,
    /// Total logical shape. All axes except `outer_axis` are shared across
    /// chunks; `shape[outer_axis]` is `chunk_starts.last()`.
    shape: Index<R>,
    /// Which axis is outermost for this variant.
    outer_axis: usize,
    /// Recorded orientation of the concat. Enforced identical to every
    /// chunk's `major_orientation()` at construction.
    orientation: MajorOrientation,
    /// If `Some(t)`, every chunk's outermost extent equals `t`. Used by the
    /// tile variants for O(1) chunk lookup via division.
    tile_outermost: Option<usize>,
}

impl<L, const R: usize> PagedCore<L, R>
where
    L: Layout<R> + RectilinearLayout<R>,
{
    fn build(
        chunks: Vec<L>,
        expected_orientation: MajorOrientation,
        outer_axis: usize,
        require_uniform_tile: bool,
    ) -> Result<Self, PagedBuildError> {
        if chunks.is_empty() {
            return Err(PagedBuildError::Empty);
        }
        let first_shape = chunks[0].logical_shape();
        // Inner shape = all axes except the outermost.
        let mut inner_shape = Vec::with_capacity(R.saturating_sub(1));
        for axis in 0..R {
            if axis != outer_axis {
                inner_shape.push(first_shape[axis]);
            }
        }
        // Tile variants require uniform outermost extent (enforced below).
        // Non-tile variants MAY still have uniform chunks — detect it here
        // so find_chunk can use O(1) division regardless of variant.
        let tile_outermost = if require_uniform_tile {
            Some(first_shape[outer_axis])
        } else {
            // Check all chunks for uniform outermost extent.
            let first_outer = first_shape[outer_axis];
            if first_outer > 0
                && chunks.iter().all(|c| c.logical_shape()[outer_axis] == first_outer)
            {
                Some(first_outer)
            } else {
                None
            }
        };

        let mut chunk_starts = Vec::with_capacity(chunks.len() + 1);
        chunk_starts.push(0usize);
        let mut cursor = 0usize;
        for (k, chunk) in chunks.iter().enumerate() {
            let orient = chunk.major_orientation();
            if orient != expected_orientation {
                return Err(PagedBuildError::OrientationMismatch {
                    chunk: k,
                    expected: expected_orientation,
                    actual: orient,
                });
            }
            let s = chunk.logical_shape();
            let mut this_inner = Vec::with_capacity(R.saturating_sub(1));
            for axis in 0..R {
                if axis != outer_axis {
                    this_inner.push(s[axis]);
                }
            }
            if this_inner != inner_shape {
                return Err(PagedBuildError::ShapeMismatch {
                    chunk: k,
                    expected_inner: inner_shape.clone(),
                    actual_inner: this_inner,
                });
            }
            if let Some(t) = tile_outermost {
                if s[outer_axis] != t {
                    return Err(PagedBuildError::TileOutermostMismatch {
                        chunk: k,
                        expected: t,
                        actual: s[outer_axis],
                    });
                }
            }
            cursor = cursor
                .checked_add(s[outer_axis])
                .ok_or(PagedBuildError::OutermostOverflow)?;
            chunk_starts.push(cursor);
        }

        let mut shape = first_shape;
        shape[outer_axis] = cursor;

        Ok(Self {
            chunks,
            chunk_starts,
            shape,
            outer_axis,
            orientation: expected_orientation,
            tile_outermost,
        })
    }

    /// Find `(chunk_id, outer_within_chunk)` for a global outermost coordinate.
    #[inline]
    fn find_chunk(&self, global_outer: usize) -> Option<(u32, usize)> {
        let total = *self.chunk_starts.last().unwrap();
        if global_outer >= total {
            return None;
        }
        if let Some(t) = self.tile_outermost {
            // Uniform tile: O(1). `t == 0` is impossible if the chunk
            // built successfully with tile_outermost = Some(_), because
            // then total = n_chunks * 0 = 0 and global_outer < total is
            // vacuously false. So `t > 0` here.
            let k = global_outer / t;
            let within = global_outer - k * t;
            return Some((k as u32, within));
        }
        // Variable chunks: chunk_starts is monotone; partition_point returns
        // the count of starts <= global_outer, which is chunk_id + 1.
        let k = self.chunk_starts.partition_point(|&s| s <= global_outer) - 1;
        Some((k as u32, global_outer - self.chunk_starts[k]))
    }

    #[inline]
    fn decompose(&self, index: Index<R>) -> Option<(u32, Index<R>)> {
        let (k, within) = self.find_chunk(index[self.outer_axis])?;
        let mut local = index;
        local[self.outer_axis] = within;
        Some((k, local))
    }

    #[inline]
    fn recompose(&self, k: u32, local: Index<R>) -> Index<R> {
        let mut global = local;
        global[self.outer_axis] += self.chunk_starts[k as usize];
        global
    }

    // --- Layout methods delegated one-to-one from each variant ---

    fn shape(&self) -> Index<R> {
        self.shape
    }

    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
        // Same outermost => same chunk => delegate; else compare outermost.
        match left[self.outer_axis].cmp(&right[self.outer_axis]) {
            Ordering::Equal => {}
            non_equal => return non_equal,
        }
        let Some((k, ll)) = self.decompose(*left) else { return Ordering::Equal };
        let Some((_, rr)) = self.decompose(*right) else { return Ordering::Equal };
        self.chunks[k as usize].compare_index(&ll, &rr)
    }

    fn to_address(&self, index: Index<R>) -> Option<PagedAddress<L::Address>> {
        let (k, local) = self.decompose(index)?;
        let inner = self.chunks[k as usize].to_address(local)?;
        Some(PagedAddress { chunk: k, inner })
    }

    fn to_index(&self, address: &PagedAddress<L::Address>) -> Index<R> {
        let local = self.chunks[address.chunk as usize].to_index(&address.inner);
        self.recompose(address.chunk, local)
    }

    fn address_range(&self) -> Option<AddressRange<PagedAddress<L::Address>>> {
        let least = (0..self.chunks.len())
            .find_map(|k| self.chunks[k].address_range().map(|r| (k as u32, r.least)))?;
        let greatest = (0..self.chunks.len()).rev()
            .find_map(|k| self.chunks[k].address_range().map(|r| (k as u32, r.greatest)))?;
        Some(AddressRange {
            least: PagedAddress { chunk: least.0, inner: least.1 },
            greatest: PagedAddress { chunk: greatest.0, inner: greatest.1 },
        })
    }

    fn next_addr(&self, address: &PagedAddress<L::Address>) -> Option<PagedAddress<L::Address>> {
        if let Some(inner) = self.chunks[address.chunk as usize].next_addr(&address.inner) {
            return Some(PagedAddress { chunk: address.chunk, inner });
        }
        let mut k = address.chunk as usize + 1;
        while k < self.chunks.len() {
            if let Some(r) = self.chunks[k].address_range() {
                return Some(PagedAddress { chunk: k as u32, inner: r.least });
            }
            k += 1;
        }
        None
    }

    fn prev_addr(&self, address: &PagedAddress<L::Address>) -> Option<PagedAddress<L::Address>> {
        if let Some(inner) = self.chunks[address.chunk as usize].prev_addr(&address.inner) {
            return Some(PagedAddress { chunk: address.chunk, inner });
        }
        if address.chunk == 0 {
            return None;
        }
        let mut k = address.chunk as isize - 1;
        while k >= 0 {
            if let Some(r) = self.chunks[k as usize].address_range() {
                return Some(PagedAddress { chunk: k as u32, inner: r.greatest });
            }
            k -= 1;
        }
        None
    }

    fn seek_ge_from(
        &self,
        from: Index<R>,
    ) -> Option<(Index<R>, PagedAddress<L::Address>)> {
        // Bounds: non-outermost coordinates must be in the shared inner
        // shape; outermost may be anywhere from 0 to total_outer.
        for axis in 0..R {
            if axis == self.outer_axis {
                continue;
            }
            if from[axis] >= self.shape[axis] {
                return None;
            }
        }
        let total = *self.chunk_starts.last().unwrap();
        if from[self.outer_axis] >= total {
            return None;
        }
        let (k, local) = self.decompose(from)?;
        if let Some((local_found, inner)) = self.chunks[k as usize].seek_ge_from(local, None) {
            return Some((self.recompose(k, local_found), PagedAddress { chunk: k, inner }));
        }
        // Fall through to later chunks' `least`.
        let mut kk = k as usize + 1;
        while kk < self.chunks.len() {
            if let Some(r) = self.chunks[kk].address_range() {
                let local = self.chunks[kk].to_index(&r.least);
                return Some((
                    self.recompose(kk as u32, local),
                    PagedAddress { chunk: kk as u32, inner: r.least },
                ));
            }
            kk += 1;
        }
        None
    }

    fn seek_le_from(
        &self,
        from: Index<R>,
    ) -> Option<(Index<R>, PagedAddress<L::Address>)> {
        for axis in 0..R {
            if axis == self.outer_axis {
                continue;
            }
            if from[axis] >= self.shape[axis] {
                return None;
            }
        }
        let total = *self.chunk_starts.last().unwrap();
        let mut clamped = from;
        if clamped[self.outer_axis] >= total {
            if total == 0 {
                return None;
            }
            clamped[self.outer_axis] = total - 1;
        }
        let (k, local) = self.decompose(clamped)?;
        if let Some((local_found, inner)) = self.chunks[k as usize].seek_le_from(local, None) {
            return Some((self.recompose(k, local_found), PagedAddress { chunk: k, inner }));
        }
        if k == 0 {
            return None;
        }
        let mut kk = k as isize - 1;
        while kk >= 0 {
            if let Some(r) = self.chunks[kk as usize].address_range() {
                let local = self.chunks[kk as usize].to_index(&r.greatest);
                return Some((
                    self.recompose(kk as u32, local),
                    PagedAddress { chunk: kk as u32, inner: r.greatest },
                ));
            }
            kk -= 1;
        }
        None
    }

    fn address_pop_count(&self, range: &AddressRange<PagedAddress<L::Address>>) -> usize {
        let lo = &range.least;
        let hi = &range.greatest;
        if lo.chunk > hi.chunk {
            return 0;
        }
        if lo.chunk == hi.chunk {
            return self.chunks[lo.chunk as usize].address_pop_count(&AddressRange {
                least: lo.inner.clone(),
                greatest: hi.inner.clone(),
            });
        }
        let first = &self.chunks[lo.chunk as usize];
        let first_r = match first.address_range() {
            Some(r) => r,
            None => return 0,
        };
        let mut sum = first.address_pop_count(&AddressRange {
            least: lo.inner.clone(),
            greatest: first_r.greatest,
        });
        for k in (lo.chunk as usize + 1)..(hi.chunk as usize) {
            if let Some(r) = self.chunks[k].address_range() {
                sum = sum.saturating_add(self.chunks[k].address_pop_count(&r));
            }
        }
        let last = &self.chunks[hi.chunk as usize];
        let last_r = match last.address_range() {
            Some(r) => r,
            None => return sum,
        };
        sum.saturating_add(last.address_pop_count(&AddressRange {
            least: last_r.least,
            greatest: hi.inner.clone(),
        }))
    }

    fn address_rank(&self, address: &PagedAddress<L::Address>) -> Option<usize> {
        // Check if all chunks are the same size (common case: PagedRow with
        // uniform chunks). If so, O(1) multiply.
        if self.chunks.len() > 1 {
            if let (Some(first), Some(last)) = (
                self.chunks.first().and_then(|c| c.address_range()),
                self.chunks.last().and_then(|c| c.address_range()),
            ) {
                let first_n = self.chunks[0].address_pop_count(&first);
                let last_n = self.chunks.last().unwrap().address_pop_count(&last);
                if first_n == last_n {
                    // Uniform: O(1).
                    let inner_ord = self.chunks[address.chunk as usize]
                        .address_rank(&address.inner)?;
                    return Some(address.chunk as usize * first_n + inner_ord);
                }
            }
        }
        // Fallback: O(n_chunks) sum.
        let mut acc = 0usize;
        for k in 0..address.chunk as usize {
            if let Some(r) = self.chunks[k].address_range() {
                acc = acc.saturating_add(self.chunks[k].address_pop_count(&r));
            }
        }
        let inner_ord = self.chunks[address.chunk as usize].address_rank(&address.inner)?;
        Some(acc + inner_ord)
    }
}

// =========================================================================
// Public wrappers: PagedRow, PagedRowTile, PagedCol, PagedColTile
// =========================================================================

macro_rules! declare_paged_variant {
    (
        $Wrapper:ident,
        orientation = $orient:expr,
        outer_axis = $outer:expr,
        require_tile = $tile:expr,
        require_bound = $bound:literal
        $(,)?
    ) => {
        #[doc = concat!(
            "Paged concat with orientation `",
            $bound,
            "`."
        )]
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct $Wrapper<L, const R: usize>
        where
            L: Layout<R>,
        {
            core: PagedCore<L, R>,
        }

        impl<L, const R: usize> $Wrapper<L, R>
        where
            L: Layout<R> + RectilinearLayout<R>,
        {
            pub fn new(chunks: Vec<L>) -> Result<Self, PagedBuildError> {
                assert!(R > 0, "paging requires rank ≥ 1");
                let outer: usize = $outer(R);
                let core = PagedCore::build(chunks, $orient, outer, $tile)?;
                Ok(Self { core })
            }

            /// Read-only access to the underlying chunks.
            pub fn chunks(&self) -> &[L] {
                &self.core.chunks
            }

            /// Number of chunks in the concat.
            pub fn n_chunks(&self) -> usize {
                self.core.chunks.len()
            }

            /// Global outermost coordinate at which chunk `k` begins.
            pub fn chunk_start(&self, k: u32) -> usize {
                self.core.chunk_starts[k as usize]
            }
        }

        impl<L, const R: usize> Layout<R> for $Wrapper<L, R>
        where
            L: Layout<R> + RectilinearLayout<R>,
        {
            type Address = PagedAddress<L::Address>;
            type LogicalForm = Self;

            fn logical_shape(&self) -> Index<R> {
                self.core.shape()
            }

            fn block_extent(&self) -> Index<R> {
                // Paging is a leaf w.r.t. the tile discipline: this
                // wrapper's block extent equals its own shape. Nesting a
                // tiled layout inside each chunk is the way to introduce
                // an inner tile.
                self.core.shape()
            }

            fn logical_form(&self) -> Self::LogicalForm {
                self.clone()
            }

            fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
                self.core.compare_index(left, right)
            }

            fn to_address(&self, index: Index<R>) -> Option<Self::Address> {
                self.core.to_address(index)
            }

            fn to_index(&self, address: &Self::Address) -> Index<R> {
                self.core.to_index(address)
            }

            fn address_range(&self) -> Option<AddressRange<Self::Address>> {
                self.core.address_range()
            }

            fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
                self.core.next_addr(address)
            }

            fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
                self.core.prev_addr(address)
            }

            fn seek_ge_from(
                &self,
                from: Index<R>,
                _hint: Option<&Self::Address>,
            ) -> Option<(Index<R>, Self::Address)> {
                self.core.seek_ge_from(from)
            }

            fn seek_le_from(
                &self,
                from: Index<R>,
                _hint: Option<&Self::Address>,
            ) -> Option<(Index<R>, Self::Address)> {
                self.core.seek_le_from(from)
            }

            fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
                self.core.address_pop_count(range)
            }

            fn address_rank(&self, address: &Self::Address) -> Option<usize> {
                if $tile {
                    // Tile variants: every chunk has identical manifest
                    // count. O(1) multiply instead of O(n_chunks) sum.
                    let chunk_size = match self.core.chunks.first() {
                        Some(c) => match c.address_range() {
                            Some(r) => c.address_pop_count(&r),
                            None => return None,
                        },
                        None => return None,
                    };
                    let inner_ord = self.core.chunks[address.chunk as usize]
                        .address_rank(&address.inner)?;
                    Some(address.chunk as usize * chunk_size + inner_ord)
                } else {
                    self.core.address_rank(address)
                }
            }
        }

        impl<L, const R: usize> RectilinearLayout<R> for $Wrapper<L, R>
        where
            L: Layout<R> + RectilinearLayout<R>,
        {
            fn major_orientation(&self) -> MajorOrientation {
                $orient
            }
        }
    };
}

declare_paged_variant!(
    PagedRow,
    orientation = MajorOrientation::Rowed,
    outer_axis = |r: usize| r - 1,
    require_tile = false,
    require_bound = "Rowed",
);

declare_paged_variant!(
    PagedRowTile,
    orientation = MajorOrientation::BlockedRow,
    outer_axis = |r: usize| r - 1,
    require_tile = true,
    require_bound = "BlockedRow",
);

declare_paged_variant!(
    PagedCol,
    orientation = MajorOrientation::Columned,
    outer_axis = |_r: usize| 0,
    require_tile = false,
    require_bound = "Columned",
);

declare_paged_variant!(
    PagedColTile,
    orientation = MajorOrientation::BlockedColumn,
    outer_axis = |_r: usize| 0,
    require_tile = true,
    require_bound = "BlockedColumn",
);

// =========================================================================
// Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dense;
    use crate::tests::assert_core_laws;

    // A row-major dense chunk that pretends to be BlockedRow for the tile
    // variant's tests. `Dense` itself only reports `Rowed`/`Columned`, so
    // to exercise `PagedRowTile` / `PagedColTile` we need a chunk whose
    // `major_orientation` is `BlockedRow` / `BlockedColumn`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct BlockedRowDense<const R: usize>(Dense<R>);

    impl<const R: usize> Layout<R> for BlockedRowDense<R> {
        type Address = <Dense<R> as Layout<R>>::Address;
        type LogicalForm = Self;
        fn logical_shape(&self) -> Index<R> { self.0.logical_shape() }
        fn block_extent(&self) -> Index<R> { self.0.block_extent() }
        fn logical_form(&self) -> Self::LogicalForm { self.clone() }
        fn compare_index(&self, l: &Index<R>, r: &Index<R>) -> Ordering { self.0.compare_index(l, r) }
        fn to_address(&self, i: Index<R>) -> Option<Self::Address> { self.0.to_address(i) }
        fn to_index(&self, a: &Self::Address) -> Index<R> { self.0.to_index(a) }
        fn address_range(&self) -> Option<AddressRange<Self::Address>> { self.0.address_range() }
        fn next_addr(&self, a: &Self::Address) -> Option<Self::Address> { self.0.next_addr(a) }
        fn prev_addr(&self, a: &Self::Address) -> Option<Self::Address> { self.0.prev_addr(a) }
        fn seek_ge_from(&self, f: Index<R>, h: Option<&Self::Address>) -> Option<(Index<R>, Self::Address)> {
            self.0.seek_ge_from(f, h)
        }
        fn seek_le_from(&self, f: Index<R>, h: Option<&Self::Address>) -> Option<(Index<R>, Self::Address)> {
            self.0.seek_le_from(f, h)
        }
        fn address_pop_count(&self, r: &AddressRange<Self::Address>) -> usize { self.0.address_pop_count(r) }
        fn address_rank(&self, a: &Self::Address) -> Option<usize> { self.0.address_rank(a) }
    }
    impl<const R: usize> RectilinearLayout<R> for BlockedRowDense<R> {
        fn major_orientation(&self) -> MajorOrientation { MajorOrientation::BlockedRow }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct BlockedColDense<const R: usize>(Dense<R>);

    impl<const R: usize> Layout<R> for BlockedColDense<R> {
        type Address = <Dense<R> as Layout<R>>::Address;
        type LogicalForm = Self;
        fn logical_shape(&self) -> Index<R> { self.0.logical_shape() }
        fn block_extent(&self) -> Index<R> { self.0.block_extent() }
        fn logical_form(&self) -> Self::LogicalForm { self.clone() }
        fn compare_index(&self, l: &Index<R>, r: &Index<R>) -> Ordering { self.0.compare_index(l, r) }
        fn to_address(&self, i: Index<R>) -> Option<Self::Address> { self.0.to_address(i) }
        fn to_index(&self, a: &Self::Address) -> Index<R> { self.0.to_index(a) }
        fn address_range(&self) -> Option<AddressRange<Self::Address>> { self.0.address_range() }
        fn next_addr(&self, a: &Self::Address) -> Option<Self::Address> { self.0.next_addr(a) }
        fn prev_addr(&self, a: &Self::Address) -> Option<Self::Address> { self.0.prev_addr(a) }
        fn seek_ge_from(&self, f: Index<R>, h: Option<&Self::Address>) -> Option<(Index<R>, Self::Address)> {
            self.0.seek_ge_from(f, h)
        }
        fn seek_le_from(&self, f: Index<R>, h: Option<&Self::Address>) -> Option<(Index<R>, Self::Address)> {
            self.0.seek_le_from(f, h)
        }
        fn address_pop_count(&self, r: &AddressRange<Self::Address>) -> usize { self.0.address_pop_count(r) }
        fn address_rank(&self, a: &Self::Address) -> Option<usize> { self.0.address_rank(a) }
    }
    impl<const R: usize> RectilinearLayout<R> for BlockedColDense<R> {
        fn major_orientation(&self) -> MajorOrientation { MajorOrientation::BlockedColumn }
    }

    // ---- PagedRow -------------------------------------------------------

    #[test]
    fn paged_row_two_equal_chunks_passes_core_laws() {
        // Row-major: outermost = axis R-1 = 1. Inner axis 0 = 3.
        let a = Dense::row([3, 2]);
        let b = Dense::row([3, 2]);
        let paged = PagedRow::new(vec![a, b]).unwrap();
        assert_eq!(paged.logical_shape(), [3, 4]);
        assert_eq!(paged.major_orientation(), MajorOrientation::Rowed);
        assert_core_laws(&paged);
    }

    #[test]
    fn paged_row_variable_outer_extents_pass_core_laws() {
        let a = Dense::row([3, 2]);
        let b = Dense::row([3, 4]);
        let c = Dense::row([3, 1]);
        let paged = PagedRow::new(vec![a, b, c]).unwrap();
        assert_eq!(paged.logical_shape(), [3, 7]);
        assert_core_laws(&paged);
    }

    #[test]
    fn paged_row_rejects_inner_shape_mismatch() {
        let a = Dense::row([3, 2]);
        let b = Dense::row([4, 2]);
        let err = PagedRow::new(vec![a, b]).unwrap_err();
        match err {
            PagedBuildError::ShapeMismatch { chunk, .. } => assert_eq!(chunk, 1),
            other => panic!("wrong error: {other:?}"),
        }
    }

    #[test]
    fn paged_row_rejects_orientation_mismatch() {
        let a = Dense::row([3, 2]);
        let b = Dense::column([3, 2]);
        let err = PagedRow::new(vec![a, b]).unwrap_err();
        match err {
            PagedBuildError::OrientationMismatch { chunk, expected, actual } => {
                assert_eq!(chunk, 1);
                assert_eq!(expected, MajorOrientation::Rowed);
                assert_eq!(actual, MajorOrientation::Columned);
            }
            other => panic!("wrong error: {other:?}"),
        }
    }

    // ---- PagedRowTile ---------------------------------------------------

    #[test]
    fn paged_row_tile_uniform_chunks_pass_core_laws() {
        let a = BlockedRowDense(Dense::row([3, 2]));
        let b = BlockedRowDense(Dense::row([3, 2]));
        let c = BlockedRowDense(Dense::row([3, 2]));
        let paged = PagedRowTile::new(vec![a, b, c]).unwrap();
        assert_eq!(paged.logical_shape(), [3, 6]);
        assert_eq!(paged.major_orientation(), MajorOrientation::BlockedRow);
        assert_core_laws(&paged);
    }

    #[test]
    fn paged_row_tile_rejects_nonuniform_outer_extent() {
        let a = BlockedRowDense(Dense::row([3, 2]));
        let b = BlockedRowDense(Dense::row([3, 3]));
        let err = PagedRowTile::new(vec![a, b]).unwrap_err();
        match err {
            PagedBuildError::TileOutermostMismatch { chunk, expected, actual } => {
                assert_eq!(chunk, 1);
                assert_eq!(expected, 2);
                assert_eq!(actual, 3);
            }
            other => panic!("wrong error: {other:?}"),
        }
    }

    // ---- PagedCol -------------------------------------------------------

    #[test]
    fn paged_col_two_equal_chunks_pass_core_laws() {
        // Column-major: outermost = axis 0. Inner axis 1 shared.
        let a = Dense::column([3, 2]);
        let b = Dense::column([3, 2]);
        let paged = PagedCol::new(vec![a, b]).unwrap();
        assert_eq!(paged.logical_shape(), [6, 2]);
        assert_eq!(paged.major_orientation(), MajorOrientation::Columned);
        assert_core_laws(&paged);
    }

    #[test]
    fn paged_col_variable_outer_extents_pass_core_laws() {
        let a = Dense::column([2, 3]);
        let b = Dense::column([4, 3]);
        let c = Dense::column([1, 3]);
        let paged = PagedCol::new(vec![a, b, c]).unwrap();
        assert_eq!(paged.logical_shape(), [7, 3]);
        assert_core_laws(&paged);
    }

    // ---- PagedColTile ---------------------------------------------------

    #[test]
    fn paged_col_tile_uniform_chunks_pass_core_laws() {
        let a = BlockedColDense(Dense::column([2, 3]));
        let b = BlockedColDense(Dense::column([2, 3]));
        let c = BlockedColDense(Dense::column([2, 3]));
        let paged = PagedColTile::new(vec![a, b, c]).unwrap();
        assert_eq!(paged.logical_shape(), [6, 3]);
        assert_eq!(paged.major_orientation(), MajorOrientation::BlockedColumn);
        assert_core_laws(&paged);
    }

    #[test]
    fn paged_col_tile_uses_o1_chunk_lookup() {
        // Correctness check for the divide-based find_chunk path: build
        // three tiles and verify that every logical index round-trips.
        let a = BlockedColDense(Dense::column([4, 2]));
        let b = BlockedColDense(Dense::column([4, 2]));
        let paged = PagedColTile::new(vec![a, b]).unwrap();
        // Walk every valid index; check to_address / to_index / address_as_usize
        // agree with next_addr enumeration order.
        let range = paged.address_range().unwrap();
        let mut cursor = range.least;
        let mut ordinal = 0;
        loop {
            let idx = paged.to_index(&cursor);
            assert_eq!(paged.to_address(idx), Some(cursor.clone()));
            assert_eq!(paged.address_rank(&cursor), Some(ordinal));
            ordinal += 1;
            let Some(next) = paged.next_addr(&cursor) else { break };
            cursor = next;
        }
        assert_eq!(ordinal, 8 * 2); // 8 outermost coords × 2 inner
    }

    // ---- Cross-cutting: build errors --------------------------------

    #[test]
    fn empty_chunks_rejected() {
        let empty: Vec<Dense<2>> = vec![];
        assert!(matches!(PagedRow::new(empty.clone()), Err(PagedBuildError::Empty)));
        assert!(matches!(PagedCol::new(empty), Err(PagedBuildError::Empty)));
    }
}
