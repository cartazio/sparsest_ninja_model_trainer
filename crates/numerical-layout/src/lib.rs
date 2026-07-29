//! Address-centric layout algebra for sparse and tiled ML storage.
//!
//! Logical coordinates, representation-owned addresses, traversal, storage,
//! and residency are deliberately separate. Coordinates use Carter's XYZ
//! convention: dimension zero is `x`; row order makes `x` innermost.

mod allocation;
mod buffer;
mod csc;
mod csr;
mod dense;
mod nest;
mod padded;
mod padded_dense;
mod paged;
pub mod slice;
mod tiled;

use std::cmp::Ordering;
use std::fmt::Debug;

pub use allocation::{
    AffineView, AllocateLayout, AllocatedFormat, AllocationError, CompiledAffineRun, StridedIter,
    StridedValues,
};
pub use buffer::{Array, BufferRef, FlatBuffer, StaticPagedStorage};
pub use csc::{Csc, CscAddress, CscBuildError, CscIndex, EmptyColumnRun};
pub use csr::{Csr, CsrAddress, CsrBuildError, CsrIndex, EmptyRowRun};
pub use dense::{Dense, DenseBuildError, DenseOrder};
pub use nest::{Nest, NestBuildError};
pub use padded::{Padded, PaddedLayoutError};
pub use padded_dense::{PaddedDense, PaddedDenseError};
pub use paged::{
    ErasedPage, Paged, PagedAddress, PagedBuildError, StaticPaged, StaticPagedAddress,
};
pub use tiled::Tiled;

pub type Index<const R: usize> = [usize; R];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddressRange<A> {
    pub least: A,
    pub greatest: A,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MajorOrientation {
    Rowed,
    Columned,
    BlockedRow,
    BlockedColumn,
}

/// Universal representation-owned layout operations.
///
/// `hint` is semantically separate from the logical index named by `From`.
/// Implementations may use a directionally useful hint to narrow their search;
/// an unusable hint must fall back without changing the result.
pub trait Layout<const R: usize>: Clone {
    type Address: Clone + Eq + Debug;
    type LogicalForm: Layout<R>;

    /// Element-level logical extent.
    fn logical_shape(&self) -> Index<R>;

    /// Block count at this product layer. Leaves return `logical_shape()`.
    fn block_extent(&self) -> Index<R>;

    /// Canonical layout for the same logical object, independent of allocation.
    fn logical_form(&self) -> Self::LogicalForm;

    /// Total order over logical indices induced by address enumeration.
    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering;

    /// Partial logical-index to manifest-address translation.
    fn to_address(&self, index: Index<R>) -> Option<Self::Address>;

    /// Total translation for valid addresses.
    fn to_index(&self, address: &Self::Address) -> Index<R>;

    fn address_range(&self) -> Option<AddressRange<Self::Address>>;

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address>;

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address>;

    /// Least manifest index greater than or equal to `from` in layout order.
    fn seek_ge_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)>;

    /// Greatest manifest index less than or equal to `from` in layout order.
    fn seek_le_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)>;

    /// Number of manifest addresses in the inclusive address interval.
    fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize;

    /// Displacement in manifest enumeration order. Kept as a primop so a
    /// representation can jump more efficiently than repeated stepping.
    fn affine_address_shift(
        &self,
        address: &Self::Address,
        displacement: isize,
    ) -> Option<Self::Address> {
        let mut current = address.clone();
        if displacement >= 0 {
            for _ in 0..displacement as usize {
                current = self.next_addr(&current)?;
            }
        } else {
            for _ in 0..displacement.unsigned_abs() {
                current = self.prev_addr(&current)?;
            }
        }
        Some(current)
    }

    fn contains(&self, index: &Index<R>) -> bool {
        index
            .iter()
            .zip(self.logical_shape())
            .all(|(&coordinate, extent)| coordinate < extent)
    }
}

/// Axis-aligned structural capability, independent of density and payload.
/// Rank-aware slice application is expressed by [`slice::RSlice`] and concrete
/// `ApplySlice` implementations rather than an untyped vector of selectors.
pub trait RectilinearLayout<const R: usize>: Layout<R> {
    fn major_orientation(&self) -> MajorOrientation;

    /// Axis extent operated on at this structural layer. A leaf sees its
    /// logical element shape; a blocked layout sees its outer block grid.
    fn rectilinear_shape(&self) -> Index<R> {
        self.block_extent()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn addresses<L, const R: usize>(layout: &L) -> Vec<L::Address>
    where
        L: Layout<R>,
    {
        let Some(range) = layout.address_range() else {
            return Vec::new();
        };
        let mut result = vec![range.least.clone()];
        let mut cursor = range.least;
        while let Some(next) = layout.next_addr(&cursor) {
            result.push(next.clone());
            cursor = next;
        }
        result
    }

    pub(crate) fn assert_core_laws<L, const R: usize>(layout: &L)
    where
        L: Layout<R>,
    {
        let addrs = addresses(layout);
        for (ordinal, address) in addrs.iter().enumerate() {
            let index = layout.to_index(address);
            assert_eq!(layout.to_address(index), Some(address.clone()));
            let expected_prev = ordinal.checked_sub(1).map(|i| addrs[i].clone());
            let expected_next = addrs.get(ordinal + 1).cloned();
            assert_eq!(layout.prev_addr(address), expected_prev);
            assert_eq!(layout.next_addr(address), expected_next);
            assert_eq!(
                layout.affine_address_shift(address, 0),
                Some(address.clone())
            );
            assert_eq!(layout.affine_address_shift(address, 1), expected_next);
            assert_eq!(layout.affine_address_shift(address, -1), expected_prev);

            if let Some(next) = addrs.get(ordinal + 1) {
                assert_eq!(
                    layout.compare_index(&index, &layout.to_index(next)),
                    Ordering::Less
                );
            }
        }
    }
}
