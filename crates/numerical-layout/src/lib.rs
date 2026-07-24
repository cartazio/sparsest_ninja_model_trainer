//! Address-centric layout algebra for sparse and tiled ML storage.
//!
//! Logical coordinates, representation-owned addresses, traversal, storage,
//! and residency are deliberately separate. Coordinates use Carter's XYZ
//! convention: dimension zero is `x`; row order makes `x` innermost.

mod csr;
mod dense;
mod nest;
mod padded_dense;
mod paged;
pub mod access;
pub mod array;
pub mod elim;
pub mod layout_array;
pub mod leapfrog;
pub mod fibered;
pub mod slice;
pub mod sparse1d;

use std::cmp::Ordering;
use std::fmt::Debug;

pub use csr::{Csr, CsrAddress, CsrBuildError, CsrIndex, EmptyRowRun};
pub use access::{Access, TaggedAccess};
pub use array::{Array, BlockError};
pub use elim::{AxisOutcome, ElimSlice, SliceBoundsError};
pub use fibered::{ChunkAxis, Fibered};
pub use leapfrog::leapfrog_dot;
pub use layout_array::{LayoutArray, LayoutArrayMut, ProjectArray, Sparse1dView, View};
pub use sparse1d::{Sparse1d, Sparse1dAddress};
pub use dense::{Dense, DenseOrder};
pub use nest::{Nest, NestError};
pub use padded_dense::{PaddedDense, PaddedDenseError};
pub use paged::{
    PagedAddress, PagedBuildError, PagedCol, PagedColTile, PagedRow, PagedRowTile,
};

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

    /// Canonical format obtained by freshly allocating this logical object.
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

    /// Position of `address` in this layout's own enumeration, counting from
    /// zero at [`Layout::address_range`]'s least address.
    ///
    /// This is a *count*, not a buffer offset. A layout does not know where
    /// or whether its values are stored — they may live in several
    /// allocations, in another memory tier, in a packed representation with
    /// no addressable element, or nowhere at all because they are computed.
    /// Storage is the array's concern; see `layout_array::LayoutArray`.
    ///
    /// The default derives the rank from [`Layout::address_pop_count`], so
    /// any layout that can count an address interval gets this for free.
    /// Implementors override only when they can answer in closed form.
    fn address_rank(&self, address: &Self::Address) -> Option<usize> {
        let range = self.address_range()?;
        Some(
            self.address_pop_count(&AddressRange {
                least: range.least,
                greatest: address.clone(),
            })
            .checked_sub(1)?,
        )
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
            assert_eq!(layout.address_rank(address), Some(ordinal));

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
