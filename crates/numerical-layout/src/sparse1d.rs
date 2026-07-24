//! Rank-1 sparse layout, and the CSR row projection that produces it.
//!
//! `Sparse1d` is what a CSR row *is* once you stop treating it as a pair of
//! offsets into someone else's arrays: a sorted set of live columns, with
//! addresses that are positions in the parent's value buffer.
//!
//! This is the fiber of [`crate::Csr`] over a row. Projecting row `r` is
//! `Pick(r)` on the major axis — a rank-2 → rank-1 derivation — and it is
//! O(1): the row's span is two `row_ptr` reads, and the resulting layout
//! borrows the parent's `col_idx` rather than copying it.
//!
//! Why this earns its place: the trainer's spmv inner loop is
//!
//! ```text
//! let (lo, hi) = (row_ptr[r], row_ptr[r + 1]);
//! for off in lo..hi { acc += val[off] * x[col_idx[off]]; }
//! ```
//!
//! which re-derives the CSR invariant at every call site, indexes a value
//! array the layout does not own, and has no name for the thing being
//! iterated. With the projection it is a traversal of a rank-1 layout whose
//! addresses index the parent array directly.

use crate::{AddressRange, Index, Layout, MajorOrientation, RectilinearLayout};
use std::cmp::Ordering;

/// Address into a rank-1 sparse run: a position in the owning buffer.
///
/// Unlike [`crate::CsrAddress`] this carries no row, because the row is fixed
/// by the projection that produced this layout. That is the rank reduction,
/// visible in the address type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Sparse1dAddress {
    /// Position in the parent value buffer.
    pub off: u32,
}

/// A sorted run of live coordinates on one axis, addressed by buffer position.
///
/// Borrows the coordinate slice; produced by projection, not construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sparse1d<'a> {
    /// Logical extent of the axis (the parent's column count).
    extent: usize,
    /// Buffer position of this run's first entry.
    base: u32,
    /// Live coordinates, sorted ascending, `self.coords.len()` of them.
    coords: &'a [u32],
}

impl<'a> Sparse1d<'a> {
    /// Build directly. `coords` must be sorted ascending and all `< extent`.
    pub fn new(extent: usize, base: u32, coords: &'a [u32]) -> Self {
        debug_assert!(coords.windows(2).all(|w| w[0] < w[1]), "coords sorted");
        debug_assert!(coords.iter().all(|&c| (c as usize) < extent), "coords in bounds");
        Self { extent, base, coords }
    }

    /// Number of live coordinates.
    pub fn nnz(&self) -> usize {
        self.coords.len()
    }

    /// The live coordinates, in order.
    pub fn coords(&self) -> &'a [u32] {
        self.coords
    }

    /// Buffer position of the first entry.
    pub fn base(&self) -> u32 {
        self.base
    }

    /// The coordinate at a given address. O(1) — the address is a position.
    #[inline]
    pub fn coord_at(&self, address: &Sparse1dAddress) -> u32 {
        self.coords[(address.off - self.base) as usize]
    }

    /// Position of this address in the PARENT's value buffer.
    ///
    /// The distinction from [`Layout::address_as_usize`] is the point: that
    /// returns this layout's own enumeration rank (0-based within the run),
    /// while this returns where the value actually lives in the buffer the
    /// projection borrowed from. A kernel holding a projected row uses this
    /// to reach the parent's values; a kernel treating the row as a
    /// standalone array uses the rank.
    #[inline]
    pub fn buffer_position(&self, address: &Sparse1dAddress) -> usize {
        address.off as usize
    }

    /// Iterate `(address, coordinate)` in layout order.
    ///
    /// This is the traversal a kernel wants: the address indexes the value
    /// buffer, the coordinate indexes the operand.
    pub fn entries(&self) -> impl Iterator<Item = (Sparse1dAddress, u32)> + '_ {
        self.coords
            .iter()
            .enumerate()
            .map(move |(i, &c)| (Sparse1dAddress { off: self.base + i as u32 }, c))
    }
}

impl Layout<1> for Sparse1d<'_> {
    type Address = Sparse1dAddress;
    type LogicalForm = Self;

    fn logical_shape(&self) -> Index<1> {
        [self.extent]
    }

    fn block_extent(&self) -> Index<1> {
        [self.extent]
    }

    fn logical_form(&self) -> Self {
        *self
    }

    fn compare_index(&self, left: &Index<1>, right: &Index<1>) -> Ordering {
        left[0].cmp(&right[0])
    }

    fn to_address(&self, index: Index<1>) -> Option<Self::Address> {
        let target = u32::try_from(index[0]).ok()?;
        self.coords
            .binary_search(&target)
            .ok()
            .map(|i| Sparse1dAddress { off: self.base + i as u32 })
    }

    fn to_index(&self, address: &Self::Address) -> Index<1> {
        [self.coord_at(address) as usize]
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        let last = self.coords.len().checked_sub(1)?;
        Some(AddressRange {
            least: Sparse1dAddress { off: self.base },
            greatest: Sparse1dAddress { off: self.base + last as u32 },
        })
    }

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        let i = (address.off - self.base) as usize + 1;
        (i < self.coords.len()).then(|| Sparse1dAddress { off: self.base + i as u32 })
    }

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        let i = (address.off - self.base) as usize;
        (i > 0).then(|| Sparse1dAddress { off: self.base + i as u32 - 1 })
    }

    fn seek_ge_from(
        &self,
        from: Index<1>,
        _hint: Option<&Self::Address>,
    ) -> Option<(Index<1>, Self::Address)> {
        let target = u32::try_from(from[0]).ok()?;
        let i = self.coords.partition_point(|&c| c < target);
        (i < self.coords.len()).then(|| {
            (
                [self.coords[i] as usize],
                Sparse1dAddress { off: self.base + i as u32 },
            )
        })
    }

    fn seek_le_from(
        &self,
        from: Index<1>,
        _hint: Option<&Self::Address>,
    ) -> Option<(Index<1>, Self::Address)> {
        let target = u32::try_from(from[0]).ok()?;
        let i = self.coords.partition_point(|&c| c <= target).checked_sub(1)?;
        Some((
            [self.coords[i] as usize],
            Sparse1dAddress { off: self.base + i as u32 },
        ))
    }

    fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
        (range.greatest.off - range.least.off) as usize + 1
    }

    fn affine_address_shift(
        &self,
        address: &Self::Address,
        displacement: isize,
    ) -> Option<Self::Address> {
        // O(1): addresses are positions, so a shift is arithmetic, not stepping.
        let i = (address.off - self.base) as isize + displacement;
        (i >= 0 && (i as usize) < self.coords.len())
            .then(|| Sparse1dAddress { off: self.base + i as u32 })
    }

    /// Enumeration rank within *this* layout, per the core law: the ordinal
    /// of `address` counting from this run's first entry.
    ///
    /// This is deliberately NOT the parent buffer position. The rank is a
    /// property of the projected layout; the buffer position is a property of
    /// the parent. Conflating them is what makes a row projection unable to
    /// index its own elements. Use [`Sparse1d::buffer_position`] for the
    /// parent-relative index.
    fn address_rank(&self, address: &Self::Address) -> Option<usize> {
        let i = (address.off).checked_sub(self.base)? as usize;
        (i < self.coords.len()).then_some(i)
    }
}

impl RectilinearLayout<1> for Sparse1d<'_> {
    fn major_orientation(&self) -> MajorOrientation {
        MajorOrientation::Rowed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::assert_core_laws;

    fn run() -> Sparse1d<'static> {
        // columns 2, 5, 9 live, stored at buffer positions 100..103
        static COORDS: [u32; 3] = [2, 5, 9];
        Sparse1d::new(16, 100, &COORDS)
    }

    #[test]
    fn sparse1d_obeys_core_laws() {
        assert_core_laws(&run());
    }

    #[test]
    fn address_is_a_buffer_position() {
        let r = run();
        let a = r.to_address([5]).unwrap();
        assert_eq!(a.off, 101, "second live coord sits at base + 1");
        assert_eq!(r.to_index(&a), [5]);
        // enumeration rank within the run: second entry -> 1
        assert_eq!(r.address_rank(&a), Some(1));
        // parent buffer position: base + 1
        assert_eq!(r.buffer_position(&a), 101);
    }

    #[test]
    fn absent_coordinate_has_no_address() {
        assert_eq!(run().to_address([3]), None);
    }

    #[test]
    fn seek_finds_the_next_live_coordinate() {
        let r = run();
        let (idx, addr) = r.seek_ge_from([3], None).unwrap();
        assert_eq!(idx, [5]);
        assert_eq!(addr.off, 101);
        assert!(r.seek_ge_from([10], None).is_none());
    }

    #[test]
    fn affine_shift_is_arithmetic_not_stepping() {
        let r = run();
        let first = r.address_range().unwrap().least;
        assert_eq!(r.affine_address_shift(&first, 2).unwrap().off, 102);
        assert_eq!(r.affine_address_shift(&first, -1), None);
        assert_eq!(r.affine_address_shift(&first, 3), None);
    }

    #[test]
    fn entries_pair_addresses_with_coordinates() {
        let r = run();
        let got: Vec<_> = r.entries().map(|(a, c)| (a.off, c)).collect();
        assert_eq!(got, vec![(100, 2), (101, 5), (102, 9)]);
    }
}

// =========================================================================
// CSR row projection: the rank-2 -> rank-1 derivation, applied
// =========================================================================

use crate::Csr;

/// Project one major-axis line of a [`Csr`] as a rank-1 [`Sparse1d`].
///
/// This is `majorAxisProject` from the layout spec, and it is O(1): the row's
/// span is two `row_ptr` reads and the result borrows `col_idx` in place.
///
/// The projection is what a row *is*. Everything the spmv inner loop
/// hand-derives — the `(lo, hi)` span, the `col_idx[off]` lookup, the
/// implicit claim that `val[off]` lines up — is carried by the returned
/// layout instead.
pub trait MajorAxisProject {
    /// The layout of one fiber: the inner layout at a major-axis position.
    type Fiber<'a>: Layout<1>
    where
        Self: 'a;

    /// Project the fiber over major-axis position `i`.
    fn major_axis_project(&self, i: usize) -> Option<Self::Fiber<'_>>;
}

impl MajorAxisProject for Csr {
    type Fiber<'a> = Sparse1d<'a>;

    fn major_axis_project(&self, row: usize) -> Option<Sparse1d<'_>> {
        // row_ptr has rows + 1 entries, so a get() on row alone would admit
        // row == rows and then index past the end on row + 1.
        if row >= self.rows as usize {
            return None;
        }
        let lo = self.row_ptr[row] as usize;
        let hi = self.row_ptr[row + 1] as usize;
        Some(Sparse1d::new(
            self.cols as usize,
            lo as u32,
            &self.col_idx[lo..hi],
        ))
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;

    fn csr() -> Csr {
        // 3x8, rows: {1,4}, {}, {0,2,7}
        Csr::new(3, 8, vec![0, 2, 2, 5], vec![1, 4, 0, 2, 7]).unwrap()
    }

    #[test]
    fn row_projection_is_the_row() {
        let m = csr();
        let r0 = m.major_axis_project(0).unwrap();
        assert_eq!(r0.coords(), &[1, 4]);
        assert_eq!(r0.base(), 0);

        let r2 = m.major_axis_project(2).unwrap();
        assert_eq!(r2.coords(), &[0, 2, 7]);
        assert_eq!(r2.base(), 2, "row 2 starts at buffer position 2");
    }

    #[test]
    fn empty_row_projects_to_an_empty_layout() {
        let m = csr();
        let r1 = m.major_axis_project(1).unwrap();
        assert_eq!(r1.nnz(), 0);
        assert!(r1.address_range().is_none());
    }

    #[test]
    fn out_of_bounds_row_has_no_projection() {
        assert!(csr().major_axis_project(3).is_none());
    }

    #[test]
    fn projection_addresses_index_the_parent_buffer() {
        let m = csr();
        let vals = [10.0f32, 40.0, 0.0, 20.0, 70.0]; // parallel to col_idx
        let r2 = m.major_axis_project(2).unwrap();
        let got: Vec<f32> = r2
            .entries()
            .map(|(a, _c)| vals[r2.buffer_position(&a)])
            .collect();
        assert_eq!(got, vec![0.0, 20.0, 70.0]);
    }

}
