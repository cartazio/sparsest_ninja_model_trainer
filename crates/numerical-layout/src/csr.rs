use crate::{AddressRange, Index, Layout, MajorOrientation, RectilinearLayout};
use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrIndex {
    pub row: u32,
    pub col: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrAddress {
    pub row: u32,
    pub off: u32,
}

/// Half-open run of empty logical rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmptyRowRun {
    pub start: u32,
    pub end: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CsrBuildError {
    RowPointerLength { expected: usize, actual: usize },
    TerminalPointer { expected: usize, actual: usize },
    NonMonotoneRowPointers { row: usize },
    CoordinateOutOfBounds { row: u32, col: u32 },
    ColumnOutOfBounds { row: u32, col: u32 },
    UnsortedColumns { row: u32 },
    TooManyEntries { entries: usize },
}

impl fmt::Display for CsrBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid CSR: {self:?}")
    }
}

impl std::error::Error for CsrBuildError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Csr {
    pub rows: u32,
    pub cols: u32,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
}

impl Csr {
    pub fn new(
        rows: u32,
        cols: u32,
        row_ptr: Vec<u32>,
        col_idx: Vec<u32>,
    ) -> Result<Self, CsrBuildError> {
        let expected = rows as usize + 1;
        if row_ptr.len() != expected {
            return Err(CsrBuildError::RowPointerLength {
                expected,
                actual: row_ptr.len(),
            });
        }
        let terminal = row_ptr.last().copied().unwrap_or(0) as usize;
        if terminal != col_idx.len() {
            return Err(CsrBuildError::TerminalPointer {
                expected: col_idx.len(),
                actual: terminal,
            });
        }
        for (row, pair) in row_ptr.windows(2).enumerate() {
            if pair[0] > pair[1] {
                return Err(CsrBuildError::NonMonotoneRowPointers { row });
            }
            let lo = pair[0] as usize;
            let hi = pair[1] as usize;
            if let Some(&col) = col_idx[lo..hi].iter().find(|&&col| col >= cols) {
                return Err(CsrBuildError::ColumnOutOfBounds {
                    row: row as u32,
                    col,
                });
            }
            if !col_idx[lo..hi].windows(2).all(|cols| cols[0] < cols[1]) {
                return Err(CsrBuildError::UnsortedColumns { row: row as u32 });
            }
        }
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_idx,
        })
    }

    pub fn try_from_coords(
        rows: u32,
        cols: u32,
        coords: &[(u32, u32)],
    ) -> Result<(Self, Vec<usize>), CsrBuildError> {
        if coords.len() > u32::MAX as usize {
            return Err(CsrBuildError::TooManyEntries {
                entries: coords.len(),
            });
        }
        for &(row, col) in coords {
            if row >= rows || col >= cols {
                return Err(CsrBuildError::CoordinateOutOfBounds { row, col });
            }
        }

        let mut order: Vec<usize> = (0..coords.len()).collect();
        order.sort_by_key(|&position| coords[position]);

        let mut row_ptr = vec![0u32; rows as usize + 1];
        let mut col_idx = Vec::with_capacity(coords.len());
        for &position in &order {
            let (row, col) = coords[position];
            row_ptr[row as usize + 1] += 1;
            col_idx.push(col);
        }
        for row in 0..rows as usize {
            row_ptr[row + 1] += row_ptr[row];
        }

        Ok((Self::new(rows, cols, row_ptr, col_idx)?, order))
    }

    /// Compatibility constructor for the existing trainer, whose coordinate
    /// generation already proves bounds and uniqueness. New callers should use
    /// [`Csr::try_from_coords`] when input validity is not already established.
    pub fn from_coords(rows: u32, cols: u32, coords: &[(u32, u32)]) -> (Self, Vec<usize>) {
        Self::try_from_coords(rows, cols, coords)
            .expect("trainer-generated CSR coordinates must be valid and unique")
    }

    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    pub fn is_empty(&self) -> bool {
        self.col_idx.is_empty()
    }

    /// The canonical lint fact. Counts, fractions, and representation advice
    /// are derived by callers rather than stored as redundant diagnostics.
    pub fn empty_row_runs(&self) -> Vec<EmptyRowRun> {
        let mut runs = Vec::new();
        let mut row = 0u32;
        while row < self.rows {
            if self.row_ptr[row as usize] != self.row_ptr[row as usize + 1] {
                row += 1;
                continue;
            }
            let start = row;
            while row < self.rows && self.row_ptr[row as usize] == self.row_ptr[row as usize + 1] {
                row += 1;
            }
            runs.push(EmptyRowRun { start, end: row });
        }
        runs
    }

    fn row_for_offset(&self, offset: usize) -> Option<u32> {
        if offset >= self.nnz() {
            return None;
        }
        let upper = self
            .row_ptr
            .partition_point(|&start| start as usize <= offset);
        Some((upper - 1) as u32)
    }

    fn valid_address(&self, address: &CsrAddress) -> bool {
        let row = address.row as usize;
        let off = address.off as usize;
        row < self.rows as usize
            && self.row_ptr[row] as usize <= off
            && off < self.row_ptr[row + 1] as usize
    }

    /// First address in row `r`, or `None` if the row is empty.
    /// O(1) — the whole point of CSR's row pointer array.
    pub fn row_start(&self, r: usize) -> Option<CsrAddress> {
        if r >= self.rows as usize { return None; }
        let lo = self.row_ptr[r];
        let hi = self.row_ptr[r + 1];
        if lo == hi { return None; } // empty row
        Some(CsrAddress { row: r as u32, off: lo })
    }

    /// Last address in row `r`, or `None` if the row is empty. O(1).
    pub fn row_end(&self, r: usize) -> Option<CsrAddress> {
        if r >= self.rows as usize { return None; }
        let lo = self.row_ptr[r];
        let hi = self.row_ptr[r + 1];
        if lo == hi { return None; }
        Some(CsrAddress { row: r as u32, off: hi - 1 })
    }

    /// Number of entries in row `r`. O(1).
    pub fn row_nnz(&self, r: usize) -> usize {
        if r >= self.rows as usize { return 0; }
        (self.row_ptr[r + 1] - self.row_ptr[r]) as usize
    }

    // Compatibility vocabulary used by the current trainer.
    pub fn dec(&self, address: CsrAddress) -> CsrIndex {
        let [col, row] = self.to_index(&address);
        CsrIndex {
            row: row as u32,
            col: col as u32,
        }
    }

    pub fn next(&self, address: CsrAddress) -> Option<CsrAddress> {
        self.next_addr(&address)
    }

    pub fn prev(&self, address: CsrAddress) -> Option<CsrAddress> {
        self.prev_addr(&address)
    }

    pub fn first(&self) -> Option<CsrAddress> {
        self.address_range().map(|range| range.least)
    }

    pub fn last(&self) -> Option<CsrAddress> {
        self.address_range().map(|range| range.greatest)
    }

    pub fn lkup(&self, index: CsrIndex) -> Option<CsrAddress> {
        self.to_address([index.col as usize, index.row as usize])
    }
}

impl Layout<2> for Csr {
    type Address = CsrAddress;
    type LogicalForm = Self;

    fn logical_shape(&self) -> Index<2> {
        [self.cols as usize, self.rows as usize]
    }

    fn block_extent(&self) -> Index<2> {
        self.logical_shape()
    }

    fn logical_form(&self) -> Self::LogicalForm {
        self.clone()
    }

    fn compare_index(&self, left: &Index<2>, right: &Index<2>) -> Ordering {
        left[1].cmp(&right[1]).then_with(|| left[0].cmp(&right[0]))
    }

    fn to_address(&self, [col, row]: Index<2>) -> Option<Self::Address> {
        if col >= self.cols as usize || row >= self.rows as usize {
            return None;
        }
        let lo = self.row_ptr[row] as usize;
        let hi = self.row_ptr[row + 1] as usize;
        self.col_idx[lo..hi]
            .binary_search(&(col as u32))
            .ok()
            .map(|within_row| CsrAddress {
                row: row as u32,
                off: (lo + within_row) as u32,
            })
    }

    fn to_index(&self, address: &Self::Address) -> Index<2> {
        [
            self.col_idx[address.off as usize] as usize,
            address.row as usize,
        ]
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        let greatest_offset = self.nnz().checked_sub(1)?;
        Some(AddressRange {
            least: CsrAddress {
                row: self.row_for_offset(0)?,
                off: 0,
            },
            greatest: CsrAddress {
                row: self.row_for_offset(greatest_offset)?,
                off: greatest_offset as u32,
            },
        })
    }

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        if !self.valid_address(address) {
            return None;
        }
        let next_off = address.off + 1;
        if next_off >= self.col_idx.len() as u32 {
            return None;
        }
        // The row is in the address. Check if we're still in it.
        let mut row = address.row;
        while row < self.rows && next_off >= self.row_ptr[row as usize + 1] {
            row += 1;
        }
        if row >= self.rows {
            return None;
        }
        Some(CsrAddress { row, off: next_off })
    }

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        if !self.valid_address(address) {
            return None;
        }
        let prev_off = address.off.checked_sub(1)?;
        // Walk row back: prev_off < row_ptr[row] means we crossed into the
        // previous row.
        let mut row = address.row;
        while row > 0 && prev_off < self.row_ptr[row as usize] {
            row -= 1;
        }
        Some(CsrAddress { row, off: prev_off })
    }

    fn seek_ge_from(
        &self,
        [col, row]: Index<2>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<2>, Self::Address)> {
        if row >= self.rows as usize {
            return None;
        }
        for candidate_row in row..self.rows as usize {
            let row_lo = self.row_ptr[candidate_row] as usize;
            let row_hi = self.row_ptr[candidate_row + 1] as usize;
            let target_col = if candidate_row == row { col } else { 0 };
            let search_lo = match hint {
                Some(address)
                    if candidate_row == row
                        && self.valid_address(address)
                        && address.row as usize == row
                        && self.col_idx[address.off as usize] as usize <= target_col =>
                {
                    address.off as usize
                }
                _ => row_lo,
            };
            let within = self.col_idx[search_lo..row_hi]
                .partition_point(|&candidate| (candidate as usize) < target_col);
            let offset = search_lo + within;
            if offset < row_hi {
                let address = CsrAddress {
                    row: candidate_row as u32,
                    off: offset as u32,
                };
                return Some((self.to_index(&address), address));
            }
        }
        None
    }

    fn seek_le_from(
        &self,
        [col, row]: Index<2>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<2>, Self::Address)> {
        if self.rows == 0 {
            return None;
        }
        let start_row = row.min(self.rows as usize - 1);
        for candidate_row in (0..=start_row).rev() {
            let row_lo = self.row_ptr[candidate_row] as usize;
            let row_hi = self.row_ptr[candidate_row + 1] as usize;
            let target_col = if candidate_row == row {
                col
            } else {
                usize::MAX
            };
            let search_hi = match hint {
                Some(address)
                    if candidate_row == row
                        && self.valid_address(address)
                        && address.row as usize == row
                        && self.col_idx[address.off as usize] as usize >= target_col =>
                {
                    address.off as usize + 1
                }
                _ => row_hi,
            };
            let within = self.col_idx[row_lo..search_hi]
                .partition_point(|&candidate| candidate as usize <= target_col);
            if within > 0 {
                let offset = row_lo + within - 1;
                let address = CsrAddress {
                    row: candidate_row as u32,
                    off: offset as u32,
                };
                return Some((self.to_index(&address), address));
            }
        }
        None
    }

    fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
        if !self.valid_address(&range.least)
            || !self.valid_address(&range.greatest)
            || range.least.off > range.greatest.off
        {
            return 0;
        }
        (range.greatest.off - range.least.off + 1) as usize
    }

    fn affine_address_shift(
        &self,
        address: &Self::Address,
        displacement: isize,
    ) -> Option<Self::Address> {
        if !self.valid_address(address) {
            return None;
        }
        let offset = (address.off as usize).checked_add_signed(displacement)?;
        Some(CsrAddress {
            row: self.row_for_offset(offset)?,
            off: offset as u32,
        })
    }


}

impl RectilinearLayout<2> for Csr {
    fn major_orientation(&self) -> MajorOrientation {
        MajorOrientation::Rowed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::assert_core_laws;

    fn with_empty_rows() -> Csr {
        Csr::new(5, 8, vec![0, 0, 2, 2, 2, 3], vec![1, 4, 2]).unwrap()
    }

    #[test]
    fn empty_rows_are_valid_and_linted_as_canonical_runs() {
        let csr = with_empty_rows();
        assert_eq!(
            csr.empty_row_runs(),
            vec![
                EmptyRowRun { start: 0, end: 1 },
                EmptyRowRun { start: 2, end: 4 }
            ]
        );
        assert_core_laws(&csr);
    }

    #[test]
    fn seek_crosses_empty_rows_in_both_directions() {
        let csr = with_empty_rows();
        assert_eq!(csr.seek_ge_from([3, 1], None).unwrap().0, [4, 1]);
        assert_eq!(csr.seek_ge_from([7, 1], None).unwrap().0, [2, 4]);
        assert_eq!(csr.seek_le_from([0, 4], None).unwrap().0, [4, 1]);
        assert_eq!(csr.seek_le_from([7, 4], None).unwrap().0, [2, 4]);
    }

    #[test]
    fn hints_accelerate_without_changing_extensional_results() {
        let csr = with_empty_rows();
        let before = CsrAddress { row: 1, off: 0 };
        let after = CsrAddress { row: 1, off: 1 };
        assert_eq!(
            csr.seek_ge_from([3, 1], Some(&before)),
            csr.seek_ge_from([3, 1], None)
        );
        assert_eq!(
            csr.seek_ge_from([3, 1], Some(&after)),
            csr.seek_ge_from([3, 1], None),
            "a directionally useless hint must fall back"
        );
        assert_eq!(
            csr.seek_le_from([3, 1], Some(&after)),
            csr.seek_le_from([3, 1], None)
        );
    }

    #[test]
    fn all_empty_csr_is_valid() {
        let csr = Csr::new(3, 5, vec![0, 0, 0, 0], vec![]).unwrap();
        assert_eq!(csr.empty_row_runs(), vec![EmptyRowRun { start: 0, end: 3 }]);
        assert_eq!(csr.address_range(), None);
        assert_eq!(csr.seek_ge_from([0, 0], None), None);
        assert_eq!(csr.seek_le_from([4, 2], None), None);
    }
}
