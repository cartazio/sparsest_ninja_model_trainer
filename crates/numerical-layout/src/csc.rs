use crate::{
    AddressRange, Csr, CsrAddress, CsrBuildError, Index, Layout, MajorOrientation,
    RectilinearLayout,
};
use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CscIndex {
    pub row: u32,
    pub col: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CscAddress {
    pub col: u32,
    pub off: u32,
}

/// Half-open run of empty logical columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmptyColumnRun {
    pub start: u32,
    pub end: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CscBuildError {
    ColumnPointerLength { expected: usize, actual: usize },
    TerminalPointer { expected: usize, actual: usize },
    NonMonotoneColumnPointers { col: usize },
    CoordinateOutOfBounds { row: u32, col: u32 },
    RowOutOfBounds { row: u32, col: u32 },
    UnsortedRows { col: u32 },
    TooManyEntries { entries: usize },
}

impl fmt::Display for CscBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid CSC: {self:?}")
    }
}

impl std::error::Error for CscBuildError {}

/// Compressed sparse columns represented as compressed sparse rows of the
/// transposed logical matrix.
///
/// This is a representation identity rather than an adapter with a second
/// implementation: address traversal and seeking have one compressed-sparse
/// source of truth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Csc {
    rows: u32,
    cols: u32,
    transposed: Csr,
}

impl Csc {
    pub fn new(
        rows: u32,
        cols: u32,
        col_ptr: Vec<u32>,
        row_idx: Vec<u32>,
    ) -> Result<Self, CscBuildError> {
        let transposed =
            Csr::new(cols, rows, col_ptr, row_idx).map_err(Self::map_transposed_error)?;
        Ok(Self {
            rows,
            cols,
            transposed,
        })
    }

    pub fn try_from_coords(
        rows: u32,
        cols: u32,
        coords: &[(u32, u32)],
    ) -> Result<(Self, Vec<usize>), CscBuildError> {
        let transposed_coords: Vec<_> = coords.iter().map(|&(row, col)| (col, row)).collect();
        let (transposed, order) = Csr::try_from_coords(cols, rows, &transposed_coords)
            .map_err(Self::map_transposed_error)?;
        Ok((
            Self {
                rows,
                cols,
                transposed,
            },
            order,
        ))
    }

    pub fn from_coords(rows: u32, cols: u32, coords: &[(u32, u32)]) -> (Self, Vec<usize>) {
        Self::try_from_coords(rows, cols, coords)
            .expect("caller-provided CSC coordinates must be valid and unique")
    }

    pub fn rows(&self) -> u32 {
        self.rows
    }

    pub fn cols(&self) -> u32 {
        self.cols
    }

    pub fn col_ptr(&self) -> &[u32] {
        &self.transposed.row_ptr
    }

    pub fn row_idx(&self) -> &[u32] {
        &self.transposed.col_idx
    }

    pub fn nnz(&self) -> usize {
        self.transposed.nnz()
    }

    pub fn is_empty(&self) -> bool {
        self.transposed.is_empty()
    }

    pub fn empty_column_runs(&self) -> Vec<EmptyColumnRun> {
        self.transposed
            .empty_row_runs()
            .into_iter()
            .map(|run| EmptyColumnRun {
                start: run.start,
                end: run.end,
            })
            .collect()
    }

    pub fn dec(&self, address: CscAddress) -> CscIndex {
        let [col, row] = self.to_index(&address);
        CscIndex {
            row: row as u32,
            col: col as u32,
        }
    }

    pub fn next(&self, address: CscAddress) -> Option<CscAddress> {
        self.next_addr(&address)
    }

    pub fn prev(&self, address: CscAddress) -> Option<CscAddress> {
        self.prev_addr(&address)
    }

    pub fn first(&self) -> Option<CscAddress> {
        self.address_range().map(|range| range.least)
    }

    pub fn last(&self) -> Option<CscAddress> {
        self.address_range().map(|range| range.greatest)
    }

    pub fn lkup(&self, index: CscIndex) -> Option<CscAddress> {
        self.to_address([index.col as usize, index.row as usize])
    }

    fn to_transposed_address(address: &CscAddress) -> CsrAddress {
        CsrAddress {
            row: address.col,
            off: address.off,
        }
    }

    fn from_transposed_address(address: CsrAddress) -> CscAddress {
        CscAddress {
            col: address.row,
            off: address.off,
        }
    }

    fn map_transposed_error(error: CsrBuildError) -> CscBuildError {
        match error {
            CsrBuildError::RowPointerLength { expected, actual } => {
                CscBuildError::ColumnPointerLength { expected, actual }
            }
            CsrBuildError::TerminalPointer { expected, actual } => {
                CscBuildError::TerminalPointer { expected, actual }
            }
            CsrBuildError::NonMonotoneRowPointers { row } => {
                CscBuildError::NonMonotoneColumnPointers { col: row }
            }
            CsrBuildError::CoordinateOutOfBounds { row, col } => {
                CscBuildError::CoordinateOutOfBounds { row: col, col: row }
            }
            CsrBuildError::ColumnOutOfBounds { row, col } => {
                CscBuildError::RowOutOfBounds { row: col, col: row }
            }
            CsrBuildError::UnsortedColumns { row } => CscBuildError::UnsortedRows { col: row },
            CsrBuildError::TooManyEntries { entries } => CscBuildError::TooManyEntries { entries },
        }
    }
}

impl Layout<2> for Csc {
    type Address = CscAddress;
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
        left[0].cmp(&right[0]).then_with(|| left[1].cmp(&right[1]))
    }

    fn to_address(&self, [col, row]: Index<2>) -> Option<Self::Address> {
        self.transposed
            .to_address([row, col])
            .map(Self::from_transposed_address)
    }

    fn to_index(&self, address: &Self::Address) -> Index<2> {
        let [row, col] = self
            .transposed
            .to_index(&Self::to_transposed_address(address));
        [col, row]
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        self.transposed.address_range().map(|range| AddressRange {
            least: Self::from_transposed_address(range.least),
            greatest: Self::from_transposed_address(range.greatest),
        })
    }

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.transposed
            .next_addr(&Self::to_transposed_address(address))
            .map(Self::from_transposed_address)
    }

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.transposed
            .prev_addr(&Self::to_transposed_address(address))
            .map(Self::from_transposed_address)
    }

    fn seek_ge_from(
        &self,
        [col, row]: Index<2>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<2>, Self::Address)> {
        let transposed_hint = hint.map(Self::to_transposed_address);
        self.transposed
            .seek_ge_from([row, col], transposed_hint.as_ref())
            .map(|([row, col], address)| ([col, row], Self::from_transposed_address(address)))
    }

    fn seek_le_from(
        &self,
        [col, row]: Index<2>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<2>, Self::Address)> {
        let transposed_hint = hint.map(Self::to_transposed_address);
        self.transposed
            .seek_le_from([row, col], transposed_hint.as_ref())
            .map(|([row, col], address)| ([col, row], Self::from_transposed_address(address)))
    }

    fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
        self.transposed.address_pop_count(&AddressRange {
            least: Self::to_transposed_address(&range.least),
            greatest: Self::to_transposed_address(&range.greatest),
        })
    }

    fn affine_address_shift(
        &self,
        address: &Self::Address,
        displacement: isize,
    ) -> Option<Self::Address> {
        self.transposed
            .affine_address_shift(&Self::to_transposed_address(address), displacement)
            .map(Self::from_transposed_address)
    }
}

impl RectilinearLayout<2> for Csc {
    fn major_orientation(&self) -> MajorOrientation {
        MajorOrientation::Columned
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::assert_core_laws;

    fn with_empty_columns() -> Csc {
        Csc::new(8, 5, vec![0, 0, 2, 2, 2, 3], vec![1, 4, 2]).unwrap()
    }

    #[test]
    fn empty_columns_are_valid_and_linted_as_canonical_runs() {
        let csc = with_empty_columns();
        assert_eq!(
            csc.empty_column_runs(),
            vec![
                EmptyColumnRun { start: 0, end: 1 },
                EmptyColumnRun { start: 2, end: 4 }
            ]
        );
        assert_core_laws(&csc);
    }

    #[test]
    fn coordinate_construction_orders_columns_then_rows() {
        let coords = [(4, 1), (2, 4), (1, 1)];
        let (csc, order) = Csc::try_from_coords(8, 5, &coords).unwrap();
        assert_eq!(order, vec![2, 0, 1]);
        assert_eq!(csc.col_ptr(), &[0, 0, 2, 2, 2, 3]);
        assert_eq!(csc.row_idx(), &[1, 4, 2]);
        assert_eq!(csc.major_orientation(), MajorOrientation::Columned);
    }

    #[test]
    fn seek_crosses_empty_columns_in_both_directions() {
        let csc = with_empty_columns();
        assert_eq!(csc.seek_ge_from([1, 3], None).unwrap().0, [1, 4]);
        assert_eq!(csc.seek_ge_from([1, 7], None).unwrap().0, [4, 2]);
        assert_eq!(csc.seek_le_from([4, 0], None).unwrap().0, [1, 4]);
        assert_eq!(csc.seek_le_from([4, 7], None).unwrap().0, [4, 2]);
    }

    #[test]
    fn all_empty_csc_is_valid() {
        let csc = Csc::new(5, 3, vec![0, 0, 0, 0], vec![]).unwrap();
        assert_eq!(
            csc.empty_column_runs(),
            vec![EmptyColumnRun { start: 0, end: 3 }]
        );
        assert_eq!(csc.address_range(), None);
        assert_eq!(csc.seek_ge_from([0, 0], None), None);
        assert_eq!(csc.seek_le_from([2, 4], None), None);
    }
}
