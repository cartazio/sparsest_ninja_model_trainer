use crate::{AddressRange, Index, Layout, MajorOrientation, RectilinearLayout};
use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseOrder {
    /// XYZ coordinates with `x` (dimension zero) innermost.
    Row,
    /// XYZ coordinates with the rightmost dimension innermost.
    Column,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseBuildError {
    pub axis: usize,
    pub accumulated_extent: usize,
    pub axis_extent: usize,
}

impl fmt::Display for DenseBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "dense extent overflows at axis {}: {} * {}",
            self.axis, self.accumulated_extent, self.axis_extent
        )
    }
}

impl std::error::Error for DenseBuildError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dense<const R: usize> {
    shape: Index<R>,
    strides: Index<R>,
    order: DenseOrder,
}

impl<const R: usize> Dense<R> {
    pub fn row(shape: Index<R>) -> Self {
        Self::new(shape, DenseOrder::Row)
    }

    pub fn column(shape: Index<R>) -> Self {
        Self::new(shape, DenseOrder::Column)
    }

    pub fn new(shape: Index<R>, order: DenseOrder) -> Self {
        Self::try_new(shape, order).unwrap_or_else(|error| panic!("{error}"))
    }

    pub fn try_row(shape: Index<R>) -> Result<Self, DenseBuildError> {
        Self::try_new(shape, DenseOrder::Row)
    }

    pub fn try_column(shape: Index<R>) -> Result<Self, DenseBuildError> {
        Self::try_new(shape, DenseOrder::Column)
    }

    pub fn try_new(shape: Index<R>, order: DenseOrder) -> Result<Self, DenseBuildError> {
        let mut strides = [0; R];
        let mut stride = 1usize;
        match order {
            DenseOrder::Row => {
                for axis in 0..R {
                    strides[axis] = stride;
                    stride = stride.checked_mul(shape[axis]).ok_or(DenseBuildError {
                        axis,
                        accumulated_extent: stride,
                        axis_extent: shape[axis],
                    })?;
                }
            }
            DenseOrder::Column => {
                for axis in (0..R).rev() {
                    strides[axis] = stride;
                    stride = stride.checked_mul(shape[axis]).ok_or(DenseBuildError {
                        axis,
                        accumulated_extent: stride,
                        axis_extent: shape[axis],
                    })?;
                }
            }
        }
        Ok(Self {
            shape,
            strides,
            order,
        })
    }

    pub fn order(&self) -> DenseOrder {
        self.order
    }

    pub fn len(&self) -> usize {
        self.shape.iter().copied().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<const R: usize> Layout<R> for Dense<R> {
    type Address = usize;
    type LogicalForm = Self;

    fn logical_shape(&self) -> Index<R> {
        self.shape
    }

    fn block_extent(&self) -> Index<R> {
        self.shape
    }

    fn logical_form(&self) -> Self::LogicalForm {
        self.clone()
    }

    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
        match self.order {
            DenseOrder::Row => {
                for axis in (0..R).rev() {
                    match left[axis].cmp(&right[axis]) {
                        Ordering::Equal => {}
                        non_equal => return non_equal,
                    }
                }
            }
            DenseOrder::Column => {
                for axis in 0..R {
                    match left[axis].cmp(&right[axis]) {
                        Ordering::Equal => {}
                        non_equal => return non_equal,
                    }
                }
            }
        }
        Ordering::Equal
    }

    fn to_address(&self, index: Index<R>) -> Option<Self::Address> {
        self.contains(&index).then(|| {
            index
                .iter()
                .zip(self.strides)
                .map(|(&coordinate, stride)| coordinate * stride)
                .sum()
        })
    }

    fn to_index(&self, address: &Self::Address) -> Index<R> {
        let mut remainder = *address;
        let mut index = [0; R];
        match self.order {
            DenseOrder::Row => {
                for (axis, coordinate) in index.iter_mut().enumerate().rev() {
                    *coordinate = remainder / self.strides[axis];
                    remainder %= self.strides[axis];
                }
            }
            DenseOrder::Column => {
                for (axis, coordinate) in index.iter_mut().enumerate() {
                    *coordinate = remainder / self.strides[axis];
                    remainder %= self.strides[axis];
                }
            }
        }
        index
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        (!self.is_empty()).then_some(AddressRange {
            least: 0,
            greatest: self.len() - 1,
        })
    }

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        let next = address.checked_add(1)?;
        (next < self.len()).then_some(next)
    }

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        if *address == 0 || *address >= self.len() {
            None
        } else {
            Some(*address - 1)
        }
    }

    fn seek_ge_from(
        &self,
        from: Index<R>,
        _hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        self.to_address(from).map(|address| (from, address))
    }

    fn seek_le_from(
        &self,
        from: Index<R>,
        _hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        self.to_address(from).map(|address| (from, address))
    }

    fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
        if range.least > range.greatest || range.greatest >= self.len() {
            return 0;
        }
        range.greatest - range.least + 1
    }

    fn affine_address_shift(
        &self,
        address: &Self::Address,
        displacement: isize,
    ) -> Option<Self::Address> {
        let shifted = address.checked_add_signed(displacement)?;
        (shifted < self.len()).then_some(shifted)
    }
}

impl<const R: usize> RectilinearLayout<R> for Dense<R> {
    fn major_orientation(&self) -> MajorOrientation {
        match self.order {
            DenseOrder::Row => MajorOrientation::Rowed,
            DenseOrder::Column => MajorOrientation::Columned,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::assert_core_laws;

    #[test]
    fn xyz_row_order_changes_x_fastest() {
        let layout = Dense::row([2, 3, 2]);
        let indices: Vec<_> = (0..layout.len())
            .map(|address| layout.to_index(&address))
            .collect();
        assert_eq!(indices[0], [0, 0, 0]);
        assert_eq!(indices[1], [1, 0, 0]);
        assert_eq!(indices[2], [0, 1, 0]);
        assert_eq!(indices[6], [0, 0, 1]);
        assert_core_laws(&layout);
    }

    #[test]
    fn xyz_column_order_changes_z_fastest() {
        let layout = Dense::column([2, 3, 2]);
        let indices: Vec<_> = (0..layout.len())
            .map(|address| layout.to_index(&address))
            .collect();
        assert_eq!(indices[0], [0, 0, 0]);
        assert_eq!(indices[1], [0, 0, 1]);
        assert_eq!(indices[2], [0, 1, 0]);
        assert_eq!(indices[6], [1, 0, 0]);
        assert_core_laws(&layout);
    }

    #[test]
    fn leaf_block_extent_is_shape() {
        let layout = Dense::row([5, 7]);
        assert_eq!(layout.block_extent(), [5, 7]);
    }

    #[test]
    fn construction_rejects_extent_overflow() {
        assert_eq!(
            Dense::try_row([usize::MAX, 2]),
            Err(DenseBuildError {
                axis: 1,
                accumulated_extent: usize::MAX,
                axis_extent: 2,
            })
        );
        assert_eq!(
            Dense::try_column([2, usize::MAX]),
            Err(DenseBuildError {
                axis: 0,
                accumulated_extent: usize::MAX,
                axis_extent: 2,
            })
        );
    }
}
