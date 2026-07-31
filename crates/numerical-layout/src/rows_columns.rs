use crate::{AddressRange, Index, Layout, MajorOrientation, RectilinearLayout};
use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearLayoutBuildError {
    pub axis: usize,
    pub accumulated_extent: usize,
    pub axis_extent: usize,
}

impl fmt::Display for LinearLayoutBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "linear layout extent overflows at axis {}: {} * {}",
            self.axis, self.accumulated_extent, self.axis_extent
        )
    }
}

impl std::error::Error for LinearLayoutBuildError {}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Linear<const R: usize> {
    shape: Index<R>,
    strides: Index<R>,
    len: usize,
}

impl<const R: usize> Linear<R> {
    fn try_new<const ROWS: bool>(shape: Index<R>) -> Result<Self, LinearLayoutBuildError> {
        let mut strides = [0; R];
        let mut stride = 1usize;
        if ROWS {
            for axis in 0..R {
                strides[axis] = stride;
                stride = stride.checked_mul(shape[axis]).ok_or(LinearLayoutBuildError {
                    axis,
                    accumulated_extent: stride,
                    axis_extent: shape[axis],
                })?;
            }
        } else {
            for axis in (0..R).rev() {
                strides[axis] = stride;
                stride = stride.checked_mul(shape[axis]).ok_or(LinearLayoutBuildError {
                    axis,
                    accumulated_extent: stride,
                    axis_extent: shape[axis],
                })?;
            }
        }
        Ok(Self {
            shape,
            strides,
            len: stride,
        })
    }

    fn compare_index<const ROWS: bool>(
        &self,
        left: &Index<R>,
        right: &Index<R>,
    ) -> Ordering {
        if ROWS {
            for axis in (0..R).rev() {
                match left[axis].cmp(&right[axis]) {
                    Ordering::Equal => {}
                    non_equal => return non_equal,
                }
            }
        } else {
            for axis in 0..R {
                match left[axis].cmp(&right[axis]) {
                    Ordering::Equal => {}
                    non_equal => return non_equal,
                }
            }
        }
        Ordering::Equal
    }

    fn to_address(&self, index: Index<R>) -> usize {
        index
            .iter()
            .zip(self.strides)
            .map(|(&coordinate, stride)| coordinate * stride)
            .sum()
    }

    fn to_index<const ROWS: bool>(&self, address: usize) -> Index<R> {
        let mut remainder = address;
        let mut index = [0; R];
        if ROWS {
            for (axis, coordinate) in index.iter_mut().enumerate().rev() {
                *coordinate = remainder / self.strides[axis];
                remainder %= self.strides[axis];
            }
        } else {
            for (axis, coordinate) in index.iter_mut().enumerate() {
                *coordinate = remainder / self.strides[axis];
                remainder %= self.strides[axis];
            }
        }
        index
    }
}

/// XYZ-contiguous layout with dimension zero (`x`) innermost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rows<const R: usize>(Linear<R>);

/// XYZ-contiguous layout with the rightmost dimension innermost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Columns<const R: usize>(Linear<R>);

macro_rules! impl_linear_layout {
    ($name:ident, $rows:literal, $orientation:ident) => {
        impl<const R: usize> $name<R> {
            pub fn new(shape: Index<R>) -> Self {
                Self::try_new(shape).unwrap_or_else(|error| panic!("{error}"))
            }

            pub fn try_new(shape: Index<R>) -> Result<Self, LinearLayoutBuildError> {
                Linear::try_new::<$rows>(shape).map(Self)
            }

            pub fn len(&self) -> usize {
                self.0.len
            }

            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }
        }

        impl<const R: usize> Layout<R> for $name<R> {
            type Address = usize;
            type LogicalForm = Self;

            fn logical_shape(&self) -> Index<R> {
                self.0.shape
            }

            fn block_extent(&self) -> Index<R> {
                self.0.shape
            }

            fn logical_form(&self) -> Self::LogicalForm {
                self.clone()
            }

            fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
                self.0.compare_index::<$rows>(left, right)
            }

            fn to_address(&self, index: Index<R>) -> Option<Self::Address> {
                self.contains(&index).then(|| self.0.to_address(index))
            }

            fn to_index(&self, address: &Self::Address) -> Index<R> {
                self.0.to_index::<$rows>(*address)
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

        impl<const R: usize> RectilinearLayout<R> for $name<R> {
            fn major_orientation(&self) -> MajorOrientation {
                MajorOrientation::$orientation
            }
        }
    };
}

impl_linear_layout!(Rows, true, Rowed);
impl_linear_layout!(Columns, false, Columned);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::assert_core_laws;

    #[test]
    fn rows_change_x_fastest() {
        let layout = Rows::new([2, 3, 2]);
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
    fn columns_change_rightmost_dimension_fastest() {
        let layout = Columns::new([2, 3, 2]);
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
    fn rows_and_columns_are_distinct_types() {
        fn takes_rows(_: Rows<2>) {}
        takes_rows(Rows::new([5, 7]));
    }

    #[test]
    fn construction_rejects_extent_overflow() {
        assert_eq!(
            Rows::try_new([usize::MAX, 2]),
            Err(LinearLayoutBuildError {
                axis: 1,
                accumulated_extent: usize::MAX,
                axis_extent: 2,
            })
        );
        assert_eq!(
            Columns::try_new([2, usize::MAX]),
            Err(LinearLayoutBuildError {
                axis: 0,
                accumulated_extent: usize::MAX,
                axis_extent: 2,
            })
        );
    }
}
