use crate::{AddressRange, Index, Layout, MajorOrientation, RectilinearLayout, Tiled};
use std::cmp::Ordering;

/// Associative, noncommutative layout composition with an extent-fixed RHS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nest<Outer, Tile, const R: usize> {
    pub outer: Outer,
    pub inner: Tile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NestBuildError {
    pub axis: usize,
    pub outer_extent: usize,
    pub tile_extent: usize,
}

impl<Outer, Inner, const R: usize> Nest<Outer, Tiled<Inner, R>, R>
where
    Outer: Layout<R>,
    Inner: Layout<R>,
{
    pub fn new(outer: Outer, inner: Tiled<Inner, R>) -> Self {
        Self::try_new(outer, inner).unwrap_or_else(|error| {
            panic!(
                "nested extent overflows at axis {}: {} * {}",
                error.axis, error.outer_extent, error.tile_extent
            )
        })
    }

    pub fn try_new(outer: Outer, inner: Tiled<Inner, R>) -> Result<Self, NestBuildError> {
        let outer_shape = outer.logical_shape();
        let tile_shape = inner.logical_shape();
        for axis in 0..R {
            outer_shape[axis]
                .checked_mul(tile_shape[axis])
                .ok_or(NestBuildError {
                    axis,
                    outer_extent: outer_shape[axis],
                    tile_extent: tile_shape[axis],
                })?;
        }
        Ok(Self { outer, inner })
    }

    fn decompose(&self, index: Index<R>) -> (Index<R>, Index<R>) {
        let inner_shape = self.inner.logical_shape();
        (
            std::array::from_fn(|axis| index[axis] / inner_shape[axis]),
            std::array::from_fn(|axis| index[axis] % inner_shape[axis]),
        )
    }
}

impl<Outer, Inner, const R: usize> Layout<R> for Nest<Outer, Tiled<Inner, R>, R>
where
    Outer: Layout<R>,
    Inner: Layout<R>,
{
    type Address = (Outer::Address, Inner::Address);
    type LogicalForm = Nest<Outer::LogicalForm, Tiled<Inner::LogicalForm, R>, R>;

    fn logical_shape(&self) -> Index<R> {
        let outer = self.outer.logical_shape();
        let inner = self.inner.logical_shape();
        std::array::from_fn(|axis| {
            outer[axis]
                .checked_mul(inner[axis])
                .expect("Nest construction validated its logical extent")
        })
    }

    fn block_extent(&self) -> Index<R> {
        self.outer.logical_shape()
    }

    fn logical_form(&self) -> Self::LogicalForm {
        let outer = self.outer.logical_form();
        let inner = self.inner.logical_form();
        Nest::new(outer, inner)
    }

    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
        let (left_outer, left_inner) = self.decompose(*left);
        let (right_outer, right_inner) = self.decompose(*right);
        self.outer
            .compare_index(&left_outer, &right_outer)
            .then_with(|| self.inner.compare_index(&left_inner, &right_inner))
    }

    fn to_address(&self, index: Index<R>) -> Option<Self::Address> {
        if !self.contains(&index) {
            return None;
        }
        let (outer, inner) = self.decompose(index);
        Some((self.outer.to_address(outer)?, self.inner.to_address(inner)?))
    }

    fn to_index(&self, (outer_address, inner_address): &Self::Address) -> Index<R> {
        let outer = self.outer.to_index(outer_address);
        let inner = self.inner.to_index(inner_address);
        let inner_shape = self.inner.logical_shape();
        std::array::from_fn(|axis| outer[axis] * inner_shape[axis] + inner[axis])
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        let outer = self.outer.address_range()?;
        let inner = self.inner.address_range()?;
        Some(AddressRange {
            least: (outer.least, inner.least),
            greatest: (outer.greatest, inner.greatest),
        })
    }

    fn next_addr(&self, (outer, inner): &Self::Address) -> Option<Self::Address> {
        if let Some(next_inner) = self.inner.next_addr(inner) {
            return Some((outer.clone(), next_inner));
        }
        Some((
            self.outer.next_addr(outer)?,
            self.inner.address_range()?.least,
        ))
    }

    fn prev_addr(&self, (outer, inner): &Self::Address) -> Option<Self::Address> {
        if let Some(prev_inner) = self.inner.prev_addr(inner) {
            return Some((outer.clone(), prev_inner));
        }
        Some((
            self.outer.prev_addr(outer)?,
            self.inner.address_range()?.greatest,
        ))
    }

    fn seek_ge_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        if !self.contains(&from) {
            return None;
        }
        let (outer_target, inner_target) = self.decompose(from);
        let outer_hint = hint.map(|(outer, _)| outer);
        let (found_outer_index, found_outer_address) =
            self.outer.seek_ge_from(outer_target, outer_hint)?;

        if self.outer.compare_index(&found_outer_index, &outer_target) == Ordering::Equal {
            let inner_hint = hint.and_then(|(hint_outer, hint_inner)| {
                (hint_outer == &found_outer_address).then_some(hint_inner)
            });
            if let Some((_found_inner_index, found_inner_address)) =
                self.inner.seek_ge_from(inner_target, inner_hint)
            {
                let address = (found_outer_address, found_inner_address);
                return Some((self.to_index(&address), address));
            }
            let next_outer = self.outer.next_addr(&found_outer_address)?;
            let address = (next_outer, self.inner.address_range()?.least);
            return Some((self.to_index(&address), address));
        }

        let address = (found_outer_address, self.inner.address_range()?.least);
        Some((self.to_index(&address), address))
    }

    fn seek_le_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        if !self.contains(&from) {
            return None;
        }
        let (outer_target, inner_target) = self.decompose(from);
        let outer_hint = hint.map(|(outer, _)| outer);
        let (found_outer_index, found_outer_address) =
            self.outer.seek_le_from(outer_target, outer_hint)?;

        if self.outer.compare_index(&found_outer_index, &outer_target) == Ordering::Equal {
            let inner_hint = hint.and_then(|(hint_outer, hint_inner)| {
                (hint_outer == &found_outer_address).then_some(hint_inner)
            });
            if let Some((_found_inner_index, found_inner_address)) =
                self.inner.seek_le_from(inner_target, inner_hint)
            {
                let address = (found_outer_address, found_inner_address);
                return Some((self.to_index(&address), address));
            }
            let prev_outer = self.outer.prev_addr(&found_outer_address)?;
            let address = (prev_outer, self.inner.address_range()?.greatest);
            return Some((self.to_index(&address), address));
        }

        let address = (found_outer_address, self.inner.address_range()?.greatest);
        Some((self.to_index(&address), address))
    }

    fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
        let mut count = 1usize;
        let mut cursor = range.least.clone();
        while cursor != range.greatest {
            let Some(next) = self.next_addr(&cursor) else {
                return 0;
            };
            cursor = next;
            count += 1;
        }
        count
    }
}

impl<Outer, Inner, const R: usize> RectilinearLayout<R> for Nest<Outer, Tiled<Inner, R>, R>
where
    Outer: RectilinearLayout<R>,
    Inner: Layout<R>,
{
    fn major_orientation(&self) -> MajorOrientation {
        match self.outer.major_orientation() {
            MajorOrientation::Rowed | MajorOrientation::BlockedRow => MajorOrientation::BlockedRow,
            MajorOrientation::Columned | MajorOrientation::BlockedColumn => {
                MajorOrientation::BlockedColumn
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{allocation::DeriveAllocationRequirements, Csr, Dense, PaddedDense};

    fn fixture() -> Nest<Csr, Tiled<Dense<2>, 2>, 2> {
        let (outer, _) = Csr::try_from_coords(2, 2, &[(0, 0), (1, 1)]).unwrap();
        let inner = Dense::row([2, 3]);
        Nest::new(outer, Tiled::new(inner))
    }

    #[test]
    fn shape_and_block_extent_are_different_levels() {
        let layout = fixture();
        assert_eq!(layout.logical_shape(), [4, 6]);
        assert_eq!(layout.block_extent(), [2, 2]);
        assert_eq!(layout.rectilinear_shape(), [2, 2]);
        assert_eq!(layout.major_orientation(), MajorOrientation::BlockedRow);
    }

    #[test]
    fn decomposition_uses_the_tiled_rhs_extent() {
        let layout = fixture();
        let address = layout.to_address([3, 5]).unwrap();
        assert_eq!(layout.to_index(&address), [3, 5]);
        assert_eq!(address.0.row, 1);
        assert_eq!(address.0.off, 1);
        assert_eq!(address.1, 5);
    }

    #[test]
    fn product_navigation_round_trips_every_manifest_address() {
        let layout = fixture();
        let range = layout.address_range().unwrap();
        let mut cursor = range.least;
        let mut count = 0;
        loop {
            let index = layout.to_index(&cursor);
            assert_eq!(layout.to_address(index), Some(cursor));
            count += 1;
            let Some(next) = layout.next_addr(&cursor) else {
                break;
            };
            assert_eq!(layout.prev_addr(&next), Some(cursor));
            cursor = next;
        }
        assert_eq!(count, 12);
    }

    #[test]
    fn rhs_is_tiled_by_construction() {
        let layout = fixture();
        assert_eq!(layout.inner.logical_shape(), [2, 3]);
        assert_eq!(layout.inner.inner().logical_shape(), [2, 3]);
    }

    #[test]
    fn nested_addresses_are_not_flattened_into_manifest_ordinals() {
        let outer = Dense::row([2, 1]);
        let padded = PaddedDense::row([2, 2], [4, 2]).unwrap();
        let layout = Nest::new(outer, Tiled::new(padded));
        let first = layout.to_address([0, 1]).unwrap();
        let second = layout.to_address([2, 0]).unwrap();
        assert_ne!(first, second);
        let plan = layout.storage_plan().unwrap();
        assert_ne!(plan.locate(&first), plan.locate(&second));
    }

    #[test]
    fn construction_rejects_extent_overflow() {
        let outer = Dense::row([usize::MAX]);
        let inner = Tiled::new(Dense::row([2]));
        assert_eq!(
            Nest::try_new(outer, inner),
            Err(NestBuildError {
                axis: 0,
                outer_extent: usize::MAX,
                tile_extent: 2,
            })
        );
    }
}
