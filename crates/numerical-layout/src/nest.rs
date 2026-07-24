use crate::{AddressRange, Index, Layout, MajorOrientation, RectilinearLayout};
use std::cmp::Ordering;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NestError<const R: usize> {
    pub tile: Index<R>,
    pub inner_block_extent: Index<R>,
}

/// Associative, noncommutative layout composition.
///
/// The stored tile is block-level metadata and must equal the inner layout's
/// block extent. Element-coordinate decomposition always uses the inner
/// *logical shape*, never `tile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nest<Outer, Inner, const R: usize> {
    pub outer: Outer,
    pub tile: Index<R>,
    pub inner: Inner,
}

impl<Outer, Inner, const R: usize> Nest<Outer, Inner, R>
where
    Inner: Layout<R>,
{
    pub fn new(outer: Outer, tile: Index<R>, inner: Inner) -> Result<Self, NestError<R>> {
        let inner_block_extent = inner.block_extent();
        if tile != inner_block_extent {
            return Err(NestError {
                tile,
                inner_block_extent,
            });
        }
        Ok(Self { outer, tile, inner })
    }

    fn decompose(&self, index: Index<R>) -> (Index<R>, Index<R>) {
        let inner_shape = self.inner.logical_shape();
        (
            std::array::from_fn(|axis| index[axis] / inner_shape[axis]),
            std::array::from_fn(|axis| index[axis] % inner_shape[axis]),
        )
    }
}

impl<Outer, Inner, const R: usize> Layout<R> for Nest<Outer, Inner, R>
where
    Outer: Layout<R>,
    Inner: Layout<R>,
{
    type Address = (Outer::Address, Inner::Address);
    type LogicalForm = Nest<Outer::LogicalForm, Inner::LogicalForm, R>;

    fn logical_shape(&self) -> Index<R> {
        let outer = self.outer.logical_shape();
        let inner = self.inner.logical_shape();
        std::array::from_fn(|axis| outer[axis].saturating_mul(inner[axis]))
    }

    fn block_extent(&self) -> Index<R> {
        self.outer.logical_shape()
    }

    fn address_rank(&self, address: &Self::Address) -> Option<usize> {
        // Flat interpretation exists iff both levels have one: the nest
        // enumerates inner-exhaust-then-outer-step, so the ordinal is
        // outer_ordinal * inner_volume + inner_ordinal.
        let outer_ord = self.outer.address_rank(&address.0)?;
        let inner_ord = self.inner.address_rank(&address.1)?;
        // Stride is the MANIFEST address count of the inner layout (equals
        // logical volume for dense inners, nnz for sparse inners).
        let inner_manifest = self
            .inner
            .address_range()
            .map(|r| self.inner.address_pop_count(&r))?;
        Some(outer_ord * inner_manifest + inner_ord)
    }

    fn logical_form(&self) -> Self::LogicalForm {
        let outer = self.outer.logical_form();
        let inner = self.inner.logical_form();
        let tile = inner.block_extent();
        Nest { outer, tile, inner }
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
        // Closed form: split on the outer component instead of stepping.
        // Same-outer: delegate to the inner. Different-outer: partial inner
        // count at each end plus full inner strides for the outer addresses
        // strictly between. O(depth) for dense compositions instead of the
        // O(n) next_addr walk this replaces.
        let lo = &range.least;
        let hi = &range.greatest;
        if lo.0 == hi.0 {
            return self.inner.address_pop_count(&AddressRange {
                least: lo.1.clone(),
                greatest: hi.1.clone(),
            });
        }
        let Some(inner_range) = self.inner.address_range() else {
            return 0;
        };
        let inner_full = self.inner.address_pop_count(&inner_range);
        // count from lo.1 to inner greatest
        let head = self.inner.address_pop_count(&AddressRange {
            least: lo.1.clone(),
            greatest: inner_range.greatest.clone(),
        });
        // count from inner least to hi.1
        let tail = self.inner.address_pop_count(&AddressRange {
            least: inner_range.least.clone(),
            greatest: hi.1.clone(),
        });
        // outer addresses strictly between lo.0 and hi.0
        let outer_span = self.outer.address_pop_count(&AddressRange {
            least: lo.0.clone(),
            greatest: hi.0.clone(),
        });
        let middle = outer_span.saturating_sub(2);
        head + middle.saturating_mul(inner_full) + tail
    }
}

impl<Outer, Inner, const R: usize> RectilinearLayout<R> for Nest<Outer, Inner, R>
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
    // rectangular (non-square) tile: core laws must hold with per-axis
    // asymmetric extents — the BLIS 6x16-style register tile as a layout.
    #[test]
    fn depth3_nested_layout_builds() {
        use crate::{Dense, Layout, Nest};
        let slab = Dense::column([8usize, 4usize]);
        let page_grid = Dense::row([1usize, 3usize]);
        let page = Nest::new(page_grid, slab.block_extent(), slab).unwrap();
        assert_eq!(page.logical_shape(), [8, 12]);
        let store_grid = Dense::row([1usize, 2usize]);
        let store = Nest::new(store_grid, page.block_extent(), page).unwrap();
        assert_eq!(store.logical_shape(), [8, 24]);
        let addr = store.to_address([3, 17]).unwrap();
        let ord = store.address_rank(&addr).unwrap();
        // Verify ordinal is the enumeration rank (walk next_addr and count)
        let range = store.address_range().unwrap();
        let mut cursor = range.least.clone();
        let mut expected_ord = 0usize;
        loop {
            if cursor == addr { break; }
            expected_ord += 1;
            cursor = store.next_addr(&cursor).expect("walk");
        }
        assert_eq!(ord, expected_ord, "ordinal must equal enumeration rank");
        let idx = store.to_index(&addr);
        assert_eq!(idx, [3, 17]);
    }

        #[test]
    fn rectangular_tile_nest_passes_core_laws() {
        use crate::{Dense, Layout};
        use crate::tests::assert_core_laws;
        // inner tile 16 wide (x) by 6 tall (y); outer grid 2x3.
        let inner = Dense::row([16, 6]);
        let outer = Dense::row([2, 3]);
        let nest = crate::Nest::new(outer, inner.block_extent(), inner).unwrap();
        assert_eq!(nest.logical_shape(), [32, 18]);
        assert_core_laws(&nest);
    }

    // ordinal law at depth 2 with the new address_as_usize
    #[test]
    fn nested_ordinals_are_enumeration_rank() {
        use crate::{Dense, Layout};
        let inner = Dense::row([4, 4]);
        let outer = Dense::row([3, 3]);
        let nest = crate::Nest::new(outer, inner.block_extent(), inner).unwrap();
        let range = nest.address_range().unwrap();
        let mut cursor = range.least.clone();
        let mut ordinal = 0usize;
        loop {
            assert_eq!(nest.address_rank(&cursor), Some(ordinal));
            ordinal += 1;
            let Some(next) = nest.next_addr(&cursor) else { break };
            cursor = next;
        }
        assert_eq!(ordinal, 12 * 12);
    }

    use super::*;
    use crate::{Csr, Dense};

    fn fixture() -> Nest<Csr, Dense<2>, 2> {
        let (outer, _) = Csr::try_from_coords(2, 2, &[(0, 0), (1, 1)]).unwrap();
        let inner = Dense::row([2, 3]);
        Nest::new(outer, [2, 3], inner).unwrap()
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
    fn decomposition_uses_inner_logical_shape_not_tile_metadata() {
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
    fn tile_must_equal_inner_block_extent() {
        let (outer, _) = Csr::try_from_coords(1, 1, &[(0, 0)]).unwrap();
        let inner = Dense::row([2, 3]);
        assert_eq!(
            Nest::new(outer, [1, 1], inner).unwrap_err(),
            NestError {
                tile: [1, 1],
                inner_block_extent: [2, 3]
            }
        );
    }
}
