use crate::{
    AddressRange, Dense, DenseOrder, Index, Layout, MajorOrientation, RectilinearLayout,
};
use std::cmp::Ordering;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaddedDenseError<const R: usize> {
    pub logical_shape: Index<R>,
    pub allocation_shape: Index<R>,
}

/// An exact dense logical object stored in a larger dense allocation.
///
/// Manifest traversal enumerates only logical elements and skips allocation
/// padding. Flat addresses retain their physical offsets, so padding may make
/// consecutive manifest addresses non-consecutive integers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaddedDense<const R: usize> {
    logical: Dense<R>,
    allocation: Dense<R>,
}

impl<const R: usize> PaddedDense<R> {
    pub fn row(
        logical_shape: Index<R>,
        allocation_shape: Index<R>,
    ) -> Result<Self, PaddedDenseError<R>> {
        Self::new(logical_shape, allocation_shape, DenseOrder::Row)
    }

    pub fn column(
        logical_shape: Index<R>,
        allocation_shape: Index<R>,
    ) -> Result<Self, PaddedDenseError<R>> {
        Self::new(logical_shape, allocation_shape, DenseOrder::Column)
    }

    pub fn new(
        logical_shape: Index<R>,
        allocation_shape: Index<R>,
        order: DenseOrder,
    ) -> Result<Self, PaddedDenseError<R>> {
        if logical_shape
            .iter()
            .zip(allocation_shape)
            .any(|(&logical, allocation)| logical > allocation)
        {
            return Err(PaddedDenseError {
                logical_shape,
                allocation_shape,
            });
        }
        Ok(Self {
            logical: Dense::new(logical_shape, order),
            allocation: Dense::new(allocation_shape, order),
        })
    }

    pub fn allocation_shape(&self) -> Index<R> {
        self.allocation.logical_shape()
    }

    pub fn allocation_len(&self) -> usize {
        self.allocation.len()
    }

    pub fn order(&self) -> DenseOrder {
        self.logical.order()
    }

    fn try_to_index(&self, address: usize) -> Option<Index<R>> {
        self.allocation.address_as_usize(&address)?;
        let index = self.allocation.to_index(&address);
        self.logical.contains(&index).then_some(index)
    }

    fn logical_ordinal(&self, address: usize) -> Option<usize> {
        self.logical.to_address(self.try_to_index(address)?)
    }

    fn address_at_ordinal(&self, ordinal: usize) -> Option<usize> {
        if ordinal >= self.logical.len() {
            return None;
        }
        self.allocation
            .to_address(self.logical.to_index(&ordinal))
    }
}

impl<const R: usize> Layout<R> for PaddedDense<R> {
    type Address = usize;
    type LogicalForm = Dense<R>;

    fn logical_shape(&self) -> Index<R> {
        self.logical.logical_shape()
    }

    fn block_extent(&self) -> Index<R> {
        self.logical_shape()
    }

    fn logical_form(&self) -> Self::LogicalForm {
        self.logical.clone()
    }

    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
        self.logical.compare_index(left, right)
    }

    fn to_address(&self, index: Index<R>) -> Option<Self::Address> {
        self.logical
            .contains(&index)
            .then(|| self.allocation.to_address(index))
            .flatten()
    }

    fn to_index(&self, address: &Self::Address) -> Index<R> {
        self.try_to_index(*address)
            .expect("PaddedDense::to_index requires a manifest address")
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        Some(AddressRange {
            least: self.address_at_ordinal(0)?,
            greatest: self.address_at_ordinal(self.logical.len().checked_sub(1)?)?,
        })
    }

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.address_at_ordinal(self.logical_ordinal(*address)?.checked_add(1)?)
    }

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.address_at_ordinal(self.logical_ordinal(*address)?.checked_sub(1)?)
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
        let Some(least) = self.logical_ordinal(range.least) else {
            return 0;
        };
        let Some(greatest) = self.logical_ordinal(range.greatest) else {
            return 0;
        };
        greatest
            .checked_sub(least)
            .map_or(0, |distance| distance + 1)
    }

    fn affine_address_shift(
        &self,
        address: &Self::Address,
        displacement: isize,
    ) -> Option<Self::Address> {
        let shifted = self
            .logical_ordinal(*address)?
            .checked_add_signed(displacement)?;
        self.address_at_ordinal(shifted)
    }

    fn address_as_usize(&self, address: &Self::Address) -> Option<usize> {
        self.try_to_index(*address).map(|_| *address)
    }
}

impl<const R: usize> RectilinearLayout<R> for PaddedDense<R> {
    fn major_orientation(&self) -> MajorOrientation {
        match self.order() {
            DenseOrder::Row => MajorOrientation::Rowed,
            DenseOrder::Column => MajorOrientation::Columned,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traversal_skips_physical_padding_and_keeps_exact_logical_shape() {
        let layout = PaddedDense::row([17, 3], [32, 3]).unwrap();
        assert_eq!(layout.logical_shape(), [17, 3]);
        assert_eq!(layout.allocation_shape(), [32, 3]);
        assert_eq!(layout.allocation_len(), 96);
        assert_eq!(layout.to_address([16, 0]), Some(16));
        assert_eq!(layout.next_addr(&16), Some(32));
        assert_eq!(layout.prev_addr(&32), Some(16));
        assert_eq!(layout.to_index(&32), [0, 1]);
        assert_eq!(layout.address_as_usize(&17), None);

        let range = layout.address_range().unwrap();
        assert_eq!(range, AddressRange { least: 0, greatest: 80 });
        assert_eq!(layout.address_pop_count(&range), 51);

        let mut addresses = Vec::new();
        let mut address = range.least;
        loop {
            addresses.push(address);
            let Some(next) = layout.next_addr(&address) else {
                break;
            };
            address = next;
        }
        assert_eq!(addresses.len(), 51);
        assert_eq!(&addresses[15..19], &[15, 16, 32, 33]);
        assert_eq!(layout.affine_address_shift(&15, 2), Some(32));
        assert_eq!(layout.logical_form(), Dense::row([17, 3]));
    }

    #[test]
    fn allocation_must_cover_logical_shape() {
        assert_eq!(
            PaddedDense::row([17, 3], [16, 3]).unwrap_err(),
            PaddedDenseError {
                logical_shape: [17, 3],
                allocation_shape: [16, 3],
            }
        );
    }
}
