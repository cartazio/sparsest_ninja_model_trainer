use crate::{AddressRange, Index, Layout, MajorOrientation, RectilinearLayout};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaddedLayoutError<const R: usize> {
    pub logical_shape: Index<R>,
    pub physical_shape: Index<R>,
}

/// A logical subextent backed by the complete physical layout.
///
/// Allocation interpreters recurse through `physical`; traversal exposes only
/// logical coordinates. Padding is representation capacity, not an additional
/// hierarchy level and not a varying tail layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Padded<L, const R: usize> {
    physical: L,
    logical_shape: Index<R>,
}

impl<L, const R: usize> Padded<L, R>
where
    L: Layout<R>,
{
    pub fn new(physical: L, logical_shape: Index<R>) -> Result<Self, PaddedLayoutError<R>> {
        let physical_shape = physical.logical_shape();
        if logical_shape
            .iter()
            .zip(physical_shape)
            .any(|(&logical, physical)| logical > physical)
        {
            return Err(PaddedLayoutError {
                logical_shape,
                physical_shape,
            });
        }
        Ok(Self {
            physical,
            logical_shape,
        })
    }

    pub fn physical(&self) -> &L {
        &self.physical
    }

    fn first_manifest_at_or_after(&self, address: L::Address) -> Option<(Index<R>, L::Address)> {
        let mut cursor = address;
        loop {
            let index = self.physical.to_index(&cursor);
            if self.contains(&index) {
                return Some((index, cursor));
            }
            cursor = self.physical.next_addr(&cursor)?;
        }
    }

    fn first_manifest_at_or_before(&self, address: L::Address) -> Option<(Index<R>, L::Address)> {
        let mut cursor = address;
        loop {
            let index = self.physical.to_index(&cursor);
            if self.contains(&index) {
                return Some((index, cursor));
            }
            cursor = self.physical.prev_addr(&cursor)?;
        }
    }
}

impl<L, const R: usize> Layout<R> for Padded<L, R>
where
    L: Layout<R>,
{
    type Address = L::Address;
    type LogicalForm = Padded<L::LogicalForm, R>;

    fn logical_shape(&self) -> Index<R> {
        self.logical_shape
    }

    fn block_extent(&self) -> Index<R> {
        let physical_shape = self.physical.logical_shape();
        let physical_blocks = self.physical.block_extent();
        std::array::from_fn(|axis| {
            if self.logical_shape[axis] == 0 {
                return 0;
            }
            let block_width = physical_shape[axis]
                .checked_div(physical_blocks[axis])
                .expect("nonempty physical layouts have nonzero block extents");
            self.logical_shape[axis].div_ceil(block_width)
        })
    }

    fn logical_form(&self) -> Self::LogicalForm {
        Padded::new(self.physical.logical_form(), self.logical_shape)
            .expect("logical-form shape must continue to cover the logical extent")
    }

    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
        self.physical.compare_index(left, right)
    }

    fn to_address(&self, index: Index<R>) -> Option<Self::Address> {
        self.contains(&index)
            .then(|| self.physical.to_address(index))
            .flatten()
    }

    fn to_index(&self, address: &Self::Address) -> Index<R> {
        let index = self.physical.to_index(address);
        assert!(
            self.contains(&index),
            "Padded::to_index requires a logical manifest address"
        );
        index
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        let physical = self.physical.address_range()?;
        Some(AddressRange {
            least: self.first_manifest_at_or_after(physical.least)?.1,
            greatest: self.first_manifest_at_or_before(physical.greatest)?.1,
        })
    }

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.first_manifest_at_or_after(self.physical.next_addr(address)?)
            .map(|(_, address)| address)
    }

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.first_manifest_at_or_before(self.physical.prev_addr(address)?)
            .map(|(_, address)| address)
    }

    fn seek_ge_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        if !self.contains(&from) {
            return None;
        }
        let (_, address) = self.physical.seek_ge_from(from, hint)?;
        self.first_manifest_at_or_after(address)
    }

    fn seek_le_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        if !self.contains(&from) {
            return None;
        }
        let (_, address) = self.physical.seek_le_from(from, hint)?;
        self.first_manifest_at_or_before(address)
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

impl<L, const R: usize> RectilinearLayout<R> for Padded<L, R>
where
    L: RectilinearLayout<R>,
{
    fn major_orientation(&self) -> MajorOrientation {
        self.physical.major_orientation()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Nest, Rows, Tiled};

    #[test]
    fn nested_physical_tile_retains_full_capacity_and_logical_tail() {
        let physical = Nest::new(Rows::new([2]), Tiled::new(Rows::new([4])));
        let padded = Padded::new(physical, [5]).unwrap();

        assert_eq!(padded.logical_shape(), [5]);
        assert_eq!(padded.physical().logical_shape(), [8]);
        assert_eq!(
            padded.address_pop_count(&padded.address_range().unwrap()),
            5
        );
        assert_eq!(
            padded
                .to_address([4])
                .map(|address| padded.to_index(&address)),
            Some([4])
        );
        assert_eq!(padded.to_address([5]), None);
    }
}
