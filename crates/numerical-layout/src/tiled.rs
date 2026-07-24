use crate::{AddressRange, Index, Layout};
use std::cmp::Ordering;

/// A layout whose logical extent is fixed for use as the right-hand side of
/// [`crate::Nest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tiled<L, const R: usize> {
    inner: L,
}

impl<L, const R: usize> Tiled<L, R>
where
    L: Layout<R>,
{
    pub fn new(inner: L) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &L {
        &self.inner
    }

    pub fn into_inner(self) -> L {
        self.inner
    }
}

impl<L, const R: usize> Layout<R> for Tiled<L, R>
where
    L: Layout<R>,
{
    type Address = L::Address;
    type LogicalForm = Tiled<L::LogicalForm, R>;

    fn logical_shape(&self) -> Index<R> {
        self.inner.logical_shape()
    }

    fn block_extent(&self) -> Index<R> {
        self.inner.logical_shape()
    }

    fn logical_form(&self) -> Self::LogicalForm {
        Tiled::new(self.inner.logical_form())
    }

    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
        self.inner.compare_index(left, right)
    }

    fn to_address(&self, index: Index<R>) -> Option<Self::Address> {
        self.inner.to_address(index)
    }

    fn to_index(&self, address: &Self::Address) -> Index<R> {
        self.inner.to_index(address)
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        self.inner.address_range()
    }

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.inner.next_addr(address)
    }

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.inner.prev_addr(address)
    }

    fn seek_ge_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        self.inner.seek_ge_from(from, hint)
    }

    fn seek_le_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        self.inner.seek_le_from(from, hint)
    }

    fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
        self.inner.address_pop_count(range)
    }

    fn affine_address_shift(
        &self,
        address: &Self::Address,
        displacement: isize,
    ) -> Option<Self::Address> {
        self.inner.affine_address_shift(address, displacement)
    }
}
