//! Segmented, zero-copy concatenation along the slowest logical axis.
//!
//! [`StaticPaged`] retains one concrete page-layout type and therefore retains
//! its concrete address type. [`Paged`] permits heterogeneous page-layout
//! types. Its address records a page and a manifest ordinal within that page;
//! concrete addresses remain scoped to the erased page implementation.
//!
//! Paging describes segmented storage. It does not manufacture a flat-buffer
//! address across independently owned pages.

use crate::{
    allocation::{AllocationRequirements, DeriveAllocationRequirements, ErasedAddressStoragePlan},
    AddressRange, Dense, DenseOrder, Index, Layout, MajorOrientation, RectilinearLayout,
};
use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PagedBuildError {
    RankZero,
    Empty,
    OrientationMismatch {
        page: usize,
        expected: MajorOrientation,
        actual: MajorOrientation,
    },
    LogicalExtentMismatch {
        page: usize,
        axis: usize,
        expected: usize,
        actual: usize,
    },
    BlockExtentMismatch {
        page: usize,
        axis: usize,
        expected: usize,
        actual: usize,
    },
    LogicalExtentOverflow,
    BlockExtentOverflow,
    AddressCountOverflow,
}

impl fmt::Display for PagedBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid paged layout: {self:?}")
    }
}

impl std::error::Error for PagedBuildError {}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PageDescriptor<const R: usize> {
    logical_shape: Index<R>,
    block_extent: Index<R>,
    orientation: MajorOrientation,
    address_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PageTable<const R: usize> {
    logical_starts: Vec<usize>,
    address_starts: Vec<usize>,
    logical_shape: Index<R>,
    block_extent: Index<R>,
    outer_axis: usize,
    orientation: MajorOrientation,
}

impl<const R: usize> PageTable<R> {
    fn new(descriptors: &[PageDescriptor<R>]) -> Result<Self, PagedBuildError> {
        if R == 0 {
            return Err(PagedBuildError::RankZero);
        }
        let Some(first) = descriptors.first() else {
            return Err(PagedBuildError::Empty);
        };
        let orientation = first.orientation;
        let outer_axis = outermost_axis::<R>(orientation);
        let mut logical_shape = first.logical_shape;
        let mut block_extent = first.block_extent;
        let mut logical_starts = Vec::with_capacity(descriptors.len() + 1);
        let mut address_starts = Vec::with_capacity(descriptors.len() + 1);
        logical_starts.push(0);
        address_starts.push(0);

        let mut logical_outer = 0usize;
        let mut block_outer = 0usize;
        let mut addresses = 0usize;

        for (page, descriptor) in descriptors.iter().enumerate() {
            if descriptor.orientation != orientation {
                return Err(PagedBuildError::OrientationMismatch {
                    page,
                    expected: orientation,
                    actual: descriptor.orientation,
                });
            }
            for axis in 0..R {
                if axis == outer_axis {
                    continue;
                }
                if descriptor.logical_shape[axis] != first.logical_shape[axis] {
                    return Err(PagedBuildError::LogicalExtentMismatch {
                        page,
                        axis,
                        expected: first.logical_shape[axis],
                        actual: descriptor.logical_shape[axis],
                    });
                }
                if descriptor.block_extent[axis] != first.block_extent[axis] {
                    return Err(PagedBuildError::BlockExtentMismatch {
                        page,
                        axis,
                        expected: first.block_extent[axis],
                        actual: descriptor.block_extent[axis],
                    });
                }
            }

            logical_outer = logical_outer
                .checked_add(descriptor.logical_shape[outer_axis])
                .ok_or(PagedBuildError::LogicalExtentOverflow)?;
            block_outer = block_outer
                .checked_add(descriptor.block_extent[outer_axis])
                .ok_or(PagedBuildError::BlockExtentOverflow)?;
            addresses = addresses
                .checked_add(descriptor.address_count)
                .ok_or(PagedBuildError::AddressCountOverflow)?;
            logical_starts.push(logical_outer);
            address_starts.push(addresses);
        }

        logical_shape[outer_axis] = logical_outer;
        block_extent[outer_axis] = block_outer;
        Ok(Self {
            logical_starts,
            address_starts,
            logical_shape,
            block_extent,
            outer_axis,
            orientation,
        })
    }

    fn address_count(&self) -> usize {
        *self
            .address_starts
            .last()
            .expect("page table has a terminal")
    }

    fn logical_page(&self, outer: usize) -> Option<(usize, usize)> {
        if outer >= self.logical_shape[self.outer_axis] {
            return None;
        }
        let page = self.logical_starts.partition_point(|&start| start <= outer) - 1;
        Some((page, outer - self.logical_starts[page]))
    }

    fn address_page(&self, ordinal: usize) -> Option<(usize, usize)> {
        if ordinal >= self.address_count() {
            return None;
        }
        let page = self
            .address_starts
            .partition_point(|&start| start <= ordinal)
            - 1;
        Some((page, ordinal - self.address_starts[page]))
    }

    fn page_address_count(&self, page: usize) -> Option<usize> {
        self.address_starts
            .get(page + 1)?
            .checked_sub(*self.address_starts.get(page)?)
    }

    fn global_ordinal(&self, page: usize, local: usize) -> Option<usize> {
        (local < self.page_address_count(page)?)
            .then(|| self.address_starts[page].checked_add(local))
            .flatten()
    }

    fn decompose_index(&self, index: Index<R>) -> Option<(usize, Index<R>)> {
        let (page, local_outer) = self.logical_page(index[self.outer_axis])?;
        let mut local = index;
        local[self.outer_axis] = local_outer;
        Some((page, local))
    }

    fn recompose_index(&self, page: usize, local: Index<R>) -> Index<R> {
        let mut global = local;
        global[self.outer_axis] = global[self.outer_axis]
            .checked_add(self.logical_starts[page])
            .expect("validated logical page starts cannot overflow");
        global
    }
}

fn outermost_axis<const R: usize>(orientation: MajorOrientation) -> usize {
    match orientation {
        MajorOrientation::Rowed | MajorOrientation::BlockedRow => R - 1,
        MajorOrientation::Columned | MajorOrientation::BlockedColumn => 0,
    }
}

fn dense_order(orientation: MajorOrientation) -> DenseOrder {
    match orientation {
        MajorOrientation::Rowed | MajorOrientation::BlockedRow => DenseOrder::Row,
        MajorOrientation::Columned | MajorOrientation::BlockedColumn => DenseOrder::Column,
    }
}

fn compare_by_orientation<const R: usize>(
    orientation: MajorOrientation,
    left: &Index<R>,
    right: &Index<R>,
) -> Ordering {
    match orientation {
        MajorOrientation::Rowed | MajorOrientation::BlockedRow => {
            for axis in (0..R).rev() {
                match left[axis].cmp(&right[axis]) {
                    Ordering::Equal => {}
                    result => return result,
                }
            }
        }
        MajorOrientation::Columned | MajorOrientation::BlockedColumn => {
            for axis in 0..R {
                match left[axis].cmp(&right[axis]) {
                    Ordering::Equal => {}
                    result => return result,
                }
            }
        }
    }
    Ordering::Equal
}

fn manifest_address_count<L, const R: usize>(layout: &L) -> usize
where
    L: Layout<R>,
{
    layout
        .address_range()
        .map_or(0, |range| layout.address_pop_count(&range))
}

fn manifest_ordinal<L, const R: usize>(layout: &L, address: &L::Address) -> Option<usize>
where
    L: Layout<R>,
{
    let range = layout.address_range()?;
    let count = layout.address_pop_count(&AddressRange {
        least: range.least.clone(),
        greatest: address.clone(),
    });
    let ordinal = count.checked_sub(1)?;
    (layout.affine_address_shift(&range.least, isize::try_from(ordinal).ok()?)? == *address)
        .then_some(ordinal)
}

fn manifest_address_at<L, const R: usize>(layout: &L, ordinal: usize) -> Option<L::Address>
where
    L: Layout<R>,
{
    let least = layout.address_range()?.least;
    layout.affine_address_shift(&least, isize::try_from(ordinal).ok()?)
}

// =========================================================================
// Static pages
// =========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticPagedAddress<A> {
    pub page: usize,
    pub inner: A,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticPaged<L, const R: usize>
where
    L: Layout<R>,
{
    pages: Vec<L>,
    table: PageTable<R>,
}

impl<L, const R: usize> StaticPaged<L, R>
where
    L: Layout<R> + RectilinearLayout<R>,
{
    pub fn new(pages: Vec<L>) -> Result<Self, PagedBuildError> {
        let descriptors: Vec<_> = pages
            .iter()
            .map(|page| PageDescriptor {
                logical_shape: page.logical_shape(),
                block_extent: page.block_extent(),
                orientation: page.major_orientation(),
                address_count: manifest_address_count(page),
            })
            .collect();
        Ok(Self {
            table: PageTable::new(&descriptors)?,
            pages,
        })
    }

    pub fn pages(&self) -> &[L] {
        &self.pages
    }

    fn address_at_global(&self, ordinal: usize) -> Option<StaticPagedAddress<L::Address>> {
        let (page, local) = self.table.address_page(ordinal)?;
        Some(StaticPagedAddress {
            page,
            inner: manifest_address_at(&self.pages[page], local)?,
        })
    }

    fn global_ordinal(&self, address: &StaticPagedAddress<L::Address>) -> Option<usize> {
        let page = self.pages.get(address.page)?;
        self.table
            .global_ordinal(address.page, manifest_ordinal(page, &address.inner)?)
    }
}

impl<L, const R: usize> Layout<R> for StaticPaged<L, R>
where
    L: Layout<R> + RectilinearLayout<R>,
{
    type Address = StaticPagedAddress<L::Address>;
    type LogicalForm = Dense<R>;

    fn logical_shape(&self) -> Index<R> {
        self.table.logical_shape
    }

    fn block_extent(&self) -> Index<R> {
        self.table.block_extent
    }

    fn logical_form(&self) -> Self::LogicalForm {
        Dense::new(self.logical_shape(), dense_order(self.table.orientation))
    }

    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
        match left[self.table.outer_axis].cmp(&right[self.table.outer_axis]) {
            Ordering::Equal => {
                if let Some((page, local_left)) = self.table.decompose_index(*left) {
                    if let Some((right_page, local_right)) = self.table.decompose_index(*right) {
                        if page == right_page {
                            return self.pages[page].compare_index(&local_left, &local_right);
                        }
                    }
                }
                compare_by_orientation(self.table.orientation, left, right)
            }
            result => result,
        }
    }

    fn to_address(&self, index: Index<R>) -> Option<Self::Address> {
        let (page, local) = self.table.decompose_index(index)?;
        Some(StaticPagedAddress {
            page,
            inner: self.pages[page].to_address(local)?,
        })
    }

    fn to_index(&self, address: &Self::Address) -> Index<R> {
        let page = self
            .pages
            .get(address.page)
            .expect("StaticPaged::to_index requires a valid page");
        self.table
            .recompose_index(address.page, page.to_index(&address.inner))
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        let count = self.table.address_count();
        Some(AddressRange {
            least: self.address_at_global(0)?,
            greatest: self.address_at_global(count.checked_sub(1)?)?,
        })
    }

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.address_at_global(self.global_ordinal(address)?.checked_add(1)?)
    }

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.address_at_global(self.global_ordinal(address)?.checked_sub(1)?)
    }

    fn seek_ge_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        if !self.contains(&from) {
            return None;
        }
        let (page, local) = self.table.decompose_index(from)?;
        let local_hint = hint
            .filter(|address| address.page == page)
            .map(|address| &address.inner);
        if let Some((found, inner)) = self.pages[page].seek_ge_from(local, local_hint) {
            return Some((
                self.table.recompose_index(page, found),
                StaticPagedAddress { page, inner },
            ));
        }
        let ordinal = self.table.address_starts[page + 1];
        let address = self.address_at_global(ordinal)?;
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
        let (page, local) = self.table.decompose_index(from)?;
        let local_hint = hint
            .filter(|address| address.page == page)
            .map(|address| &address.inner);
        if let Some((found, inner)) = self.pages[page].seek_le_from(local, local_hint) {
            return Some((
                self.table.recompose_index(page, found),
                StaticPagedAddress { page, inner },
            ));
        }
        let ordinal = self.table.address_starts[page].checked_sub(1)?;
        let address = self.address_at_global(ordinal)?;
        Some((self.to_index(&address), address))
    }

    fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
        let Some(least) = self.global_ordinal(&range.least) else {
            return 0;
        };
        let Some(greatest) = self.global_ordinal(&range.greatest) else {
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
        let ordinal = self
            .global_ordinal(address)?
            .checked_add_signed(displacement)?;
        self.address_at_global(ordinal)
    }
}

impl<L, const R: usize> RectilinearLayout<R> for StaticPaged<L, R>
where
    L: Layout<R> + RectilinearLayout<R>,
{
    fn major_orientation(&self) -> MajorOrientation {
        self.table.orientation
    }
}

// =========================================================================
// Existential pages
// =========================================================================

trait DynamicPage<const R: usize>: Send + Sync {
    fn descriptor(&self) -> PageDescriptor<R>;
    fn allocation_requirements(&self) -> AllocationRequirements;
    fn erased_storage_plan(&self) -> ErasedAddressStoragePlan;
    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering;
    fn ordinal_of(&self, index: Index<R>) -> Option<usize>;
    fn index_at(&self, ordinal: usize) -> Option<Index<R>>;
    fn seek_ge_ordinal(&self, from: Index<R>, hint: Option<usize>) -> Option<(Index<R>, usize)>;
    fn seek_le_ordinal(&self, from: Index<R>, hint: Option<usize>) -> Option<(Index<R>, usize)>;
}

impl<L, const R: usize> DynamicPage<R> for L
where
    L: Layout<R> + RectilinearLayout<R> + DeriveAllocationRequirements<R> + Send + Sync + 'static,
{
    fn descriptor(&self) -> PageDescriptor<R> {
        PageDescriptor {
            logical_shape: self.logical_shape(),
            block_extent: self.block_extent(),
            orientation: self.major_orientation(),
            address_count: manifest_address_count(self),
        }
    }

    fn allocation_requirements(&self) -> AllocationRequirements {
        DeriveAllocationRequirements::allocation_requirements(self)
            .expect("validated page allocation requirements cannot overflow")
    }

    fn erased_storage_plan(&self) -> ErasedAddressStoragePlan {
        DeriveAllocationRequirements::storage_plan(self)
            .expect("validated page storage plan cannot overflow")
            .into()
    }

    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
        Layout::compare_index(self, left, right)
    }

    fn ordinal_of(&self, index: Index<R>) -> Option<usize> {
        manifest_ordinal(self, &self.to_address(index)?)
    }

    fn index_at(&self, ordinal: usize) -> Option<Index<R>> {
        Some(self.to_index(&manifest_address_at(self, ordinal)?))
    }

    fn seek_ge_ordinal(&self, from: Index<R>, hint: Option<usize>) -> Option<(Index<R>, usize)> {
        let hint = hint.and_then(|ordinal| manifest_address_at(self, ordinal));
        let (index, address) = Layout::seek_ge_from(self, from, hint.as_ref())?;
        Some((index, manifest_ordinal(self, &address)?))
    }

    fn seek_le_ordinal(&self, from: Index<R>, hint: Option<usize>) -> Option<(Index<R>, usize)> {
        let hint = hint.and_then(|ordinal| manifest_address_at(self, ordinal));
        let (index, address) = Layout::seek_le_from(self, from, hint.as_ref())?;
        Some((index, manifest_ordinal(self, &address)?))
    }
}

#[derive(Clone)]
pub struct ErasedPage<const R: usize>(Arc<dyn DynamicPage<R>>);

impl<const R: usize> ErasedPage<R> {
    #[allow(private_bounds)]
    pub fn new<L>(layout: L) -> Self
    where
        L: Layout<R>
            + RectilinearLayout<R>
            + DeriveAllocationRequirements<R>
            + Send
            + Sync
            + 'static,
    {
        Self(Arc::new(layout))
    }

    pub(crate) fn allocation_requirements(&self) -> AllocationRequirements {
        // Dynamic pages retain their constructor-derived requirement rather
        // than reinterpreting an erased address as a flat offset.
        self.0.allocation_requirements()
    }

    pub(crate) fn erased_storage_plan(&self) -> ErasedAddressStoragePlan {
        self.0.erased_storage_plan()
    }
}

impl<const R: usize> fmt::Debug for ErasedPage<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let descriptor = self.0.descriptor();
        f.debug_struct("ErasedPage")
            .field("logical_shape", &descriptor.logical_shape)
            .field("block_extent", &descriptor.block_extent)
            .field("orientation", &descriptor.orientation)
            .field("address_count", &descriptor.address_count)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedAddress {
    pub page: usize,
    pub ordinal: usize,
}

#[derive(Clone)]
pub struct Paged<const R: usize> {
    pages: Vec<ErasedPage<R>>,
    table: PageTable<R>,
}

impl<const R: usize> Paged<R> {
    pub fn new(pages: Vec<ErasedPage<R>>) -> Result<Self, PagedBuildError> {
        let descriptors: Vec<_> = pages.iter().map(|page| page.0.descriptor()).collect();
        Ok(Self {
            table: PageTable::new(&descriptors)?,
            pages,
        })
    }

    pub fn pages(&self) -> &[ErasedPage<R>] {
        &self.pages
    }

    fn address_at_global(&self, ordinal: usize) -> Option<PagedAddress> {
        let (page, local) = self.table.address_page(ordinal)?;
        Some(PagedAddress {
            page,
            ordinal: local,
        })
    }

    fn global_ordinal(&self, address: &PagedAddress) -> Option<usize> {
        self.table.global_ordinal(address.page, address.ordinal)
    }
}

impl<const R: usize> fmt::Debug for Paged<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Paged")
            .field("pages", &self.pages)
            .field("logical_shape", &self.table.logical_shape)
            .field("block_extent", &self.table.block_extent)
            .field("orientation", &self.table.orientation)
            .finish()
    }
}

impl<const R: usize> Layout<R> for Paged<R> {
    type Address = PagedAddress;
    type LogicalForm = Dense<R>;

    fn logical_shape(&self) -> Index<R> {
        self.table.logical_shape
    }

    fn block_extent(&self) -> Index<R> {
        self.table.block_extent
    }

    fn logical_form(&self) -> Self::LogicalForm {
        Dense::new(self.logical_shape(), dense_order(self.table.orientation))
    }

    fn compare_index(&self, left: &Index<R>, right: &Index<R>) -> Ordering {
        match left[self.table.outer_axis].cmp(&right[self.table.outer_axis]) {
            Ordering::Equal => {
                if let Some((page, local_left)) = self.table.decompose_index(*left) {
                    if let Some((right_page, local_right)) = self.table.decompose_index(*right) {
                        if page == right_page {
                            return self.pages[page].0.compare_index(&local_left, &local_right);
                        }
                    }
                }
                compare_by_orientation(self.table.orientation, left, right)
            }
            result => result,
        }
    }

    fn to_address(&self, index: Index<R>) -> Option<Self::Address> {
        let (page, local) = self.table.decompose_index(index)?;
        Some(PagedAddress {
            page,
            ordinal: self.pages[page].0.ordinal_of(local)?,
        })
    }

    fn to_index(&self, address: &Self::Address) -> Index<R> {
        let local = self
            .pages
            .get(address.page)
            .and_then(|page| page.0.index_at(address.ordinal))
            .expect("Paged::to_index requires a valid paged address");
        self.table.recompose_index(address.page, local)
    }

    fn address_range(&self) -> Option<AddressRange<Self::Address>> {
        let count = self.table.address_count();
        Some(AddressRange {
            least: self.address_at_global(0)?,
            greatest: self.address_at_global(count.checked_sub(1)?)?,
        })
    }

    fn next_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.address_at_global(self.global_ordinal(address)?.checked_add(1)?)
    }

    fn prev_addr(&self, address: &Self::Address) -> Option<Self::Address> {
        self.address_at_global(self.global_ordinal(address)?.checked_sub(1)?)
    }

    fn seek_ge_from(
        &self,
        from: Index<R>,
        hint: Option<&Self::Address>,
    ) -> Option<(Index<R>, Self::Address)> {
        if !self.contains(&from) {
            return None;
        }
        let (page, local) = self.table.decompose_index(from)?;
        let local_hint = hint
            .filter(|address| address.page == page)
            .map(|address| address.ordinal);
        if let Some((found, ordinal)) = self.pages[page].0.seek_ge_ordinal(local, local_hint) {
            return Some((
                self.table.recompose_index(page, found),
                PagedAddress { page, ordinal },
            ));
        }
        let address = self.address_at_global(self.table.address_starts[page + 1])?;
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
        let (page, local) = self.table.decompose_index(from)?;
        let local_hint = hint
            .filter(|address| address.page == page)
            .map(|address| address.ordinal);
        if let Some((found, ordinal)) = self.pages[page].0.seek_le_ordinal(local, local_hint) {
            return Some((
                self.table.recompose_index(page, found),
                PagedAddress { page, ordinal },
            ));
        }
        let address = self.address_at_global(self.table.address_starts[page].checked_sub(1)?)?;
        Some((self.to_index(&address), address))
    }

    fn address_pop_count(&self, range: &AddressRange<Self::Address>) -> usize {
        let Some(least) = self.global_ordinal(&range.least) else {
            return 0;
        };
        let Some(greatest) = self.global_ordinal(&range.greatest) else {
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
        let ordinal = self
            .global_ordinal(address)?
            .checked_add_signed(displacement)?;
        self.address_at_global(ordinal)
    }
}

impl<const R: usize> RectilinearLayout<R> for Paged<R> {
    fn major_orientation(&self) -> MajorOrientation {
        self.table.orientation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Csr, Nest, PaddedDense, Tiled};

    fn manifest_addresses<L, const R: usize>(layout: &L) -> Vec<L::Address>
    where
        L: Layout<R>,
    {
        let Some(range) = layout.address_range() else {
            return Vec::new();
        };
        let mut addresses = vec![range.least.clone()];
        let mut cursor = range.least;
        while let Some(next) = layout.next_addr(&cursor) {
            addresses.push(next.clone());
            cursor = next;
        }
        addresses
    }

    fn assert_segmented_laws<L, const R: usize>(layout: &L)
    where
        L: Layout<R>,
    {
        let addresses = manifest_addresses(layout);
        for (ordinal, address) in addresses.iter().enumerate() {
            let index = layout.to_index(address);
            assert_eq!(layout.to_address(index), Some(address.clone()));
            assert_eq!(
                layout.seek_ge_from(index, None),
                Some((index, address.clone()))
            );
            assert_eq!(
                layout.seek_le_from(index, None),
                Some((index, address.clone()))
            );
            assert_eq!(
                layout.prev_addr(address),
                ordinal
                    .checked_sub(1)
                    .map(|position| addresses[position].clone())
            );
            assert_eq!(
                layout.next_addr(address),
                addresses.get(ordinal + 1).cloned()
            );
            assert_eq!(
                layout.affine_address_shift(address, 0),
                Some(address.clone())
            );
            assert_eq!(
                layout.affine_address_shift(address, 1),
                addresses.get(ordinal + 1).cloned()
            );
            assert_eq!(
                layout.affine_address_shift(address, -1),
                ordinal
                    .checked_sub(1)
                    .map(|position| addresses[position].clone())
            );
            if let Some(next) = addresses.get(ordinal + 1) {
                assert_eq!(
                    layout.compare_index(&index, &layout.to_index(next)),
                    Ordering::Less
                );
            }
        }
        if let (Some(first), Some(last)) = (addresses.first(), addresses.last()) {
            assert_eq!(
                layout.address_pop_count(&AddressRange {
                    least: first.clone(),
                    greatest: last.clone(),
                }),
                addresses.len()
            );
        }
    }

    #[test]
    fn static_pages_retain_concrete_padded_addresses() {
        let pages = vec![
            PaddedDense::row([2, 2], [4, 2]).unwrap(),
            PaddedDense::row([2, 3], [4, 3]).unwrap(),
        ];
        let paged = StaticPaged::new(pages).unwrap();
        assert_eq!(paged.logical_shape(), [2, 5]);
        assert_eq!(
            paged.to_address([0, 2]),
            Some(StaticPagedAddress { page: 1, inner: 0 })
        );
        assert_segmented_laws(&paged);
    }

    #[test]
    fn existential_pages_cross_concrete_address_types_without_any() {
        let dense = ErasedPage::new(Dense::row([5, 2]));
        let sparse = ErasedPage::new(
            Csr::try_from_coords(3, 5, &[(0, 1), (2, 3), (2, 4)])
                .unwrap()
                .0,
        );
        let padded = ErasedPage::new(PaddedDense::row([5, 1], [8, 1]).unwrap());
        let paged = Paged::new(vec![dense, sparse, padded]).unwrap();

        assert_eq!(paged.logical_shape(), [5, 6]);
        assert_eq!(
            paged.address_range().unwrap().least,
            PagedAddress {
                page: 0,
                ordinal: 0
            }
        );
        assert_eq!(
            paged.address_range().unwrap().greatest,
            PagedAddress {
                page: 2,
                ordinal: 4
            }
        );
        assert_segmented_laws(&paged);
    }

    #[test]
    fn column_major_pages_concatenate_axis_zero() {
        let paged = StaticPaged::new(vec![
            Dense::column([2, 3]),
            Dense::column([4, 3]),
            Dense::column([1, 3]),
        ])
        .unwrap();

        assert_eq!(paged.logical_shape(), [7, 3]);
        assert_eq!(paged.major_orientation(), MajorOrientation::Columned);
        assert_eq!(
            paged.to_address([2, 1]),
            Some(StaticPagedAddress { page: 1, inner: 1 })
        );
        assert_segmented_laws(&paged);
    }

    #[test]
    fn page_orientation_must_match_outer_format_orientation() {
        assert_eq!(
            Paged::new(vec![
                ErasedPage::new(Dense::row([2, 3])),
                ErasedPage::new(Dense::column([2, 3])),
            ])
            .unwrap_err(),
            PagedBuildError::OrientationMismatch {
                page: 1,
                expected: MajorOrientation::Rowed,
                actual: MajorOrientation::Columned,
            }
        );
    }

    #[test]
    fn all_empty_manifests_keep_their_logical_extent() {
        let paged = Paged::new(vec![
            ErasedPage::new(Csr::new(2, 5, vec![0, 0, 0], vec![]).unwrap()),
            ErasedPage::new(Csr::new(3, 5, vec![0, 0, 0, 0], vec![]).unwrap()),
        ])
        .unwrap();

        assert_eq!(paged.logical_shape(), [5, 5]);
        assert_eq!(paged.address_range(), None);
        assert_eq!(paged.seek_ge_from([0, 0], None), None);
        assert_eq!(paged.seek_le_from([4, 4], None), None);
    }

    #[test]
    fn seeks_cross_empty_manifest_pages_and_page_seams() {
        let left = ErasedPage::new(Csr::try_from_coords(2, 5, &[(0, 1)]).unwrap().0);
        let empty = ErasedPage::new(Csr::new(2, 5, vec![0, 0, 0], vec![]).unwrap());
        let right = ErasedPage::new(Csr::try_from_coords(2, 5, &[(1, 3)]).unwrap().0);
        let paged = Paged::new(vec![left, empty, right]).unwrap();

        assert_eq!(paged.seek_ge_from([0, 2], None).unwrap().0, [3, 5]);
        assert_eq!(paged.seek_le_from([4, 3], None).unwrap().0, [1, 0]);
        assert_segmented_laws(&paged);
    }

    #[test]
    fn blocked_extent_is_concatenated_independently_of_logical_extent() {
        let outer_a = Csr::try_from_coords(2, 2, &[(0, 0)]).unwrap().0;
        let outer_b = Csr::try_from_coords(3, 2, &[(2, 1)]).unwrap().0;
        let inner = Dense::row([2, 3]);
        let a = Nest::new(outer_a, Tiled::new(inner.clone()));
        let b = Nest::new(outer_b, Tiled::new(inner));
        let paged = StaticPaged::new(vec![a, b]).unwrap();

        assert_eq!(paged.logical_shape(), [4, 15]);
        assert_eq!(paged.block_extent(), [2, 5]);
        assert_eq!(paged.major_orientation(), MajorOrientation::BlockedRow);
        assert_segmented_laws(&paged);
    }

    #[test]
    fn construction_rejects_rank_zero_and_incompatible_inner_extents() {
        assert_eq!(
            StaticPaged::new(vec![Dense::<0>::row([])]).unwrap_err(),
            PagedBuildError::RankZero
        );
        assert_eq!(
            StaticPaged::new(vec![Dense::row([2, 3]), Dense::row([4, 3])]).unwrap_err(),
            PagedBuildError::LogicalExtentMismatch {
                page: 1,
                axis: 0,
                expected: 2,
                actual: 4,
            }
        );
    }

    #[test]
    fn construction_rejects_extent_overflow() {
        assert_eq!(
            StaticPaged::new(vec![Dense::row([1, usize::MAX]), Dense::row([1, 1]),]).unwrap_err(),
            PagedBuildError::LogicalExtentOverflow
        );
    }
}
