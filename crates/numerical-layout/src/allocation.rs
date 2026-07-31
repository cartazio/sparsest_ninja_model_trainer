use crate::{
    BufferRef, Columns, Csc, Csr, FlatBuffer, Layout, Nest, Padded, Paged, PagedAddress, Rows,
    StaticPaged, StaticPagedAddress, Tiled,
};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_PLAN_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StorageLocator {
    pub piece: usize,
    pub offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AllocationPiece {
    pub logical_address_count: usize,
    pub storage_slot_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AllocationRequirements {
    pieces: Vec<AllocationPiece>,
}

impl AllocationRequirements {
    #[allow(dead_code)]
    pub(crate) fn pieces(&self) -> &[AllocationPiece] {
        &self.pieces
    }

    #[allow(dead_code)]
    pub(crate) fn logical_address_count(&self) -> usize {
        self.pieces
            .iter()
            .map(|piece| piece.logical_address_count)
            .sum()
    }

    pub fn storage_slot_count(&self) -> usize {
        self.pieces
            .iter()
            .map(|piece| piece.storage_slot_count)
            .sum()
    }

    pub fn flat_offset(&self, locator: StorageLocator) -> Option<usize> {
        let piece = self.pieces.get(locator.piece)?;
        if locator.offset >= piece.storage_slot_count {
            return None;
        }
        self.pieces[..locator.piece]
            .iter()
            .try_fold(0usize, |sum, piece| {
                sum.checked_add(piece.storage_slot_count)
            })?
            .checked_add(locator.offset)
    }

    fn single(logical_address_count: usize, storage_slot_count: usize) -> Self {
        Self {
            pieces: vec![AllocationPiece {
                logical_address_count,
                storage_slot_count,
            }],
        }
    }

    fn concatenate(requirements: impl IntoIterator<Item = Self>) -> Self {
        Self {
            pieces: requirements
                .into_iter()
                .flat_map(|requirement| requirement.pieces)
                .collect(),
        }
    }

    fn product(&self, right: &Self) -> Result<Self, AllocationError> {
        let mut pieces = Vec::with_capacity(
            self.pieces
                .len()
                .checked_mul(right.pieces.len())
                .ok_or(AllocationError::ExtentOverflow)?,
        );
        for outer in &self.pieces {
            for inner in &right.pieces {
                pieces.push(AllocationPiece {
                    logical_address_count: outer
                        .logical_address_count
                        .checked_mul(inner.logical_address_count)
                        .ok_or(AllocationError::ExtentOverflow)?,
                    storage_slot_count: outer
                        .storage_slot_count
                        .checked_mul(inner.storage_slot_count)
                        .ok_or(AllocationError::ExtentOverflow)?,
                });
            }
        }
        Ok(Self { pieces })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlannedAddress<A> {
    pub address: A,
    pub locator: StorageLocator,
    pub logical: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AddressStoragePlan<A> {
    requirements: AllocationRequirements,
    addresses: Vec<PlannedAddress<A>>,
}

#[derive(Clone, Debug)]
pub(crate) struct ErasedPlannedAddress {
    pub locator: StorageLocator,
    pub logical: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ErasedAddressStoragePlan {
    pub requirements: AllocationRequirements,
    pub addresses: Vec<ErasedPlannedAddress>,
}

impl<A> From<AddressStoragePlan<A>> for ErasedAddressStoragePlan {
    fn from(plan: AddressStoragePlan<A>) -> Self {
        Self {
            requirements: plan.requirements,
            addresses: plan
                .addresses
                .into_iter()
                .map(|entry| ErasedPlannedAddress {
                    locator: entry.locator,
                    logical: entry.logical,
                })
                .collect(),
        }
    }
}

impl<A: Eq> AddressStoragePlan<A> {
    pub fn locate(&self, address: &A) -> Option<StorageLocator> {
        self.addresses
            .iter()
            .find(|entry| &entry.address == address)
            .map(|entry| entry.locator)
    }

    pub fn compile_affine_run(&self, first: &A, address_count: usize) -> Option<AffineAddressRun<A>>
    where
        A: Clone,
    {
        let start = self
            .addresses
            .iter()
            .position(|entry| &entry.address == first)?;
        let entries = self
            .addresses
            .get(start..start.checked_add(address_count)?)?;
        let first_entry = entries.first()?;
        let stride = if let Some(next) = entries.get(1) {
            next.locator
                .offset
                .checked_sub(first_entry.locator.offset)?
        } else {
            0
        };
        if entries.iter().enumerate().any(|(step, entry)| {
            let Some(displacement) = step.checked_mul(stride) else {
                return true;
            };
            entry.locator.piece != first_entry.locator.piece
                || first_entry.locator.offset.checked_add(displacement)
                    != Some(entry.locator.offset)
        }) {
            return None;
        }
        Some(AffineAddressRun {
            addresses: entries.iter().map(|entry| entry.address.clone()).collect(),
            first: first_entry.locator,
            storage_stride: stride,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AffineAddressRun<A> {
    addresses: Vec<A>,
    pub first: StorageLocator,
    pub storage_stride: usize,
}

impl<A> AffineAddressRun<A> {
    #[cfg(test)]
    pub fn addresses(&self) -> &[A] {
        &self.addresses
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationError {
    ExtentOverflow,
}

/// Recursively interprets a layout constructor into its address domain and a
/// structural-address-to-storage-locator plan.
pub(crate) trait DeriveAllocationRequirements<const R: usize>: Layout<R> {
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError>;

    fn allocation_requirements(&self) -> Result<AllocationRequirements, AllocationError> {
        Ok(self.storage_plan()?.requirements)
    }
}

pub(crate) trait AllocationPolicy<T> {
    type Storage;
    type Error;

    fn realize_with<A, F>(
        &self,
        plan: &AddressStoragePlan<A>,
        padding: T,
        initialize: F,
    ) -> Result<Self::Storage, Self::Error>
    where
        A: Eq,
        T: Clone,
        F: FnMut(&A, StorageLocator) -> T;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FlatAllocation;

impl<T> AllocationPolicy<T> for FlatAllocation {
    type Storage = BufferRef<FlatBuffer<T>>;
    type Error = Infallible;

    fn realize_with<A, F>(
        &self,
        plan: &AddressStoragePlan<A>,
        padding: T,
        mut initialize: F,
    ) -> Result<Self::Storage, Self::Error>
    where
        A: Eq,
        T: Clone,
        F: FnMut(&A, StorageLocator) -> T,
    {
        let mut values = vec![padding; plan.requirements.storage_slot_count()];
        for entry in plan.addresses.iter().filter(|entry| entry.logical) {
            let offset = plan
                .requirements
                .flat_offset(entry.locator)
                .expect("storage plan locators are in bounds");
            values[offset] = initialize(&entry.address, entry.locator);
        }
        Ok(BufferRef::new(FlatBuffer::new(values)))
    }
}

/// A complete flat realization. Its structural address plan is deliberately
/// private; public operations accept addresses or return typed views.
#[derive(Clone, Debug)]
pub struct AllocatedFormat<L, T, const R: usize>
where
    L: Layout<R>,
{
    layout: L,
    storage: BufferRef<FlatBuffer<T>>,
    plan: AddressStoragePlan<L::Address>,
    plan_id: u64,
}

/// An address-driven affine view over an allocated format.
pub struct AffineView<'a, A, T> {
    addresses: &'a [A],
    values: AffineValues<'a, T>,
}

/// A mutable address-driven affine view over an allocated format.
///
/// The run has already been checked against the allocation that created it.
/// Mutation therefore remains in address space: callers receive either the
/// complete contiguous run or checked element access through a strided run,
/// never a storage offset.
pub struct AffineViewMut<'a, A, T> {
    addresses: &'a [A],
    values: AffineValuesMut<'a, T>,
}

/// An opaque affine run compiled once and reused without allocation.
pub struct CompiledAffineRun<A> {
    addresses: Vec<A>,
    first: usize,
    stride: usize,
    plan_id: u64,
}

impl<A> CompiledAffineRun<A> {
    /// First flat-storage slot of this already-validated affine run.
    pub fn storage_first(&self) -> usize {
        self.first
    }

    /// Flat-storage stride of this already-validated affine run.
    pub fn storage_stride(&self) -> usize {
        self.stride
    }

    pub fn len(&self) -> usize {
        self.addresses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.addresses.is_empty()
    }
}

enum AffineValues<'a, T> {
    Contiguous(&'a [T]),
    Strided(StridedValues<'a, T>),
}

enum AffineValuesMut<'a, T> {
    Contiguous(&'a mut [T]),
    Strided(StridedValuesMut<'a, T>),
}

/// A validated strided storage view. Construction remains private.
pub struct StridedValues<'a, T> {
    values: &'a [T],
    first: usize,
    len: usize,
    stride: usize,
}

/// A validated mutable strided storage view. Construction remains private.
pub struct StridedValuesMut<'a, T> {
    values: &'a mut [T],
    first: usize,
    len: usize,
    stride: usize,
}

impl<T> Copy for StridedValues<'_, T> {}

impl<T> Clone for StridedValues<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for AffineValues<'_, T> {}

impl<T> Clone for AffineValues<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> StridedValues<'a, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub fn get(&self, step: usize) -> Option<&'a T> {
        if step >= self.len {
            return None;
        }
        // SAFETY: private construction verifies the last strided element is
        // inside `values`; every smaller step is therefore in bounds.
        Some(unsafe { self.values.get_unchecked(self.first + step * self.stride) })
    }

    pub fn iter(self) -> StridedIter<'a, T> {
        StridedIter {
            values: self.values,
            next: self.first,
            remaining: self.len,
            stride: self.stride,
        }
    }
}

impl<T> StridedValuesMut<'_, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn get(&self, step: usize) -> Option<&T> {
        (step < self.len).then(|| &self.values[self.first + step * self.stride])
    }

    #[inline]
    pub fn get_mut(&mut self, step: usize) -> Option<&mut T> {
        (step < self.len).then(|| &mut self.values[self.first + step * self.stride])
    }
}

pub struct StridedIter<'a, T> {
    values: &'a [T],
    next: usize,
    remaining: usize,
    stride: usize,
}

impl<'a, T> Iterator for StridedIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        // SAFETY: `StridedValues` validates the complete run once. The
        // iterator advances exactly that many elements.
        let value = unsafe { self.values.get_unchecked(self.next) };
        self.remaining -= 1;
        if self.remaining != 0 {
            self.next += self.stride;
        }
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<T> ExactSizeIterator for StridedIter<'_, T> {}

impl<'a, A, T> AffineView<'a, A, T> {
    pub fn addresses(&self) -> &[A] {
        &self.addresses
    }

    pub fn value(&self, step: usize) -> Option<&T> {
        match self.values {
            AffineValues::Contiguous(values) => values.get(step),
            AffineValues::Strided(values) => values.get(step),
        }
    }

    pub fn contiguous_values(&self) -> Option<&'a [T]> {
        match self.values {
            AffineValues::Contiguous(values) => Some(values),
            AffineValues::Strided(_) => None,
        }
    }

    pub fn strided_values(&self) -> Option<StridedValues<'a, T>> {
        match self.values {
            AffineValues::Contiguous(_) => None,
            AffineValues::Strided(values) => Some(values),
        }
    }

    pub fn len(&self) -> usize {
        self.addresses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.addresses.is_empty()
    }
}

impl<'a, A, T> AffineViewMut<'a, A, T> {
    pub fn addresses(&self) -> &[A] {
        self.addresses
    }

    pub fn value(&self, step: usize) -> Option<&T> {
        match &self.values {
            AffineValuesMut::Contiguous(values) => values.get(step),
            AffineValuesMut::Strided(values) => values.get(step),
        }
    }

    pub fn value_mut(&mut self, step: usize) -> Option<&mut T> {
        match &mut self.values {
            AffineValuesMut::Contiguous(values) => values.get_mut(step),
            AffineValuesMut::Strided(values) => values.get_mut(step),
        }
    }

    pub fn contiguous_values(&self) -> Option<&[T]> {
        match &self.values {
            AffineValuesMut::Contiguous(values) => Some(values),
            AffineValuesMut::Strided(_) => None,
        }
    }

    pub fn contiguous_values_mut(&mut self) -> Option<&mut [T]> {
        match &mut self.values {
            AffineValuesMut::Contiguous(values) => Some(values),
            AffineValuesMut::Strided(_) => None,
        }
    }

    pub fn len(&self) -> usize {
        self.addresses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.addresses.is_empty()
    }

    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        match &mut self.values {
            AffineValuesMut::Contiguous(values) => values.fill(value),
            AffineValuesMut::Strided(values) => {
                for step in 0..values.len() {
                    *values
                        .get_mut(step)
                        .expect("validated strided run retains every step") = value.clone();
                }
            }
        }
    }

    pub fn copy_from_slice(&mut self, values: &[T])
    where
        T: Copy,
    {
        assert_eq!(values.len(), self.len());
        match &mut self.values {
            AffineValuesMut::Contiguous(destination) => destination.copy_from_slice(values),
            AffineValuesMut::Strided(destination) => {
                for (step, &value) in values.iter().enumerate() {
                    *destination
                        .get_mut(step)
                        .expect("validated strided run retains every step") = value;
                }
            }
        }
    }
}

impl<L, T, const R: usize> AllocatedFormat<L, T, R>
where
    L: Layout<R>,
{
    pub fn layout(&self) -> &L {
        &self.layout
    }

    pub fn storage(&self) -> &FlatBuffer<T> {
        &self.storage
    }

    pub fn buffer_ref(&self) -> &BufferRef<FlatBuffer<T>> {
        &self.storage
    }

    pub fn get(&self, address: &L::Address) -> Option<&T> {
        let locator = self.plan.locate(address)?;
        self.storage
            .as_slice()
            .get(self.plan.requirements.flat_offset(locator)?)
    }

    pub fn compile_affine(
        &self,
        first: &L::Address,
        address_count: usize,
    ) -> Option<CompiledAffineRun<L::Address>> {
        let run = self.plan.compile_affine_run(first, address_count)?;
        let first = self.plan.requirements.flat_offset(run.first)?;
        Some(CompiledAffineRun {
            addresses: run.addresses,
            first,
            stride: run.storage_stride,
            plan_id: self.plan_id,
        })
    }

    #[inline]
    pub fn view<'a>(
        &'a self,
        run: &'a CompiledAffineRun<L::Address>,
    ) -> Option<AffineView<'a, L::Address, T>> {
        if run.plan_id != self.plan_id {
            return None;
        }
        let len = run.addresses.len();
        let last = run
            .first
            .checked_add(len.checked_sub(1)?.checked_mul(run.stride)?)?;
        if last >= self.storage.as_slice().len() {
            return None;
        }
        let values = if run.stride == 1 {
            AffineValues::Contiguous(
                self.storage
                    .as_slice()
                    .get(run.first..run.first.checked_add(len)?)?,
            )
        } else {
            AffineValues::Strided(StridedValues {
                values: self.storage.as_slice(),
                first: run.first,
                len,
                stride: run.stride,
            })
        };
        Some(AffineView {
            addresses: &run.addresses,
            values,
        })
    }

    #[inline]
    pub fn view_mut<'a>(
        &'a mut self,
        run: &'a CompiledAffineRun<L::Address>,
    ) -> Option<AffineViewMut<'a, L::Address, T>> {
        if run.plan_id != self.plan_id {
            return None;
        }
        let len = run.addresses.len();
        let last = run
            .first
            .checked_add(len.checked_sub(1)?.checked_mul(run.stride)?)?;
        let storage = self.storage.buffer_mut()?;
        if last >= storage.as_slice().len() {
            return None;
        }
        let values = if run.stride == 1 {
            AffineValuesMut::Contiguous(
                storage
                    .as_mut_slice()
                    .get_mut(run.first..run.first.checked_add(len)?)?,
            )
        } else {
            AffineValuesMut::Strided(StridedValuesMut {
                values: storage.as_mut_slice(),
                first: run.first,
                len,
                stride: run.stride,
            })
        };
        Some(AffineViewMut {
            addresses: &run.addresses,
            values,
        })
    }
}

pub trait AllocateLayout<const R: usize>: Layout<R> {
    fn allocate_flat_with<T, F>(
        &self,
        padding: T,
        initialize: F,
    ) -> Result<crate::Array<AllocatedFormat<Self, T, R>>, AllocationError>
    where
        Self: Sized,
        T: Clone,
        F: FnMut(&Self::Address) -> T;
}

impl<L, const R: usize> AllocateLayout<R> for L
where
    L: Layout<R> + DeriveAllocationRequirements<R>,
{
    fn allocate_flat_with<T, F>(
        &self,
        padding: T,
        mut initialize: F,
    ) -> Result<crate::Array<AllocatedFormat<Self, T, R>>, AllocationError>
    where
        Self: Sized,
        T: Clone,
        F: FnMut(&Self::Address) -> T,
    {
        let plan = self.storage_plan()?;
        let storage = FlatAllocation
            .realize_with(&plan, padding, |address, _| initialize(address))
            .expect("flat allocation realization is infallible");
        Ok(crate::Array::new(AllocatedFormat {
            layout: self.clone(),
            storage,
            plan,
            plan_id: NEXT_PLAN_ID.fetch_add(1, Ordering::Relaxed),
        }))
    }
}

fn leaf_plan<L, const R: usize>(
    layout: &L,
    storage_slot_count: usize,
) -> AddressStoragePlan<L::Address>
where
    L: Layout<R>,
{
    let mut addresses = Vec::new();
    if let Some(range) = layout.address_range() {
        let mut address = range.least;
        loop {
            let offset = addresses.len();
            addresses.push(PlannedAddress {
                address: address.clone(),
                locator: StorageLocator { piece: 0, offset },
                logical: true,
            });
            let Some(next) = layout.next_addr(&address) else {
                break;
            };
            address = next;
        }
    }
    AddressStoragePlan {
        requirements: AllocationRequirements::single(addresses.len(), storage_slot_count),
        addresses,
    }
}

impl<const R: usize> DeriveAllocationRequirements<R> for Rows<R> {
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError> {
        Ok(leaf_plan(self, self.len()))
    }
}

impl<const R: usize> DeriveAllocationRequirements<R> for Columns<R> {
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError> {
        Ok(leaf_plan(self, self.len()))
    }
}

impl DeriveAllocationRequirements<2> for Csr {
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError> {
        Ok(leaf_plan(self, self.nnz()))
    }
}

impl DeriveAllocationRequirements<2> for Csc {
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError> {
        Ok(leaf_plan(self, self.nnz()))
    }
}

impl<L, const R: usize> DeriveAllocationRequirements<R> for Tiled<L, R>
where
    L: Layout<R> + DeriveAllocationRequirements<R>,
{
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError> {
        self.inner().storage_plan()
    }
}

impl<Outer, Inner, const R: usize> DeriveAllocationRequirements<R>
    for Nest<Outer, Tiled<Inner, R>, R>
where
    Outer: Layout<R> + DeriveAllocationRequirements<R>,
    Inner: Layout<R> + DeriveAllocationRequirements<R>,
{
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError> {
        let outer = self.outer.storage_plan()?;
        let inner = self.inner.storage_plan()?;
        let requirements = outer.requirements.product(&inner.requirements)?;
        let mut addresses = Vec::new();
        for outer_entry in &outer.addresses {
            for inner_entry in &inner.addresses {
                let piece = outer_entry
                    .locator
                    .piece
                    .checked_mul(inner.requirements.pieces.len())
                    .and_then(|piece| piece.checked_add(inner_entry.locator.piece))
                    .ok_or(AllocationError::ExtentOverflow)?;
                let inner_piece = inner.requirements.pieces[inner_entry.locator.piece];
                let offset = outer_entry
                    .locator
                    .offset
                    .checked_mul(inner_piece.storage_slot_count)
                    .and_then(|offset| offset.checked_add(inner_entry.locator.offset))
                    .ok_or(AllocationError::ExtentOverflow)?;
                addresses.push(PlannedAddress {
                    address: (outer_entry.address.clone(), inner_entry.address.clone()),
                    locator: StorageLocator { piece, offset },
                    logical: outer_entry.logical && inner_entry.logical,
                });
            }
        }
        Ok(AddressStoragePlan {
            requirements,
            addresses,
        })
    }
}

impl<L, const R: usize> DeriveAllocationRequirements<R> for Padded<L, R>
where
    L: Layout<R> + DeriveAllocationRequirements<R>,
{
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError> {
        let mut plan = self.physical().storage_plan()?;
        for entry in &mut plan.addresses {
            entry.logical =
                entry.logical && self.contains(&self.physical().to_index(&entry.address));
        }
        // Address lookup and affine compilation enumerate manifest addresses.
        // Physical padding remains allocated in `requirements`, but is not an
        // addressable element of the padded layout.
        plan.addresses.retain(|entry| entry.logical);
        for piece in &mut plan.requirements.pieces {
            piece.logical_address_count = 0;
        }
        for entry in &plan.addresses {
            plan.requirements.pieces[entry.locator.piece].logical_address_count += 1;
        }
        Ok(plan)
    }
}

impl<L, const R: usize> DeriveAllocationRequirements<R> for StaticPaged<L, R>
where
    L: Layout<R> + crate::RectilinearLayout<R> + DeriveAllocationRequirements<R>,
{
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError> {
        let plans = self
            .pages()
            .iter()
            .map(DeriveAllocationRequirements::storage_plan)
            .collect::<Result<Vec<_>, _>>()?;
        let requirements =
            AllocationRequirements::concatenate(plans.iter().map(|plan| plan.requirements.clone()));
        let mut piece_start = 0usize;
        let mut addresses = Vec::new();
        for (page, plan) in plans.into_iter().enumerate() {
            for entry in plan.addresses {
                addresses.push(PlannedAddress {
                    address: StaticPagedAddress {
                        page,
                        inner: entry.address,
                    },
                    locator: StorageLocator {
                        piece: piece_start + entry.locator.piece,
                        offset: entry.locator.offset,
                    },
                    logical: entry.logical,
                });
            }
            piece_start += plan.requirements.pieces.len();
        }
        Ok(AddressStoragePlan {
            requirements,
            addresses,
        })
    }
}

impl<const R: usize> DeriveAllocationRequirements<R> for Paged<R> {
    fn storage_plan(&self) -> Result<AddressStoragePlan<Self::Address>, AllocationError> {
        let requirements = AllocationRequirements::concatenate(
            self.pages()
                .iter()
                .map(|page| page.allocation_requirements()),
        );
        let mut addresses = Vec::new();
        let mut piece_start = 0usize;
        for (page, erased) in self.pages().iter().enumerate() {
            let page_plan = erased.erased_storage_plan();
            for (ordinal, entry) in page_plan
                .addresses
                .into_iter()
                .filter(|entry| entry.logical)
                .enumerate()
            {
                addresses.push(PlannedAddress {
                    address: PagedAddress { page, ordinal },
                    locator: StorageLocator {
                        piece: piece_start + entry.locator.piece,
                        offset: entry.locator.offset,
                    },
                    logical: entry.logical,
                });
            }
            piece_start += page_plan.requirements.pieces.len();
        }
        Ok(AddressStoragePlan {
            requirements,
            addresses,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ErasedPage, Padded};

    #[inline(never)]
    fn sum_contiguous(values: &[f32]) -> f32 {
        values.iter().copied().sum()
    }

    #[inline(never)]
    fn sum_strided(values: StridedValues<'_, f32>) -> f32 {
        values.iter().copied().sum()
    }

    #[test]
    fn nest_plan_maps_structural_addresses_without_flattening_them() {
        let layout = Nest::new(Rows::new([2]), Tiled::new(Rows::new([4])));
        let plan = layout.storage_plan().unwrap();
        let address = layout.to_address([5]).unwrap();
        assert_eq!(
            plan.locate(&address),
            Some(StorageLocator {
                piece: 0,
                offset: 5
            })
        );
        assert_eq!(plan.requirements.storage_slot_count(), 8);
    }

    #[test]
    fn padded_nested_tile_allocates_full_storage_and_zeroes_unused_addresses() {
        let physical = Nest::new(Rows::new([2]), Tiled::new(Rows::new([4])));
        let layout = Padded::new(physical, [5]).unwrap();
        let plan = layout.storage_plan().unwrap();
        assert_eq!(plan.requirements.logical_address_count(), 5);
        assert_eq!(plan.requirements.storage_slot_count(), 8);
        let storage = FlatAllocation
            .realize_with(&plan, 0usize, |address, _| layout.to_index(address)[0] + 1)
            .unwrap();
        assert_eq!(storage.as_slice(), &[1, 2, 3, 4, 5, 0, 0, 0]);

        let array = layout
            .allocate_flat_with(0usize, |address| layout.to_index(address)[0] + 1)
            .unwrap();
        let format = array.format();
        assert_eq!(format.storage().as_slice(), &[1, 2, 3, 4, 5, 0, 0, 0]);
        let first = layout.to_address([1]).unwrap();
        assert_eq!(format.get(&first), Some(&2));
        let run = format.compile_affine(&first, 3).unwrap();
        let view = format.view(&run).unwrap();
        assert_eq!(view.len(), 3);
        assert_eq!(view.contiguous_values(), Some(&[2, 3, 4][..]));
        assert_eq!(view.value(0), Some(&2));
        assert_eq!(view.value(2), Some(&4));
    }

    #[test]
    fn strided_view_iterates_without_revalidating_each_address() {
        let layout = Padded::new(Rows::new([4, 2]), [2, 2]).unwrap();
        let array = layout
            .allocate_flat_with(0usize, |address| {
                let [x, y] = layout.to_index(address);
                1 + x + 2 * y
            })
            .unwrap();
        let first = layout.to_address([1, 0]).unwrap();
        let run = array.format().compile_affine(&first, 2).unwrap();
        let view = array.format().view(&run).unwrap();
        let strided = view.strided_values().unwrap();
        assert_eq!(strided.stride(), 3);
        assert_eq!(strided.iter().copied().collect::<Vec<_>>(), vec![2, 3]);
    }

    #[test]
    fn mutable_affine_view_updates_a_validated_strided_run() {
        let layout = Padded::new(Rows::new([4, 2]), [2, 2]).unwrap();
        let mut array = layout
            .allocate_flat_with(0usize, |address| {
                let [x, y] = layout.to_index(address);
                1 + x + 2 * y
            })
            .unwrap();
        let first = layout.to_address([1, 0]).unwrap();
        let run = array.format().compile_affine(&first, 2).unwrap();

        let mut view = array.format_mut().view_mut(&run).unwrap();
        assert_eq!(view.contiguous_values(), None);
        assert_eq!(view.value(0), Some(&2));
        *view.value_mut(1).unwrap() = 31;
        view.fill(7);
        assert_eq!(view.value(0), Some(&7));
        assert_eq!(view.value(1), Some(&7));

        let view = array.format().view(&run).unwrap();
        assert_eq!(
            view.strided_values()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [7, 7]
        );
    }

    #[test]
    fn mutable_view_can_fill_complete_physical_padded_slack() {
        let physical = Nest::new(Rows::new([2]), Tiled::new(Rows::new([8])));
        let layout = Padded::new(physical, [9]).unwrap();
        let mut array = layout.allocate_flat_with(0u32, |_| 1).unwrap();

        let first_physical_slack = array.format().layout().physical().to_address([9]).unwrap();
        let slack_run = array
            .format()
            .compile_affine(&first_physical_slack, 7)
            .unwrap();
        let mut slack = array.format_mut().view_mut(&slack_run).unwrap();
        assert_eq!(slack.len(), 7);
        slack.copy_from_slice(&[11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(
            slack.contiguous_values(),
            Some(&[11, 12, 13, 14, 15, 16, 17][..])
        );

        assert_eq!(
            array.format().storage().as_slice(),
            &[1, 1, 1, 1, 1, 1, 1, 1, 1, 11, 12, 13, 14, 15, 16, 17]
        );
    }

    #[test]
    fn cloned_allocated_formats_share_the_complete_buffer() {
        let layout = Rows::new([4]);
        let array = layout
            .allocate_flat_with(0usize, |address| *address)
            .unwrap();
        let run = array.format().compile_affine(&0, 4).unwrap();
        let mut shared = array.clone();

        assert!(array
            .format()
            .buffer_ref()
            .shares_backing_with(shared.format().buffer_ref()));
        assert_eq!(array.format().buffer_ref().strong_count(), 2);
        assert!(shared.format_mut().view_mut(&run).is_none());

        drop(array);
        shared
            .format_mut()
            .view_mut(&run)
            .unwrap()
            .copy_from_slice(&[4, 3, 2, 1]);
        assert_eq!(shared.format().storage().as_slice(), &[4, 3, 2, 1]);
    }

    #[test]
    fn release_probe_consumers_have_the_same_numeric_result() {
        let values: Vec<_> = (0..64).map(|value| value as f32).collect();
        let strided = StridedValues {
            values: &values,
            first: 0,
            len: 32,
            stride: 2,
        };
        assert_eq!(sum_contiguous(&values), 2016.0);
        assert_eq!(sum_strided(strided), 992.0);
    }

    #[test]
    fn compiled_run_is_bound_to_its_allocated_format() {
        let layout = Rows::new([4]);
        let left = layout
            .allocate_flat_with(0usize, |address| *address)
            .unwrap();
        let mut right = layout
            .allocate_flat_with(0usize, |address| *address)
            .unwrap();
        let run = left.format().compile_affine(&0, 4).unwrap();
        assert!(left.format().view(&run).is_some());
        assert!(right.format().view(&run).is_none());
        assert!(right.format_mut().view_mut(&run).is_none());
    }

    #[test]
    fn affine_runs_advance_addresses_and_storage_together() {
        let layout = Rows::new([8]);
        let plan = layout.storage_plan().unwrap();
        let run = plan.compile_affine_run(&2, 4).unwrap();
        assert_eq!(run.addresses(), &[2, 3, 4, 5]);
        assert_eq!(
            run.first,
            StorageLocator {
                piece: 0,
                offset: 2
            }
        );
        assert_eq!(run.storage_stride, 1);
    }

    #[test]
    fn static_and_erased_pages_preserve_storage_pieces() {
        let static_paged = StaticPaged::new(vec![Rows::new([2, 3]), Rows::new([2, 1])]).unwrap();
        let static_plan = static_paged.storage_plan().unwrap();
        let erased = Paged::new(vec![
            ErasedPage::new(Rows::new([2, 3])),
            ErasedPage::new(Rows::new([2, 1])),
        ])
        .unwrap();
        assert_eq!(
            erased.storage_plan().unwrap().requirements,
            static_plan.requirements
        );
    }
}
