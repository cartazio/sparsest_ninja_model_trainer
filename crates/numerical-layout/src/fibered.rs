//! Tile-level structure: bases, fibers, and projection.
//!
//! The 5-tuple gives element access (`to_address`/`to_index`/`next_addr`) and
//! [`RectilinearLayout`](crate::RectilinearLayout) gives sub-layout
//! extraction, but neither exposes the *tile level* that `A ⊗ B` obviously
//! has: iterate outer positions, and treat each inner layout as a unit.
//!
//! Fibration vocabulary:
//!
//! | fiber bundle          | layout algebra                    |
//! |-----------------------|-----------------------------------|
//! | base space `B`        | outer layout `A`                  |
//! | total space `E`       | `A ⊗ B`                           |
//! | projection `π: E → B` | [`Fibered::project`]              |
//! | fiber `π⁻¹(b)`        | [`Fibered::fiber_at`]             |
//!
//! The fiber is a **layout**, not a buffer offset — the descriptor one level
//! down. That is what makes a layout the array descriptor at every level:
//! [`crate::Array::fiber`] hands back `(&fiber_layout, &[T])`, and the
//! recipient can index it, iterate it, or fiber it again without ever seeing
//! an address.
//!
//! Uniform fibers (`⊗ Tile`) and variable fibers (`Page`, and `Ragged` when
//! it lands) differ only in whether [`Fibered::fiber_at`] ignores its
//! argument — the Σ-layout / `FiberFamily` distinction.

use crate::{Array, Layout, Nest, PagedAddress, PagedCol, PagedColTile, PagedRow, PagedRowTile};

/// A layout with an explicit tile level.
pub trait Fibered<const R: usize>: Layout<R> {
    /// The base space: the layout over outer positions.
    type Base: Layout<R>;
    /// The layout of one fiber.
    type Fiber: Layout<R>;

    /// The base layout, for iterating outer positions on their own.
    fn base(&self) -> &Self::Base;

    /// Projection π: total-space address → base address.
    fn project(address: &Self::Address) -> &<Self::Base as Layout<R>>::Address;

    /// The fiber over an outer address: π⁻¹(b). `None` if the outer address
    /// is not manifest. Uniform-fiber layouts ignore the argument.
    fn fiber_at(
        &self,
        outer: &<Self::Base as Layout<R>>::Address,
    ) -> Option<&Self::Fiber>;

    /// Flat buffer position where that fiber's elements begin.
    fn fiber_offset(
        &self,
        outer: &<Self::Base as Layout<R>>::Address,
    ) -> Option<usize>;

    /// Manifest element count of the fiber over `outer`.
    fn fiber_len(&self, outer: &<Self::Base as Layout<R>>::Address) -> Option<usize> {
        let fiber = self.fiber_at(outer)?;
        let range = fiber.address_range()?;
        Some(fiber.address_pop_count(&range))
    }

    /// Step to the next outer position without touching inner elements.
    fn next_outer(
        &self,
        outer: &<Self::Base as Layout<R>>::Address,
    ) -> Option<<Self::Base as Layout<R>>::Address> {
        self.base().next_addr(outer)
    }

    /// Iterate outer positions only.
    fn outer_addresses(&self) -> OuterIter<'_, Self, R>
    where
        Self: Sized,
    {
        OuterIter {
            layout: self,
            cursor: self.base().address_range().map(|r| r.least),
        }
    }
}

/// Iterator over base-space addresses. See [`Fibered::outer_addresses`].
pub struct OuterIter<'a, L, const R: usize>
where
    L: Fibered<R>,
{
    layout: &'a L,
    cursor: Option<<L::Base as Layout<R>>::Address>,
}

impl<L, const R: usize> Iterator for OuterIter<'_, L, R>
where
    L: Fibered<R>,
{
    type Item = <L::Base as Layout<R>>::Address;

    fn next(&mut self) -> Option<Self::Item> {
        let current = self.cursor.clone()?;
        self.cursor = self.layout.base().next_addr(&current);
        Some(current)
    }
}

// =========================================================================
// Nest: uniform fibers
// =========================================================================

impl<Outer, Inner, const R: usize> Fibered<R> for Nest<Outer, Inner, R>
where
    Outer: Layout<R>,
    Inner: Layout<R>,
{
    type Base = Outer;
    type Fiber = Inner;

    fn base(&self) -> &Outer {
        &self.outer
    }

    fn project(address: &Self::Address) -> &Outer::Address {
        &address.0
    }

    fn fiber_at(&self, _outer: &Outer::Address) -> Option<&Inner> {
        // Uniform: every fiber is the same layout. This is exactly what
        // makes `⊗ Tile` cheaper than `Ragged`.
        Some(&self.inner)
    }

    fn fiber_offset(&self, outer: &Outer::Address) -> Option<usize> {
        let outer_ordinal = self.outer.address_rank(outer)?;
        let inner = &self.inner;
        let range = inner.address_range()?;
        let stride = inner.address_pop_count(&range);
        Some(outer_ordinal * stride)
    }
}

// =========================================================================
// Paged: variable fibers, one per chunk
// =========================================================================

macro_rules! fibered_paged {
    ($Wrapper:ident) => {
        impl<L, const R: usize> Fibered<R> for $Wrapper<L, R>
        where
            L: Layout<R> + crate::RectilinearLayout<R>,
        {
            /// The base of a paged layout is the chunk index. Chunk ids are
            /// their own addresses, so the base is represented by the
            /// wrapper itself carrying `u32` positions.
            type Base = ChunkAxis;
            type Fiber = L;

            fn base(&self) -> &ChunkAxis {
                // Chunk count is the only thing the base needs; it is
                // recomputed rather than stored so the wrapper stays a
                // single field.
                ChunkAxis::of(self.n_chunks())
            }

            fn project(address: &Self::Address) -> &u32 {
                &address.chunk
            }

            fn fiber_at(&self, outer: &u32) -> Option<&L> {
                self.chunks().get(*outer as usize)
            }

            fn fiber_offset(&self, outer: &u32) -> Option<usize> {
                let mut offset = 0usize;
                for chunk in &self.chunks()[..*outer as usize] {
                    let range = chunk.address_range()?;
                    offset += chunk.address_pop_count(&range);
                }
                Some(offset)
            }
        }
    };
}

fibered_paged!(PagedRow);
fibered_paged!(PagedRowTile);
fibered_paged!(PagedCol);
fibered_paged!(PagedColTile);

/// Base space of a paged layout: the chunk axis. Rank-1 in spirit, carried
/// at the paged layout's rank so `Fibered::Base: Layout<R>` holds.
///
/// Addresses are chunk ids; there is no element structure here, which is the
/// point — the fiber carries that.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkAxis {
    count: usize,
}

impl ChunkAxis {
    /// Interned singletons are unnecessary; the value is one `usize`, but
    /// `base()` returns a reference, so hand out a leaked static per count.
    /// Counts are few and long-lived (one per store), so this is bounded.
    fn of(count: usize) -> &'static ChunkAxis {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static CACHE: OnceLock<Mutex<HashMap<usize, &'static ChunkAxis>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache.lock().expect("chunk axis cache");
        guard
            .entry(count)
            .or_insert_with(|| Box::leak(Box::new(ChunkAxis { count })))
    }

    pub fn count(&self) -> usize {
        self.count
    }
}

impl<const R: usize> Layout<R> for ChunkAxis {
    type Address = u32;
    type LogicalForm = ChunkAxis;

    fn logical_shape(&self) -> crate::Index<R> {
        std::array::from_fn(|axis| if axis == R - 1 { self.count } else { 1 })
    }
    fn block_extent(&self) -> crate::Index<R> {
        <Self as Layout<R>>::logical_shape(self)
    }
    fn logical_form(&self) -> Self::LogicalForm {
        self.clone()
    }
    fn compare_index(
        &self,
        left: &crate::Index<R>,
        right: &crate::Index<R>,
    ) -> std::cmp::Ordering {
        left[R - 1].cmp(&right[R - 1])
    }
    fn to_address(&self, index: crate::Index<R>) -> Option<u32> {
        (index[R - 1] < self.count).then(|| index[R - 1] as u32)
    }
    fn to_index(&self, address: &u32) -> crate::Index<R> {
        std::array::from_fn(|axis| if axis == R - 1 { *address as usize } else { 0 })
    }
    fn address_range(&self) -> Option<crate::AddressRange<u32>> {
        (self.count > 0).then(|| crate::AddressRange {
            least: 0,
            greatest: (self.count - 1) as u32,
        })
    }
    fn next_addr(&self, address: &u32) -> Option<u32> {
        ((*address as usize) + 1 < self.count).then(|| address + 1)
    }
    fn prev_addr(&self, address: &u32) -> Option<u32> {
        (*address > 0).then(|| address - 1)
    }
    fn seek_ge_from(
        &self,
        from: crate::Index<R>,
        _hint: Option<&u32>,
    ) -> Option<(crate::Index<R>, u32)> {
        let address = <Self as Layout<R>>::to_address(self, from)?;
        Some((<Self as Layout<R>>::to_index(self, &address), address))
    }
    fn seek_le_from(
        &self,
        from: crate::Index<R>,
        _hint: Option<&u32>,
    ) -> Option<(crate::Index<R>, u32)> {
        let clamped = from[R - 1].min(self.count.checked_sub(1)?);
        let address = clamped as u32;
        Some((<Self as Layout<R>>::to_index(self, &address), address))
    }
    fn address_pop_count(&self, range: &crate::AddressRange<u32>) -> usize {
        (range.greatest - range.least) as usize + 1
    }
    fn address_rank(&self, address: &u32) -> Option<usize> {
        Some(*address as usize)
    }
}

// =========================================================================
// Array: fiber access hands back a descriptor plus its elements
// =========================================================================

impl<L, T, const R: usize> Array<L, T, R>
where
    L: Fibered<R>,
{
    /// The fiber over an outer address: its **layout** and its elements.
    ///
    /// This is the tile-level accessor kernels want. The caller receives a
    /// descriptor, not an offset, and can index or re-fiber it without
    /// computing an address.
    pub fn fiber(
        &self,
        outer: &<L::Base as Layout<R>>::Address,
    ) -> Option<(&L::Fiber, &[T])> {
        let layout = self.layout().fiber_at(outer)?;
        let offset = self.layout().fiber_offset(outer)?;
        let length = self.layout().fiber_len(outer)?;
        Some((layout, self.as_slice().get(offset..offset + length)?))
    }

    /// Mutable counterpart of [`Array::fiber`].
    pub fn fiber_mut(
        &mut self,
        outer: &<L::Base as Layout<R>>::Address,
    ) -> Option<(&L::Fiber, &mut [T])> {
        let layout = self.layout().fiber_at(outer)? as *const L::Fiber;
        let offset = self.layout().fiber_offset(outer)?;
        let length = self.layout().fiber_len(outer)?;
        let slice = self.as_mut_slice().get_mut(offset..offset + length)?;
        // SAFETY: `layout` borrows from `self.layout`, which `as_mut_slice`
        // does not alias (it borrows `self.data`). The raw round-trip only
        // decouples the two borrows' lifetimes.
        Some((unsafe { &*layout }, slice))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Array, Dense, Layout, Nest, PagedRow};

    #[test]
    fn nest_fiber_is_the_inner_layout_and_its_block() {
        // 2x2 grid of 2x2 tiles
        let inner = Dense::row([2usize, 2usize]);
        let outer = Dense::row([2usize, 2usize]);
        let nest = Nest::new(outer, inner.block_extent(), inner).unwrap();
        let array =
            Array::<_, u32, 2>::from_index_fn(nest, |[x, y]| (y * 10 + x) as u32).unwrap();

        // outer address of tile (1, 0)
        let outer_layout = array.layout().base().clone();
        let outer_addr = outer_layout.to_address([1, 0]).unwrap();
        let (fiber, elements) = array.fiber(&outer_addr).expect("fiber");

        assert_eq!(fiber.logical_shape(), [2, 2]);
        assert_eq!(elements, &[2, 3, 12, 13]);

        // the fiber is a descriptor: index it without any offset arithmetic
        let a = fiber.to_address([1, 1]).unwrap();
        let ordinal = fiber.address_rank(&a).unwrap();
        assert_eq!(elements[ordinal], 13);
    }

    #[test]
    fn outer_iteration_visits_tiles_not_elements() {
        let inner = Dense::row([2usize, 2usize]);
        let outer = Dense::row([3usize, 2usize]);
        let nest = Nest::new(outer, inner.block_extent(), inner).unwrap();
        let array = Array::<_, u32, 2>::zeros(nest).unwrap();
        assert_eq!(array.layout().outer_addresses().count(), 6);
        assert_eq!(array.as_slice().len(), 24);
    }

    #[test]
    fn paged_fibers_are_per_chunk_layouts() {
        let chunk = Dense::row([4usize, 2usize]);
        let paged = PagedRow::new(vec![chunk.clone(), chunk.clone(), chunk]).unwrap();
        let array =
            Array::<_, u32, 2>::from_index_fn(paged, |[x, y]| (y * 100 + x) as u32).unwrap();

        // chunk 1 covers y in 2..4
        let (fiber, elements) = array.fiber(&1u32).expect("chunk 1");
        assert_eq!(fiber.logical_shape(), [4, 2]);
        assert_eq!(elements, &[200, 201, 202, 203, 300, 301, 302, 303]);

        // and the fiber describes its own contents
        let a = fiber.to_address([2, 1]).unwrap();
        assert_eq!(elements[fiber.address_rank(&a).unwrap()], 302);
    }

    #[test]
    fn projection_recovers_the_base_address() {
        let inner = Dense::row([2usize, 2usize]);
        let outer = Dense::row([2usize, 2usize]);
        let nest = Nest::new(outer, inner.block_extent(), inner).unwrap();
        let total = nest.to_address([3, 1]).unwrap();
        let base: &<Dense<2> as Layout<2>>::Address =
            <Nest<Dense<2>, Dense<2>, 2> as Fibered<2>>::project(&total);
        let expected = Fibered::base(&nest).to_address([1, 0]).unwrap();
        assert_eq!(*base, expected);
    }
}
