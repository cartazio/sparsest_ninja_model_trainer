//! Buffer-backed arrays: a [`Layout`] paired with the storage it addresses.
//!
//! A layout is a *map* from logical indices to manifest addresses. An
//! [`Array`] is that map plus the elements it addresses, so callers index
//! logically and never compute an offset by hand.
//!
//! Two access levels, matching the two granularities kernels actually use:
//!
//! - **Element**: [`Array::get`] / [`Array::get_mut`] / [`Array::set`] take a
//!   logical [`Index`] and route through `to_address` → `address_as_usize`.
//!   Correct for any layout that admits a flat interpretation; not fast.
//!
//! - **Block**: [`Array::block`] / [`Array::block_mut`] take a *block*
//!   coordinate (in units of the layout's [`Layout::block_extent`]) and hand
//!   back a contiguous `&[T]` covering that block, when the layout lays that
//!   block out contiguously. This is the kernel path: one address computation
//!   per tile, then a microkernel walks the tile's own dense storage.
//!
//! The block path is what makes "the kernel is the same, `to_address`
//! changes" operational: swap the layout, the same microkernel runs on
//! whatever slab the layout hands it.

use crate::{Index, Layout};

/// A layout together with the buffer it addresses.
#[derive(Clone, Debug)]
pub struct Array<L, T, const R: usize>
where
    L: Layout<R>,
{
    layout: L,
    data: Vec<T>,
}

/// Why a block slice could not be produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockError {
    /// The block coordinate is outside the layout's block grid.
    OutOfBounds,
    /// The layout has no flat interpretation for this block's addresses.
    NotFlat,
    /// The block's addresses are not contiguous in the buffer, so no single
    /// slice covers exactly this block. (Ordinals of the block's first and
    /// last elements differ by more than the block's element count.)
    NotContiguous {
        first: usize,
        last: usize,
        elements: usize,
    },
}

impl<L, T, const R: usize> Array<L, T, R>
where
    L: Layout<R>,
    T: Clone + Default,
{
    /// Allocate storage sized to the layout's manifest address count.
    ///
    /// `None` if the layout has no addresses (empty) or no flat
    /// interpretation for its own range.
    pub fn zeros(layout: L) -> Option<Self> {
        let range = layout.address_range()?;
        let manifest = layout.address_pop_count(&range);
        Some(Self {
            data: vec![T::default(); manifest],
            layout,
        })
    }

    /// Allocate and fill by logical index, in layout enumeration order.
    pub fn from_index_fn(layout: L, mut f: impl FnMut(Index<R>) -> T) -> Option<Self> {
        let mut array = Self::zeros(layout)?;
        let range = array.layout.address_range()?;
        let mut cursor = range.least.clone();
        loop {
            let index = array.layout.to_index(&cursor);
            let ordinal = array.layout.address_rank(&cursor)?;
            array.data[ordinal] = f(index);
            if cursor == range.greatest {
                break;
            }
            cursor = array.layout.next_addr(&cursor)?;
        }
        Some(array)
    }
}

impl<L, T, const R: usize> Array<L, T, R>
where
    L: Layout<R>,
{
    /// Adopt an existing buffer. `None` on a size mismatch with the layout's
    /// manifest address count.
    pub fn from_vec(layout: L, data: Vec<T>) -> Option<Self> {
        let range = layout.address_range()?;
        if layout.address_pop_count(&range) != data.len() {
            return None;
        }
        Some(Self { layout, data })
    }

    pub fn layout(&self) -> &L {
        &self.layout
    }

    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Flat ordinal of a logical index under this layout.
    #[inline]
    pub fn ordinal(&self, index: Index<R>) -> Option<usize> {
        let address = self.layout.to_address(index)?;
        self.layout.address_rank(&address)
    }

    /// Element by address. The address IS the buffer position — no ordinal
    /// conversion, no `address_as_usize`. For uniform-stride layouts this
    /// compiles to one pointer add.
    #[inline]
    pub fn at_address(&self, address: &L::Address) -> Option<&T> {
        let ord = self.layout.address_rank(address)?;
        self.data.get(ord)
    }

    /// Mutable element by address.
    #[inline]
    pub fn at_address_mut(&mut self, address: &L::Address) -> Option<&mut T> {
        let ord = self.layout.address_rank(address)?;
        self.data.get_mut(ord)
    }

    /// Element read by logical index. `None` if the index is not manifest.
    #[inline]
    pub fn get(&self, index: Index<R>) -> Option<&T> {
        self.data.get(self.ordinal(index)?)
    }

    /// Element write by logical index.
    #[inline]
    pub fn get_mut(&mut self, index: Index<R>) -> Option<&mut T> {
        let ordinal = self.ordinal(index)?;
        self.data.get_mut(ordinal)
    }

    /// Convenience setter. Returns `false` if the index is not manifest.
    pub fn set(&mut self, index: Index<R>, value: T) -> bool {
        match self.get_mut(index) {
            Some(slot) => {
                *slot = value;
                true
            }
            None => false,
        }
    }

    /// Number of blocks along each axis: `logical_shape / block_extent`
    /// where `block_extent` is the layout's own block granularity.
    pub fn block_grid(&self) -> Index<R> {
        let shape = self.layout.logical_shape();
        let block = self.layout.block_extent();
        std::array::from_fn(|axis| {
            if block[axis] == 0 {
                0
            } else {
                shape[axis] / block[axis]
            }
        })
    }

    /// Element extent of one block.
    pub fn block_shape(&self) -> Index<R> {
        let shape = self.layout.logical_shape();
        let block = self.layout.block_extent();
        // block_extent is a COUNT of blocks per axis for nested layouts and
        // equals the shape for leaves; the per-block element extent is the
        // shape divided by that count.
        std::array::from_fn(|axis| {
            if block[axis] == 0 {
                0
            } else {
                shape[axis] / block[axis]
            }
        })
    }

    /// Ordinal bounds of the block at block-coordinate `block`, as
    /// `(first, last, element_count)`, all in flat buffer positions.
    fn block_bounds(&self, block: Index<R>) -> Result<(usize, usize, usize), BlockError> {
        let grid = self.layout.block_extent();
        let extent = self.block_shape();
        for axis in 0..R {
            if block[axis] >= grid[axis] {
                return Err(BlockError::OutOfBounds);
            }
        }
        let first_index: Index<R> = std::array::from_fn(|axis| block[axis] * extent[axis]);
        let last_index: Index<R> =
            std::array::from_fn(|axis| block[axis] * extent[axis] + extent[axis] - 1);
        let first = self.ordinal(first_index).ok_or(BlockError::NotFlat)?;
        let last = self.ordinal(last_index).ok_or(BlockError::NotFlat)?;
        let elements: usize = extent.iter().product();
        Ok((first, last, elements))
    }

    /// Contiguous slice covering exactly the block at `block`.
    ///
    /// This is the kernel entry point: one layout computation per block,
    /// then the caller's microkernel walks the block's own storage. Errors
    /// with [`BlockError::NotContiguous`] if the layout scatters this block,
    /// which is itself useful information — it names the layouts a
    /// slab-consuming microkernel cannot be fed directly.
    pub fn block(&self, block: Index<R>) -> Result<&[T], BlockError> {
        let (first, last, elements) = self.block_bounds(block)?;
        if last + 1 - first != elements {
            return Err(BlockError::NotContiguous {
                first,
                last,
                elements,
            });
        }
        Ok(&self.data[first..first + elements])
    }

    /// Mutable counterpart of [`Array::block`].
    pub fn block_mut(&mut self, block: Index<R>) -> Result<&mut [T], BlockError> {
        let (first, last, elements) = self.block_bounds(block)?;
        if last + 1 - first != elements {
            return Err(BlockError::NotContiguous {
                first,
                last,
                elements,
            });
        }
        Ok(&mut self.data[first..first + elements])
    }

    /// Flat offset of a block's first element, without slicing. Kernels that
    /// index with raw pointers want this.
    #[inline]
    pub fn block_offset(&self, block: Index<R>) -> Result<usize, BlockError> {
        self.block_bounds(block).map(|(first, _, _)| first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dense, Layout, Nest};

    #[test]
    fn dense_row_array_roundtrips_by_index() {
        let layout = Dense::row([4usize, 3usize]);
        let array =
            Array::<_, u32, 2>::from_index_fn(layout, |[x, y]| (y * 10 + x) as u32).unwrap();
        assert_eq!(array.as_slice().len(), 12);
        for y in 0..3 {
            for x in 0..4 {
                assert_eq!(*array.get([x, y]).unwrap(), (y * 10 + x) as u32);
            }
        }
        // row-major XYZ: x fastest
        assert_eq!(array.as_slice()[0..4], [0, 1, 2, 3]);
    }

    #[test]
    fn column_layout_changes_buffer_order_not_logical_values() {
        let row = Array::<_, u32, 2>::from_index_fn(Dense::row([3, 2]), |[x, y]| {
            (y * 10 + x) as u32
        })
        .unwrap();
        let col = Array::<_, u32, 2>::from_index_fn(Dense::column([3, 2]), |[x, y]| {
            (y * 10 + x) as u32
        })
        .unwrap();
        // same logical content
        for y in 0..2 {
            for x in 0..3 {
                assert_eq!(row.get([x, y]), col.get([x, y]));
            }
        }
        // different storage order: the whole point
        assert_ne!(row.as_slice(), col.as_slice());
        assert_eq!(row.as_slice(), &[0, 1, 2, 10, 11, 12]);
        assert_eq!(col.as_slice(), &[0, 10, 1, 11, 2, 12]);
    }

    #[test]
    fn nested_block_slices_are_contiguous_tiles() {
        // 2x2 grid of 2x2 tiles, both levels row-major.
        let inner = Dense::row([2usize, 2usize]);
        let outer = Dense::row([2usize, 2usize]);
        let nest = Nest::new(outer, inner.block_extent(), inner).unwrap();
        assert_eq!(nest.logical_shape(), [4, 4]);
        let array =
            Array::<_, u32, 2>::from_index_fn(nest, |[x, y]| (y * 10 + x) as u32).unwrap();

        // block (0,0) holds logical (0,0),(1,0),(0,1),(1,1)
        let b00 = array.block([0, 0]).unwrap();
        assert_eq!(b00, &[0, 1, 10, 11]);
        // block (1,0) holds x in 2..4, y in 0..2
        let b10 = array.block([1, 0]).unwrap();
        assert_eq!(b10, &[2, 3, 12, 13]);
        // block (1,1)
        let b11 = array.block([1, 1]).unwrap();
        assert_eq!(b11, &[22, 23, 32, 33]);
    }

    #[test]
    fn block_out_of_bounds_is_reported() {
        let inner = Dense::row([2usize, 2usize]);
        let outer = Dense::row([2usize, 2usize]);
        let nest = Nest::new(outer, inner.block_extent(), inner).unwrap();
        let array = Array::<_, u32, 2>::zeros(nest).unwrap();
        assert_eq!(array.block([2, 0]), Err(BlockError::OutOfBounds));
    }

    #[test]
    fn from_vec_rejects_size_mismatch() {
        let layout = Dense::row([2usize, 2usize]);
        assert!(Array::<_, u8, 2>::from_vec(layout.clone(), vec![0; 3]).is_none());
        assert!(Array::<_, u8, 2>::from_vec(layout, vec![0; 4]).is_some());
    }
}
