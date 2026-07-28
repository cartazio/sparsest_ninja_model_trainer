//! Stable-Rust approximation of `haskell_flavor.hs`.
//!
//! This is an API sketch, not production code.  Public names carry the
//! semantics.  Private helpers may share stride construction internally.

use core::marker::PhantomData;

pub type Index<const R: usize> = [usize; R];
pub type Shape<const R: usize> = [usize; R];

pub trait Layout<const R: usize>: Clone {
    type Address: Copy + Eq;
    type Logical: Layout<R>;

    fn logical_shape(&self) -> Shape<R>;
    fn logical_form(&self) -> Self::Logical;

    fn to_address(&self, index: Index<R>) -> Option<Self::Address>;
    fn to_index(&self, address: Self::Address) -> Index<R>;
    fn next_address(&self, address: Self::Address) -> Option<Self::Address>;
}

/// Coordinate zero is innermost.
pub struct Rowed<const R: usize> {
    shape: Shape<R>,
    // Private cached mechanics, not another public layout concept.
    strides: [usize; R],
}

/// Coordinate R-1 is innermost.
pub struct Columned<const R: usize> {
    shape: Shape<R>,
    strides: [usize; R],
}

/// `innermost_first` is checked to be a permutation of `0..R`.
///
/// Stable Rust cannot conveniently use `[usize; R]` as a const generic, so
/// the fully general order is a value.  Rowed and Columned remain distinct
/// public layout types rather than enum tags inside a pretend Dense layout.
pub struct Permuted<const R: usize> {
    shape: Shape<R>,
    innermost_first: [usize; R],
    strides: [usize; R],
}

pub struct InvalidPermutation;

impl<const R: usize> Rowed<R> {
    pub fn new(shape: Shape<R>) -> Self {
        todo!()
    }
}

impl<const R: usize> Columned<R> {
    pub fn new(shape: Shape<R>) -> Self {
        todo!()
    }
}

impl<const R: usize> Permuted<R> {
    pub fn new(
        shape: Shape<R>,
        innermost_first: [usize; R],
    ) -> Result<Self, InvalidPermutation> {
        todo!()
    }
}

pub struct Padded<L, const R: usize> {
    physical: L,
    visible_shape: Shape<R>,
}

pub struct Tiled<L, const R: usize>(L);

pub struct Nest<Outer, Inner, const R: usize> {
    outer: Outer,
    inner: Tiled<Inner, R>,
}

/// A manifest, representation-owned tile name.
///
/// No pointer, allocation borrow, or compiled affine run is exposed here.
pub struct TileHandle<L, S>
where
    L: Layout<2>,
    S: TileShape,
{
    origin: L::Address,
    _meaning: PhantomData<fn() -> (L, S)>,
}

pub trait TileShape {
    const ROWS: usize;
    const COLUMNS: usize;
    const ELEMENTS: usize = Self::ROWS * Self::COLUMNS;
}

pub enum QPanel16x6 {}
impl TileShape for QPanel16x6 {
    const ROWS: usize = 16;
    const COLUMNS: usize = 6;
}

pub enum KPanel16x16 {}
impl TileShape for KPanel16x16 {
    const ROWS: usize = 16;
    const COLUMNS: usize = 16;
}

pub enum Score6x16 {}
impl TileShape for Score6x16 {
    const ROWS: usize = 6;
    const COLUMNS: usize = 16;
}

/// Shaped access capabilities passed whole to kernels.
///
/// Their representation can become a pointer, a base-plus-strides pair, or a
/// platform-specific register-loading object without changing kernel calls.
pub struct ReadTile<'a, S: TileShape, T> {
    private: ReadTileRepr<'a, T>,
    _shape: PhantomData<fn() -> S>,
}

pub struct WriteTile<'a, S: TileShape, T> {
    private: WriteTileRepr<'a, T>,
    _shape: PhantomData<fn() -> S>,
}

enum ReadTileRepr<'a, T> {
    Contiguous(&'a [T]),
    Strided {
        values: &'a [T],
        row_stride: isize,
        column_stride: isize,
    },
}

enum WriteTileRepr<'a, T> {
    Contiguous(&'a mut [T]),
    Strided {
        values: &'a mut [T],
        row_stride: isize,
        column_stride: isize,
    },
}

pub trait ResolveTiles<T>: Layout<2> {
    fn read_tile<'a, S: TileShape>(
        &self,
        storage: &'a [T],
        handle: TileHandle<Self, S>,
    ) -> ReadTile<'a, S, T>
    where
        Self: Sized;

    fn write_tile<'a, S: TileShape>(
        &self,
        storage: &'a mut [T],
        handle: TileHandle<Self, S>,
    ) -> WriteTile<'a, S, T>
    where
        Self: Sized;
}

pub unsafe fn qk_6x16(
    q: [ReadTile<'_, QPanel16x6, f32>; 8],
    k: [ReadTile<'_, KPanel16x16, f32>; 8],
    scale: f32,
    scores: WriteTile<'_, Score6x16, f32>,
) {
    todo!()
}

pub unsafe fn pv_6x16<const SOURCE_TILES: usize>(
    weights: [ReadTile<'_, Score6x16, f32>; SOURCE_TILES],
    values: [ReadTile<'_, KPanel16x16, f32>; SOURCE_TILES],
    output: WriteTile<'_, Score6x16, f32>,
) {
    todo!()
}
