//! A small, legible Rust sketch of Carter-style layout algebra.
//!
//! The important bit is not fancy indexing syntax.  The important bit is:
//!
//! ```text
//! Layout = shape + partial index->address + total address->index + next
//! Array  = materialized buffer + layout witness
//! ```
//!
//! Address is layout-specific.  CSR address is `(row, offset)`, not just `offset`,
//! so decoding stays O(rank) instead of doing a row-pointer search.

use std::fmt::Debug;
use std::marker::PhantomData;

pub type Ix<const R: usize> = [usize; R];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range<A> {
    pub lo: A,
    pub hi: A,
}

pub trait Layout<const R: usize>: Clone {
    type Addr: Clone + Eq + Debug;

    fn shape(&self) -> Ix<R>;
    fn to_addr(&self, ix: Ix<R>) -> Option<Self::Addr>;
    fn to_ix(&self, addr: &Self::Addr) -> Ix<R>;
    fn first_addr(&self) -> Option<Self::Addr>;
    fn next_addr(&self, addr: &Self::Addr) -> Option<Self::Addr>;
    fn addr_as_usize(&self, addr: &Self::Addr) -> usize;

    fn contains(&self, ix: Ix<R>) -> bool {
        let sh = self.shape();
        ix.iter().zip(sh).all(|(&i, d)| i < d)
    }

    fn seek(&self, ix: Ix<R>) -> Option<(Ix<R>, Self::Addr)> {
        let mut a = self.first_addr()?;
        loop {
            let j = self.to_ix(&a);
            if j >= ix { return Some((j, a)); }
            a = self.next_addr(&a)?;
        }
    }
}

#[derive(Clone, Debug)]
pub struct Array<L, T, const R: usize> {
    pub layout: L,
    pub buf: Vec<T>,
}

impl<L: Layout<R>, T, const R: usize> Array<L, T, R> {
    pub fn from_vec(layout: L, buf: Vec<T>) -> Self { Self { layout, buf } }

    pub fn at(&self, ix: Ix<R>) -> Option<&T> {
        self.layout.to_addr(ix).map(|a| &self.buf[self.layout.addr_as_usize(&a)])
    }

    pub fn at_mut(&mut self, ix: Ix<R>) -> Option<&mut T> {
        let a = self.layout.to_addr(ix)?;
        let k = self.layout.addr_as_usize(&a);
        Some(&mut self.buf[k])
    }

    pub fn stream(&self) -> Stream<'_, L, T, R> {
        Stream { arr: self, next: self.layout.first_addr() }
    }
}

pub struct Stream<'a, L, T, const R: usize> {
    arr: &'a Array<L, T, R>,
    next: Option<L::Addr>,
}

impl<'a, L: Layout<R>, T, const R: usize> Iterator for Stream<'a, L, T, R> {
    type Item = (Ix<R>, &'a T);

    fn next(&mut self) -> Option<Self::Item> {
        let a = self.next.take()?;
        let ix = self.arr.layout.to_ix(&a);
        let k = self.arr.layout.addr_as_usize(&a);
        self.next = self.arr.layout.next_addr(&a);
        Some((ix, &self.arr.buf[k]))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order { LeftInner, RightInner }

#[derive(Clone, Debug)]
pub struct Dense<const R: usize> {
    shape: Ix<R>,
    stride: Ix<R>,
    order: Order,
}

impl<const R: usize> Dense<R> {
    pub fn left_inner(shape: Ix<R>) -> Self { Self::new(shape, Order::LeftInner) }
    pub fn right_inner(shape: Ix<R>) -> Self { Self::new(shape, Order::RightInner) }

    pub fn new(shape: Ix<R>, order: Order) -> Self {
        let mut stride = [0; R];
        match order {
            Order::LeftInner => {
                let mut s = 1;
                for i in 0..R { stride[i] = s; s *= shape[i]; }
            }
            Order::RightInner => {
                let mut s = 1;
                for i in (0..R).rev() { stride[i] = s; s *= shape[i]; }
            }
        }
        Self { shape, stride, order }
    }

    pub fn len(&self) -> usize { self.shape.iter().product() }
}

impl<const R: usize> Layout<R> for Dense<R> {
    type Addr = usize;

    fn shape(&self) -> Ix<R> { self.shape }

    fn to_addr(&self, ix: Ix<R>) -> Option<Self::Addr> {
        self.contains(ix).then(|| ix.iter().zip(self.stride).map(|(&i, s)| i * s).sum())
    }

    fn to_ix(&self, addr: &Self::Addr) -> Ix<R> {
        let mut n = *addr;
        let mut ix = [0; R];
        match self.order {
            Order::LeftInner => for i in (0..R).rev() { ix[i] = n / self.stride[i]; n %= self.stride[i]; },
            Order::RightInner => for i in 0..R { ix[i] = n / self.stride[i]; n %= self.stride[i]; },
        }
        ix
    }

    fn first_addr(&self) -> Option<Self::Addr> { (self.len() > 0).then_some(0) }
    fn next_addr(&self, addr: &Self::Addr) -> Option<Self::Addr> { (*addr + 1 < self.len()).then_some(*addr + 1) }
    fn addr_as_usize(&self, addr: &Self::Addr) -> usize { *addr }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrAddr { pub row: usize, pub off: usize }

#[derive(Clone, Debug)]
pub struct Csr {
    rows: usize,
    cols: usize,
    rowptr: Vec<usize>,
    colidx: Vec<usize>,
}

impl Csr {
    pub fn new(rows: usize, cols: usize, rowptr: Vec<usize>, colidx: Vec<usize>) -> Self {
        assert_eq!(rowptr.len(), rows + 1, "CSR rowptr length must be rows+1");
        assert_eq!(*rowptr.last().unwrap(), colidx.len(), "rowptr last must equal nnz");
        assert!(rowptr.windows(2).all(|w| w[0] <= w[1]), "rowptr must be monotone");
        assert!(colidx.iter().all(|&c| c < cols), "col index out of bounds");
        Self { rows, cols, rowptr, colidx }
    }

    pub fn nnz(&self) -> usize { self.colidx.len() }

    fn row_of_off_after(&self, mut row: usize, off: usize) -> Option<usize> {
        while row < self.rows {
            if self.rowptr[row] <= off && off < self.rowptr[row + 1] { return Some(row); }
            row += 1;
        }
        None
    }
}

impl Layout<2> for Csr {
    type Addr = CsrAddr;

    fn shape(&self) -> Ix<2> { [self.cols, self.rows] }

    fn to_addr(&self, [x, y]: Ix<2>) -> Option<Self::Addr> {
        if x >= self.cols || y >= self.rows { return None; }
        let lo = self.rowptr[y];
        let hi = self.rowptr[y + 1];
        self.colidx[lo..hi]
            .binary_search(&x)
            .ok()
            .map(|k| CsrAddr { row: y, off: lo + k })
    }

    fn to_ix(&self, a: &Self::Addr) -> Ix<2> { [self.colidx[a.off], a.row] }

    fn first_addr(&self) -> Option<Self::Addr> {
        let off = 0;
        self.row_of_off_after(0, off).map(|row| CsrAddr { row, off })
    }

    fn next_addr(&self, a: &Self::Addr) -> Option<Self::Addr> {
        let off = a.off + 1;
        if off >= self.nnz() { return None; }
        let row = if off < self.rowptr[a.row + 1] { a.row } else { self.row_of_off_after(a.row + 1, off)? };
        Some(CsrAddr { row, off })
    }

    fn addr_as_usize(&self, a: &Self::Addr) -> usize { a.off }

    fn seek(&self, [x, y]: Ix<2>) -> Option<(Ix<2>, Self::Addr)> {
        if y >= self.rows { return None; }
        for row in y..self.rows {
            let lo = self.rowptr[row];
            let hi = self.rowptr[row + 1];
            let start_x = if row == y { x } else { 0 };
            let k = self.colidx[lo..hi].partition_point(|&c| c < start_x);
            if lo + k < hi {
                let a = CsrAddr { row, off: lo + k };
                return Some((self.to_ix(&a), a));
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct Tile<L, const R: usize> {
    extent: Ix<R>,
    inner: L,
}

impl<L, const R: usize> Tile<L, R> {
    pub fn new(extent: Ix<R>, inner: L) -> Self { Self { extent, inner } }
}

impl<L: Layout<R>, const R: usize> Layout<R> for Tile<L, R> {
    type Addr = L::Addr;
    fn shape(&self) -> Ix<R> { self.extent }
    fn to_addr(&self, ix: Ix<R>) -> Option<Self::Addr> { self.contains(ix).then(|| self.inner.to_addr(ix)).flatten() }
    fn to_ix(&self, a: &Self::Addr) -> Ix<R> { self.inner.to_ix(a) }
    fn first_addr(&self) -> Option<Self::Addr> { self.inner.first_addr() }
    fn next_addr(&self, a: &Self::Addr) -> Option<Self::Addr> { self.inner.next_addr(a) }
    fn addr_as_usize(&self, a: &Self::Addr) -> usize { self.inner.addr_as_usize(a) }
}

#[derive(Clone, Debug)]
pub struct Nest<O, I, const R: usize> {
    pub outer: O,
    pub inner: I,
    _r: PhantomData<[usize; R]>,
}

impl<O, I, const R: usize> Nest<O, I, R> {
    pub fn new(outer: O, inner: I) -> Self { Self { outer, inner, _r: PhantomData } }
}

impl<O: Layout<R>, I: Layout<R>, const R: usize> Layout<R> for Nest<O, I, R> {
    type Addr = (O::Addr, I::Addr);

    fn shape(&self) -> Ix<R> {
        let o = self.outer.shape();
        let i = self.inner.shape();
        std::array::from_fn(|k| o[k] * i[k])
    }

    fn to_addr(&self, ix: Ix<R>) -> Option<Self::Addr> {
        let tile = self.inner.shape();
        let oi = std::array::from_fn(|k| ix[k] / tile[k]);
        let ii = std::array::from_fn(|k| ix[k] % tile[k]);
        Some((self.outer.to_addr(oi)?, self.inner.to_addr(ii)?))
    }

    fn to_ix(&self, (oa, ia): &Self::Addr) -> Ix<R> {
        let tile = self.inner.shape();
        let oi = self.outer.to_ix(oa);
        let ii = self.inner.to_ix(ia);
        std::array::from_fn(|k| oi[k] * tile[k] + ii[k])
    }

    fn first_addr(&self) -> Option<Self::Addr> { Some((self.outer.first_addr()?, self.inner.first_addr()?)) }

    fn next_addr(&self, (oa, ia): &Self::Addr) -> Option<Self::Addr> {
        if let Some(ni) = self.inner.next_addr(ia) { return Some((oa.clone(), ni)); }
        Some((self.outer.next_addr(oa)?, self.inner.first_addr()?))
    }

    fn addr_as_usize(&self, (oa, ia): &Self::Addr) -> usize {
        self.outer.addr_as_usize(oa) * self.inner.shape().iter().product::<usize>() + self.inner.addr_as_usize(ia)
    }
}

#[derive(Clone, Debug)]
pub struct Page<L, const R: usize> {
    chunks: Vec<L>,
    starts: Vec<usize>,
    shape: Ix<R>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageAddr<A> { pub chunk: usize, pub inner: A }

impl<L: Layout<R>, const R: usize> Page<L, R> {
    pub fn new(chunks: Vec<L>) -> Self {
        assert!(!chunks.is_empty(), "Page needs at least one chunk");
        let mut starts = Vec::with_capacity(chunks.len() + 1);
        let mut outer = 0;
        let mut base = chunks[0].shape();
        starts.push(0);
        for c in &chunks {
            let sh = c.shape();
            assert_eq!(&sh[..R.saturating_sub(1)], &base[..R.saturating_sub(1)], "page chunks must agree off major axis");
            outer += sh[R - 1];
            starts.push(outer);
        }
        base[R - 1] = outer;
        Self { chunks, starts, shape: base }
    }
}

impl<L: Layout<R>, const R: usize> Layout<R> for Page<L, R> {
    type Addr = PageAddr<L::Addr>;

    fn shape(&self) -> Ix<R> { self.shape }

    fn to_addr(&self, ix: Ix<R>) -> Option<Self::Addr> {
        if !self.contains(ix) { return None; }
        let major = ix[R - 1];
        let chunk = self.starts.partition_point(|&s| s <= major) - 1;
        let mut local = ix;
        local[R - 1] -= self.starts[chunk];
        Some(PageAddr { chunk, inner: self.chunks[chunk].to_addr(local)? })
    }

    fn to_ix(&self, a: &Self::Addr) -> Ix<R> {
        let mut ix = self.chunks[a.chunk].to_ix(&a.inner);
        ix[R - 1] += self.starts[a.chunk];
        ix
    }

    fn first_addr(&self) -> Option<Self::Addr> {
        for (chunk, l) in self.chunks.iter().enumerate() {
            if let Some(inner) = l.first_addr() { return Some(PageAddr { chunk, inner }); }
        }
        None
    }

    fn next_addr(&self, a: &Self::Addr) -> Option<Self::Addr> {
        if let Some(inner) = self.chunks[a.chunk].next_addr(&a.inner) { return Some(PageAddr { chunk: a.chunk, inner }); }
        for chunk in a.chunk + 1..self.chunks.len() {
            if let Some(inner) = self.chunks[chunk].first_addr() { return Some(PageAddr { chunk, inner }); }
        }
        None
    }

    fn addr_as_usize(&self, a: &Self::Addr) -> usize {
        let prior: usize = self.chunks[..a.chunk].iter().map(|l| l.shape().iter().product::<usize>()).sum();
        prior + self.chunks[a.chunk].addr_as_usize(&a.inner)
    }
}

#[derive(Clone, Debug)]
pub struct EntryCache<L> {
    pub cache_key: u64,
    pub layout: L,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EcAddr<A> { pub cache_key: u64, pub inner: A }

impl<L: Layout<R>, const R: usize> Layout<R> for EntryCache<L> {
    type Addr = EcAddr<L::Addr>;
    fn shape(&self) -> Ix<R> { self.layout.shape() }
    fn to_addr(&self, ix: Ix<R>) -> Option<Self::Addr> { self.layout.to_addr(ix).map(|inner| EcAddr { cache_key: self.cache_key, inner }) }
    fn to_ix(&self, a: &Self::Addr) -> Ix<R> { self.layout.to_ix(&a.inner) }
    fn first_addr(&self) -> Option<Self::Addr> { self.layout.first_addr().map(|inner| EcAddr { cache_key: self.cache_key, inner }) }
    fn next_addr(&self, a: &Self::Addr) -> Option<Self::Addr> { self.layout.next_addr(&a.inner).map(|inner| EcAddr { cache_key: self.cache_key, inner }) }
    fn addr_as_usize(&self, a: &Self::Addr) -> usize { self.layout.addr_as_usize(&a.inner) }
}

pub fn copy_layout<S, D, T: Clone, const R: usize>(src: &Array<S, T, R>, dst_layout: D, fill: T) -> Array<D, T, R>
where
    S: Layout<R>,
    D: Layout<R>,
{
    assert_eq!(src.layout.shape(), dst_layout.shape(), "copy requires equal logical shape");
    let len = dst_layout.shape().iter().product();
    let mut dst = Array::from_vec(dst_layout, vec![fill; len]);
    for (ix, x) in src.stream() {
        if let Some(slot) = dst.at_mut(ix) { *slot = x.clone(); }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_left_inner_materialized() {
        let l = Dense::<2>::left_inner([2, 3]);
        let a = Array::from_vec(l, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(a.at([0, 0]), Some(&0));
        assert_eq!(a.at([1, 0]), Some(&1));
        assert_eq!(a.at([0, 1]), Some(&2));
        assert_eq!(a.stream().map(|(ix, x)| (ix, *x)).collect::<Vec<_>>(), vec![([0,0],0),([1,0],1),([0,1],2),([1,1],3),([0,2],4),([1,2],5)]);
    }

    #[test]
    fn csr_address_carries_row() {
        let l = Csr::new(3, 4, vec![0, 2, 2, 4], vec![0, 3, 1, 2]);
        let a = Array::from_vec(l.clone(), vec![10, 13, 21, 22]);
        assert_eq!(a.at([3, 0]), Some(&13));
        assert_eq!(a.at([0, 1]), None);
        let addr = l.to_addr([2, 2]).unwrap();
        assert_eq!(addr, CsrAddr { row: 2, off: 3 });
        assert_eq!(l.to_ix(&addr), [2, 2]);
        assert_eq!(a.stream().map(|(ix, x)| (ix, *x)).collect::<Vec<_>>(), vec![([0,0],10),([3,0],13),([1,2],21),([2,2],22)]);
    }

    #[test]
    fn nest_is_inner_then_outer() {
        let outer = Dense::<2>::left_inner([2, 2]);
        let inner = Dense::<2>::left_inner([2, 3]);
        let l = Nest::<_, _, 2>::new(outer, inner);
        assert_eq!(l.shape(), [4, 6]);
        assert_eq!(l.to_ix(&l.to_addr([3, 4]).unwrap()), [3, 4]);
    }

    #[test]
    fn page_zero_copy_concat_shape() {
        let p = Page::<_, 2>::new(vec![Dense::<2>::left_inner([2, 2]), Dense::<2>::left_inner([2, 3])]);
        assert_eq!(p.shape(), [2, 5]);
        assert_eq!(p.to_ix(&p.to_addr([1, 3]).unwrap()), [1, 3]);
    }
}
