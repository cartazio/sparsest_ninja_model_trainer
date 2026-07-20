//! Layout Algebra (Carter Schonwald) for the sparse weight store.
//!
//! A layout mediates Index space (logical coords) <-> Address space (physical).
//! We only need the 2-D matrix case here. CSR forces Addr = (row, offset) so that
//! `dec` (address -> index) is O(r) — a flat integer address could not decode the
//! row without a search. This is the `numerical` `Layout` class, specialised.
//!
//!   lkup : Idx        -> Option<Addr>     (index -> address; partial: 0 if absent)
//!   dec  : Addr       -> Idx              (address -> index; total)
//!   next : Addr       -> Option<Addr>     (successor live address; O(1) amortised)
//!   seek : Idx        -> Option<(Idx,Addr)> (first live index >= i; for regrowth scans)
//!
//! Invariants (Carter's axioms): dec(lkup(i)) = i ; seek(i)=(i,a) => lkup(i)=a.

/// Logical 2-D index into the AMBIENT [rows x cols] space (never materialised dense).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Idx {
    pub row: u32,
    pub col: u32,
}

/// CSR address: which row, and the offset into that row's live run.
/// Carrying `row` in the address is what makes `dec` O(1) instead of a binary search.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Addr {
    pub row: u32,
    pub off: u32, // absolute offset into the flat col_idx / val arrays
}

/// CSR layout over an ambient rows x cols space, storing only `nnz` live coordinates.
/// `row_ptr[r]..row_ptr[r+1]` is the live run of row r; `col_idx[off]` its column.
pub struct Csr {
    pub rows: u32,
    pub cols: u32,
    pub row_ptr: Vec<u32>, // len rows+1
    pub col_idx: Vec<u32>, // len nnz, ascending within each row
}

impl Csr {
    /// Build a CSR layout from an arbitrary set of live (row,col) coordinates.
    /// Returns the layout plus the permutation that maps build-order -> CSR-order,
    /// so parallel value arrays (val/m/v/ring) can be reordered to match.
    pub fn from_coords(rows: u32, cols: u32, coords: &[(u32, u32)]) -> (Csr, Vec<usize>) {
        let mut order: Vec<usize> = (0..coords.len()).collect();
        order.sort_by_key(|&k| (coords[k].0, coords[k].1));
        let mut row_ptr = vec![0u32; rows as usize + 1];
        let mut col_idx = Vec::with_capacity(coords.len());
        for &k in &order {
            let (r, c) = coords[k];
            row_ptr[r as usize + 1] += 1;
            col_idx.push(c);
        }
        for r in 0..rows as usize {
            row_ptr[r + 1] += row_ptr[r];
        }
        (Csr { rows, cols, row_ptr, col_idx }, order)
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// dec : Addr -> Idx  (total, O(1)).
    #[inline]
    pub fn dec(&self, a: Addr) -> Idx {
        Idx { row: a.row, col: self.col_idx[a.off as usize] }
    }

    /// next : Addr -> Option<Addr>  (successor live address, streaming traversal).
    /// Skips over empty rows to satisfy O(1) amortised.
    #[inline]
    pub fn next(&self, a: Addr) -> Option<Addr> {
        let noff = a.off + 1;
        let mut r = a.row;
        // advance row while noff has reached the end of row r's run
        while (r as usize) < self.rows as usize && noff >= self.row_ptr[r as usize + 1] {
            r += 1;
        }
        if (r as usize) >= self.rows as usize {
            None
        } else {
            Some(Addr { row: r, off: noff.max(self.row_ptr[r as usize]) })
        }
    }

    /// The first live address (lowest row with entries), or None if empty.
    #[inline]
    pub fn first(&self) -> Option<Addr> {
        for r in 0..self.rows {
            if self.row_ptr[r as usize + 1] > self.row_ptr[r as usize] {
                return Some(Addr { row: r, off: self.row_ptr[r as usize] });
            }
        }
        None
    }

    /// lkup : Idx -> Option<Addr>  (O(log nnz_row) binary search within the row run).
    pub fn lkup(&self, i: Idx) -> Option<Addr> {
        let lo = self.row_ptr[i.row as usize] as usize;
        let hi = self.row_ptr[i.row as usize + 1] as usize;
        match self.col_idx[lo..hi].binary_search(&i.col) {
            Ok(k) => Some(Addr { row: i.row, off: (lo + k) as u32 }),
            Err(_) => None,
        }
    }
}
