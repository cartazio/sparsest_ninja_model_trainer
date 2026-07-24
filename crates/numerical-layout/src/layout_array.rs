//! Arrays as a function of layout expressions.
//!
//! [`Array`](crate::Array) is one storage strategy: a layout and a `Vec`.
//! That is not general enough for the layouts this crate composes. A
//! `Paged` array wants its chunks in separate allocations. A structure of
//! arrays wants many value buffers keyed by one layout. A projected row
//! wants to borrow its parent's buffer rather than own anything.
//!
//! All of those are arrays over a layout; none of them is a `Vec`. So the
//! array-ness is a trait, parameterized by the layout, and the storage is
//! the implementor's business.
//!
//! # Projection closes over the trait
//!
//! The reason this works for arbitrary composition —
//! `Paged(Csr ⊗ Nest(Tile) ⊗ Ragged(..))` and worse — is that projecting a
//! layout yields *another layout*. So projecting an array yields another
//! array, over the projected layout, and a kernel written against
//! [`LayoutArray`] never learns which combinator it is standing on:
//!
//! ```text
//!   LayoutArray<Paged<..>>          project chunk k
//!     -> LayoutArray<Csr ⊗ Nest>    project row r
//!        -> LayoutArray<Nest>       project tile t
//!           -> LayoutArray<Tile>    read elements
//! ```
//!
//! Each arrow is [`ProjectArray::project`], and each result satisfies the
//! same trait. The recursion terminates wherever the layout stops
//! projecting, not at a depth this module knows about.

use crate::Layout;

/// Values addressed by a layout.
///
/// The layout supplies the addresses; the implementor supplies the storage.
/// Nothing here assumes contiguity, ownership, or a single buffer.
pub trait LayoutArray<const R: usize> {
    /// The layout expression that addresses this array.
    type Layout: Layout<R>;
    /// The element type.
    type Elem;

    /// The addressing structure.
    fn layout(&self) -> &Self::Layout;

    /// The element at an address, or `None` if the address is not manifest.
    fn at(&self, address: &<Self::Layout as Layout<R>>::Address) -> Option<&Self::Elem>;

    /// Number of manifest elements. Derived from the layout by default;
    /// override when the implementor can answer more cheaply.
    fn manifest_len(&self) -> usize {
        let layout = self.layout();
        match layout.address_range() {
            Some(range) => layout.address_pop_count(&range),
            None => 0,
        }
    }

    /// Walk every element in layout order.
    ///
    /// This is the traversal a kernel wants when it has no structure to
    /// exploit; kernels that do have structure project first.
    fn entries(&self) -> LayoutEntries<'_, Self, R>
    where
        Self: Sized,
    {
        let cursor = self.layout().address_range().map(|r| r.least);
        LayoutEntries { array: self, cursor }
    }
}

/// Mutable counterpart of [`LayoutArray`].
pub trait LayoutArrayMut<const R: usize>: LayoutArray<R> {
    fn at_mut(
        &mut self,
        address: &<Self::Layout as Layout<R>>::Address,
    ) -> Option<&mut Self::Elem>;
}

/// Iterator over `(address, &element)` in layout order.
pub struct LayoutEntries<'a, A, const R: usize>
where
    A: LayoutArray<R>,
{
    array: &'a A,
    cursor: Option<<A::Layout as Layout<R>>::Address>,
}

impl<'a, A, const R: usize> Iterator for LayoutEntries<'a, A, R>
where
    A: LayoutArray<R>,
{
    type Item = (<A::Layout as Layout<R>>::Address, &'a A::Elem);

    fn next(&mut self) -> Option<Self::Item> {
        let address = self.cursor.clone()?;
        let element = self.array.at(&address)?;
        self.cursor = self.array.layout().next_addr(&address);
        Some((address, element))
    }
}

/// Arrays whose layout projects, yielding an array over the projected
/// layout.
///
/// `Sel` is the selector: a major-axis index for a row projection, a chunk
/// id for a paged one, a tile coordinate for a nested one. Each combinator
/// chooses what it accepts, and the result is another [`LayoutArray`] — so
/// composition of combinators is composition of projections.
pub trait ProjectArray<'a, Sel, const R: usize, const SUB: usize>: LayoutArray<R> {
    /// The array type one projection down.
    type Projected: LayoutArray<SUB, Elem = Self::Elem>;

    /// Project. `None` when the selector is out of range.
    fn project(&'a self, selector: Sel) -> Option<Self::Projected>;
}

// ---- instances -----------------------------------------------------------

/// The owning implementor: a layout and a `Vec`.
impl<L, T, const R: usize> LayoutArray<R> for crate::Array<L, T, R>
where
    L: Layout<R>,
{
    type Layout = L;
    type Elem = T;

    fn layout(&self) -> &L {
        crate::Array::layout(self)
    }

    fn at(&self, address: &L::Address) -> Option<&T> {
        self.at_address(address)
    }
}

impl<L, T, const R: usize> LayoutArrayMut<R> for crate::Array<L, T, R>
where
    L: Layout<R>,
{
    fn at_mut(&mut self, address: &L::Address) -> Option<&mut T> {
        self.at_address_mut(address)
    }
}

/// A layout paired with a borrowed buffer.
///
/// The only difference from [`crate::Array`] is who owns the values, so this
/// is generic in the layout exactly as `Array` is. Projection produces views,
/// because projection is address arithmetic and must not copy.
///
/// Addresses index `values` directly, which is why a projected view borrows
/// the *parent's whole buffer* rather than a subslice: the projected layout's
/// addresses are still parent positions.
#[derive(Clone, Copy, Debug)]
pub struct View<'a, L, T, const R: usize>
where
    L: Layout<R>,
{
    layout: L,
    /// Exactly the values this view covers.
    ///
    /// Resolved once, when the view is made. A projection already knows where
    /// its run starts — that is what the projection computed — so carrying the
    /// parent buffer plus a base and re-slicing on every access would be
    /// recomputing the projection's own answer.
    values: &'a [T],
}

impl<'a, L, T, const R: usize> View<'a, L, T, R>
where
    L: Layout<R>,
{
    /// Build a view over exactly `values`.
    ///
    /// `values` must be the run this layout addresses, not a larger buffer
    /// containing it. Use [`View::project_from`] when slicing out of a parent.
    pub fn new(layout: L, values: &'a [T]) -> Self {
        Self { layout, values }
    }

    /// Build a view by resolving a run out of `parent` at construction time.
    ///
    /// This is the projection path: the base and length are known once, here,
    /// and never recomputed.
    pub fn project_from(layout: L, parent: &'a [T], base: usize, len: usize) -> Option<Self> {
        let values = parent.get(base..base + len)?;
        Some(Self { layout, values })
    }

    /// The values this view covers.
    pub fn values(&self) -> &'a [T] {
        self.values
    }
}

impl<'a, L, T, const R: usize> LayoutArray<R> for View<'a, L, T, R>
where
    L: Layout<R>,
{
    type Layout = L;
    type Elem = T;

    fn layout(&self) -> &L {
        &self.layout
    }

    /// Single-element access, for callers that genuinely want one element.
    /// Inner loops should use [`crate::TaggedAccess`] instead: this pays an
    /// `Option` and a bounds check per call for a case the projection
    /// already decided.
    /// Single-element access by enumeration rank within this view's run.
    ///
    /// Correct now that the view holds its own run: rank and position
    /// coincide inside it. Inner loops should still use
    /// [`crate::TaggedAccess`] — this pays an `Option` and a bounds check per
    /// call for a case the projection already decided.
    fn at(&self, address: &L::Address) -> Option<&T> {
        self.values.get(self.layout.address_rank(address)?)
    }
}

/// A rank-1 sparse view: what a CSR row projects to.
pub type Sparse1dView<'a, T> = View<'a, crate::Sparse1d<'a>, T, 1>;



/// Projecting a CSR-addressed array by major-axis index yields an array over
/// the projected rank-1 layout. Rank 2 -> rank 1, no copy.
impl<'a, T> ProjectArray<'a, usize, 2, 1> for crate::Array<crate::Csr, T, 2>
where
    T: 'a,
{
    type Projected = Sparse1dView<'a, T>;

    fn project(&'a self, row: usize) -> Option<Sparse1dView<'a, T>> {
        use crate::sparse1d::MajorAxisProject;
        let fiber = crate::Array::layout(self).major_axis_project(row)?;
        let base = fiber.base() as usize;
        let len = fiber.nnz();
        View::project_from(fiber, self.as_slice(), base, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Array, Csr, Dense};

    #[test]
    fn array_is_a_layout_array() {
        let a = Array::<_, u32, 2>::from_index_fn(Dense::row([3, 2]), |[x, y]| {
            (y * 10 + x) as u32
        })
        .unwrap();
        assert_eq!(LayoutArray::manifest_len(&a), 6);
        let addr = Array::layout(&a).to_address([1, 1]).unwrap();
        assert_eq!(LayoutArray::at(&a, &addr), Some(&11));
    }

    #[test]
    fn entries_walk_in_layout_order() {
        let a = Array::<_, u32, 2>::from_index_fn(Dense::row([3, 2]), |[x, y]| {
            (y * 10 + x) as u32
        })
        .unwrap();
        let got: Vec<u32> = a.entries().map(|(_, v)| *v).collect();
        assert_eq!(got, vec![0, 1, 2, 10, 11, 12]);
    }

    #[test]
    fn projection_yields_another_layout_array() {
        // 3x8: rows {1,4}, {}, {0,2,7}
        let csr = Csr::new(3, 8, vec![0, 2, 2, 5], vec![1, 4, 0, 2, 7]).unwrap();
        let a = Array::<Csr, f32, 2>::from_vec(csr, vec![10.0, 40.0, 0.0, 20.0, 70.0])
            .unwrap();

        // project row 2 -> a rank-1 LayoutArray
        let row = a.project(2).expect("row 2");
        assert_eq!(LayoutArray::manifest_len(&row), 3);

        // inner loops go through the tag, not per-element lookup
        use crate::{Access, TaggedAccess};
        match row.access() {
            Access::Contiguous { vals, coords } => {
                assert_eq!(vals, &[0.0, 20.0, 70.0]);
                assert_eq!(coords, &[0, 2, 7]);
            }
            other => panic!("a populated CSR row is contiguous, got {other:?}"),
        }

        // and the projected layout is still a layout
        assert_eq!(LayoutArray::layout(&row).to_address([7]).unwrap().off, 4);
    }

    #[test]
    fn empty_row_tags_as_empty() {
        use crate::{Access, TaggedAccess};
        let csr = Csr::new(3, 8, vec![0, 2, 2, 5], vec![1, 4, 0, 2, 7]).unwrap();
        let a = Array::<Csr, f32, 2>::from_vec(csr, vec![10.0, 40.0, 0.0, 20.0, 70.0])
            .unwrap();
        assert!(matches!(a.project(1).unwrap().access(), Access::Empty));
    }

    #[test]
    fn empty_row_projects_to_an_empty_array() {
        let csr = Csr::new(3, 8, vec![0, 2, 2, 5], vec![1, 4, 0, 2, 7]).unwrap();
        let a = Array::<Csr, f32, 2>::from_vec(csr, vec![10.0, 40.0, 0.0, 20.0, 70.0])
            .unwrap();
        let row = a.project(1).unwrap();
        assert_eq!(LayoutArray::manifest_len(&row), 0);
        assert_eq!(row.entries().count(), 0);
    }

    #[test]
    fn out_of_range_row_has_no_projection() {
        let csr = Csr::new(3, 8, vec![0, 2, 2, 5], vec![1, 4, 0, 2, 7]).unwrap();
        let a = Array::<Csr, f32, 2>::from_vec(csr, vec![10.0, 40.0, 0.0, 20.0, 70.0])
            .unwrap();
        assert!(a.project(3).is_none());
    }

    #[test]
    fn works_over_a_sparse_layout_too() {
        // the trait is a function of the layout: same code, Csr instead
        let csr = Csr::new(2, 4, vec![0, 2, 3], vec![1, 3, 0]).unwrap();
        let a = Array::<Csr, f32, 2>::from_vec(csr, vec![7.0, 8.0, 9.0]).unwrap();
        assert_eq!(LayoutArray::manifest_len(&a), 3);
        let got: Vec<f32> = a.entries().map(|(_, v)| *v).collect();
        assert_eq!(got, vec![7.0, 8.0, 9.0]);
    }
}

impl<'a, T> crate::TaggedAccess<'a> for Sparse1dView<'a, T> {
    type Elem = T;

    /// A projected CSR row is a contiguous run: its values sit consecutively
    /// in the parent buffer starting at the row's base, paired with the
    /// row's coordinate slice.
    fn access(&self) -> crate::Access<'a, T> {
        let coords = self.layout().coords();
        if coords.is_empty() {
            return crate::Access::Empty;
        }
        // The run was resolved at projection time; nothing to compute.
        crate::Access::Contiguous {
            vals: self.values,
            coords,
        }
    }
}
