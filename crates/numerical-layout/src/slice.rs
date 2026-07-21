//! Rank-aware rectilinear slice syntax.
//!
//! The recursive Rust types mirror Numerical's `RSlice from to` GADT. The
//! executable axis list is derived from this typed object, never accepted as
//! the unchecked source representation.

use std::marker::PhantomData;

pub trait Nat {
    const USIZE: usize;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Z;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct S<N>(PhantomData<fn() -> N>);

impl Nat for Z {
    const USIZE: usize = 0;
}

impl<N: Nat> Nat for S<N> {
    const USIZE: usize = N::USIZE + 1;
}

pub type R0 = Z;
pub type R1 = S<R0>;
pub type R2 = S<R1>;
pub type R3 = S<R2>;
pub type R4 = S<R3>;
pub type R5 = S<R4>;
pub type R6 = S<R5>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisSlice {
    Pick(usize),
    RangeInclusive { lo: usize, hi: usize },
    All,
}

pub trait RSlice<From: Nat, To: Nat>: Clone {
    fn append_axes(&self, axes: &mut Vec<AxisSlice>);

    fn axes(&self) -> Vec<AxisSlice> {
        let mut axes = Vec::with_capacity(From::USIZE);
        self.append_axes(&mut axes);
        debug_assert_eq!(axes.len(), From::USIZE);
        axes
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nil;

impl RSlice<Z, Z> for Nil {
    fn append_axes(&self, _axes: &mut Vec<AxisSlice>) {}
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pick<Rest> {
    pub index: usize,
    pub rest: Rest,
}

impl<Rest> Pick<Rest> {
    pub fn new(index: usize, rest: Rest) -> Self {
        Self { index, rest }
    }
}

impl<From, To, Rest> RSlice<S<From>, To> for Pick<Rest>
where
    From: Nat,
    To: Nat,
    Rest: RSlice<From, To>,
{
    fn append_axes(&self, axes: &mut Vec<AxisSlice>) {
        axes.push(AxisSlice::Pick(self.index));
        self.rest.append_axes(axes);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeepRange<Rest> {
    pub lo: usize,
    pub hi: usize,
    pub rest: Rest,
}

impl<Rest> KeepRange<Rest> {
    pub fn inclusive(lo: usize, hi: usize, rest: Rest) -> Self {
        Self { lo, hi, rest }
    }
}

impl<From, To, Rest> RSlice<S<From>, S<To>> for KeepRange<Rest>
where
    From: Nat,
    To: Nat,
    Rest: RSlice<From, To>,
{
    fn append_axes(&self, axes: &mut Vec<AxisSlice>) {
        axes.push(AxisSlice::RangeInclusive {
            lo: self.lo,
            hi: self.hi,
        });
        self.rest.append_axes(axes);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct All<Rest> {
    pub rest: Rest,
}

impl<Rest> All<Rest> {
    pub fn new(rest: Rest) -> Self {
        Self { rest }
    }
}

impl<From, To, Rest> RSlice<S<From>, S<To>> for All<Rest>
where
    From: Nat,
    To: Nat,
    Rest: RSlice<From, To>,
{
    fn append_axes(&self, axes: &mut Vec<AxisSlice>) {
        axes.push(AxisSlice::All);
        self.rest.append_axes(axes);
    }
}

/// Type-directed slice application. Implementations choose a result layout
/// that preserves blocking instead of flattening the source.
pub trait ApplySlice<From, To, Spec>
where
    From: Nat,
    To: Nat,
    Spec: RSlice<From, To>,
{
    type Output;
    type Error;

    fn apply_slice(&self, spec: &Spec) -> Result<Self::Output, Self::Error>;
}

/// A validated structural slice. For a blocked layout, coordinates name whole
/// tiles in the current rectilinear grid. For a leaf they name elements,
/// because its block extent equals its logical shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RectilinearSlicePlan {
    pub axes: Vec<AxisSlice>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlicePlanError {
    RankMismatch {
        expected: usize,
        actual: usize,
    },
    IndexOutOfBounds {
        axis: usize,
        index: usize,
        extent: usize,
    },
    InvalidRange {
        axis: usize,
        lo: usize,
        hi: usize,
        extent: usize,
    },
}

/// Validate a rank-indexed slice in the coordinate system exposed by
/// `RectilinearLayout::rectilinear_shape`.
///
/// That shape is an element grid for leaves and a tile grid for blocked
/// layouts. Structural slicing never cuts through a tile; that is a separate
/// copy/reformat operation.
pub fn plan_rectilinear_slice<From, To, Spec>(
    spec: &Spec,
    rectilinear_shape: &[usize],
) -> Result<RectilinearSlicePlan, SlicePlanError>
where
    From: Nat,
    To: Nat,
    Spec: RSlice<From, To>,
{
    if rectilinear_shape.len() != From::USIZE {
        return Err(SlicePlanError::RankMismatch {
            expected: From::USIZE,
            actual: rectilinear_shape.len(),
        });
    }

    let axes = spec.axes();
    for (axis, (selector, &extent)) in axes.iter().zip(rectilinear_shape).enumerate() {
        match *selector {
            AxisSlice::Pick(index) => {
                if index >= extent {
                    return Err(SlicePlanError::IndexOutOfBounds {
                        axis,
                        index,
                        extent,
                    });
                }
            }
            AxisSlice::RangeInclusive { lo, hi } => {
                if lo > hi || hi >= extent {
                    return Err(SlicePlanError::InvalidRange {
                        axis,
                        lo,
                        hi,
                        extent,
                    });
                }
            }
            AxisSlice::All => {}
        }
    }

    Ok(RectilinearSlicePlan { axes })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axes_of<From, To, Spec>(spec: &Spec) -> Vec<AxisSlice>
    where
        From: Nat,
        To: Nat,
        Spec: RSlice<From, To>,
    {
        spec.axes()
    }

    #[test]
    fn typed_slice_tracks_source_and_result_rank() {
        let slice = Pick::new(7, KeepRange::inclusive(2, 9, All::new(Nil)));
        let axes = axes_of::<R3, R2, _>(&slice);
        assert_eq!(
            axes,
            vec![
                AxisSlice::Pick(7),
                AxisSlice::RangeInclusive { lo: 2, hi: 9 },
                AxisSlice::All,
            ]
        );
    }

    #[test]
    fn typed_slice_is_validated_in_tile_coordinates() {
        let slice = KeepRange::inclusive(1, 3, All::new(Nil));
        let plan = plan_rectilinear_slice::<R2, R2, _>(&slice, &[4, 4]).unwrap();
        assert_eq!(
            plan.axes,
            vec![AxisSlice::RangeInclusive { lo: 1, hi: 3 }, AxisSlice::All,]
        );
    }

    #[test]
    fn tile_coordinate_bounds_need_no_element_arithmetic() {
        let slice = Pick::new(4, All::new(Nil));
        assert_eq!(
            plan_rectilinear_slice::<R2, R1, _>(&slice, &[4, 4]),
            Err(SlicePlanError::IndexOutOfBounds {
                axis: 0,
                index: 4,
                extent: 4,
            })
        );
    }
}
