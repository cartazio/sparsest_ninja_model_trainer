//! Structural elimination of [`RSlice`](crate::slice::RSlice) proofs.
//!
//! An `RSlice<From, To>` value *is* a derivation that a selection takes rank
//! `From` to rank `To`. [`crate::slice::plan_rectilinear_slice`] flattens that
//! derivation into a `Vec<AxisSlice>` and then re-checks the rank it already
//! proves. This module consumes the derivation in its own shape instead: one
//! case per constructor, recursing on `Rest`, so the result type is *derived
//! from the proof* rather than picked by an implementation that has already
//! lost the indices.
//!
//! # The judgment
//!
//! ```text
//!   ------------------------- Nil
//!    Nil : RSlice Z Z
//!
//!    rest : RSlice n m
//!   -------------------------------- Pick   (consumes an axis, yields none)
//!    Pick i rest : RSlice (S n) m
//!
//!    rest : RSlice n m
//!   ------------------------------------ All / KeepRange   (axis survives)
//!    All rest : RSlice (S n) (S m)
//! ```
//!
//! `Pick` drops a rank; `All` and `KeepRange` preserve one. Composition of
//! selections is composition of derivations, and the rank arithmetic is the
//! Peano addition implicit in the recursion.
//!
//! # Why an eliminator rather than a list
//!
//! With the flattened list, `apply` must ask "how many axes did you keep?" at
//! runtime, and the answer is already in the type. With the eliminator, a
//! selector that picks two axes from a rank-3 layout produces a rank-1 result
//! *by construction*: there is no code path that could produce anything else,
//! and no error case for a rank mismatch, because `From` is unified with the
//! layout's rank at the call site.
//!
//! What remains fallible is genuinely dynamic: an index or range outside the
//! layout's extent. That is [`SliceBoundsError`], and it carries the axis.

use crate::slice::{All, KeepRange, Nat, Nil, Pick, RSlice, S, Z};

/// A coordinate outside the sliced layout's extent on some axis.
///
/// Rank errors are absent by construction; only bounds can fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceBoundsError {
    /// `Pick(index)` on an axis of size `extent`.
    PickOutOfBounds {
        axis: usize,
        index: usize,
        extent: usize,
    },
    /// `KeepRange { lo, hi }` empty, inverted, or past `extent`.
    RangeOutOfBounds {
        axis: usize,
        lo: usize,
        hi: usize,
        extent: usize,
    },
}

/// The result of eliminating one axis of a derivation.
///
/// `Pick` contributes a coordinate and no extent; `All` and `KeepRange`
/// contribute an offset and an extent that survive into the result rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisOutcome {
    /// Axis consumed: this fixed coordinate, no output axis.
    Fixed(usize),
    /// Axis kept: output axis starts at `offset` and has `extent` elements.
    Kept { offset: usize, extent: usize },
}

/// Structural interpretation of a slice derivation.
///
/// Implemented once per constructor. The `From`/`To` indices come from the
/// `RSlice` impl, so a caller cannot apply a rank-3 selector to a rank-2
/// layout: the types do not unify.
///
/// `eliminate` walks the derivation against the layout's extents, producing
/// one [`AxisOutcome`] per input axis in axis order. Callers that need a
/// result *layout* consume the outcomes; callers that need only the fixed
/// coordinates (a row projection, say) read the `Fixed` entries and ignore
/// the rest.
pub trait ElimSlice<From: Nat, To: Nat> {
    /// Interpret this derivation against `extents`, one per input axis.
    ///
    /// `extents.len() == From::USIZE` holds by construction at every call
    /// site where `From` is the layout's rank; the debug assertion documents
    /// that rather than defending against it.
    fn eliminate(
        &self,
        extents: &[usize],
        out: &mut Vec<AxisOutcome>,
    ) -> Result<(), SliceBoundsError>;

    /// Convenience: eliminate into a fresh vector.
    fn outcomes(&self, extents: &[usize]) -> Result<Vec<AxisOutcome>, SliceBoundsError> {
        debug_assert_eq!(
            extents.len(),
            From::USIZE,
            "extent count is the layout's rank; unification guarantees this",
        );
        let mut out = Vec::with_capacity(From::USIZE);
        self.eliminate(extents, &mut out)?;
        debug_assert_eq!(out.len(), From::USIZE);
        debug_assert_eq!(
            out.iter().filter(|o| matches!(o, AxisOutcome::Kept { .. })).count(),
            To::USIZE,
            "kept-axis count is the output rank the derivation proves",
        );
        Ok(out)
    }
}

// ---- one case per constructor ------------------------------------------

impl ElimSlice<Z, Z> for Nil {
    fn eliminate(
        &self,
        _extents: &[usize],
        _out: &mut Vec<AxisOutcome>,
    ) -> Result<(), SliceBoundsError> {
        Ok(())
    }
}

impl<From, To, Rest> ElimSlice<S<From>, To> for Pick<Rest>
where
    From: Nat,
    To: Nat,
    Rest: ElimSlice<From, To> + RSlice<From, To>,
{
    fn eliminate(
        &self,
        extents: &[usize],
        out: &mut Vec<AxisOutcome>,
    ) -> Result<(), SliceBoundsError> {
        let axis = out.len();
        let extent = extents[0];
        if self.index >= extent {
            return Err(SliceBoundsError::PickOutOfBounds {
                axis,
                index: self.index,
                extent,
            });
        }
        out.push(AxisOutcome::Fixed(self.index));
        self.rest.eliminate(&extents[1..], out)
    }
}

impl<From, To, Rest> ElimSlice<S<From>, S<To>> for All<Rest>
where
    From: Nat,
    To: Nat,
    Rest: ElimSlice<From, To> + RSlice<From, To>,
{
    fn eliminate(
        &self,
        extents: &[usize],
        out: &mut Vec<AxisOutcome>,
    ) -> Result<(), SliceBoundsError> {
        out.push(AxisOutcome::Kept {
            offset: 0,
            extent: extents[0],
        });
        self.rest.eliminate(&extents[1..], out)
    }
}

impl<From, To, Rest> ElimSlice<S<From>, S<To>> for KeepRange<Rest>
where
    From: Nat,
    To: Nat,
    Rest: ElimSlice<From, To> + RSlice<From, To>,
{
    fn eliminate(
        &self,
        extents: &[usize],
        out: &mut Vec<AxisOutcome>,
    ) -> Result<(), SliceBoundsError> {
        let axis = out.len();
        let extent = extents[0];
        // Inclusive bounds, per `KeepRange::inclusive`.
        if self.lo > self.hi || self.hi >= extent {
            return Err(SliceBoundsError::RangeOutOfBounds {
                axis,
                lo: self.lo,
                hi: self.hi,
                extent,
            });
        }
        out.push(AxisOutcome::Kept {
            offset: self.lo,
            extent: self.hi - self.lo + 1,
        });
        self.rest.eliminate(&extents[1..], out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slice::{R1, R2, R3};

    /// `Pick` drops a rank; the count of kept axes is the output rank.
    #[test]
    fn pick_drops_rank() {
        // rank 2 -> rank 1: pick row 3, keep all columns
        let spec = Pick::new(3, All::new(Nil));
        let outcomes = ElimSlice::<R2, R1>::outcomes(&spec, &[8, 5]).unwrap();
        assert_eq!(
            outcomes,
            vec![
                AxisOutcome::Fixed(3),
                AxisOutcome::Kept { offset: 0, extent: 5 },
            ]
        );
    }

    /// Two picks from rank 3 leave rank 1.
    #[test]
    fn two_picks_from_rank_three() {
        let spec = Pick::new(1, Pick::new(2, All::new(Nil)));
        let outcomes = ElimSlice::<R3, R1>::outcomes(&spec, &[4, 4, 9]).unwrap();
        assert_eq!(
            outcomes.iter().filter(|o| matches!(o, AxisOutcome::Kept { .. })).count(),
            1
        );
    }

    /// `KeepRange` is inclusive and preserves rank.
    #[test]
    fn keep_range_is_inclusive_and_rank_preserving() {
        let spec = KeepRange::inclusive(2, 5, All::new(Nil));
        let outcomes = ElimSlice::<R2, R2>::outcomes(&spec, &[10, 3]).unwrap();
        assert_eq!(
            outcomes[0],
            AxisOutcome::Kept { offset: 2, extent: 4 }
        );
    }

    /// Bounds are the only failure mode; the axis is reported.
    #[test]
    fn out_of_bounds_names_the_axis() {
        let spec = Pick::new(9, All::new(Nil));
        let err = ElimSlice::<R2, R1>::outcomes(&spec, &[8, 5]).unwrap_err();
        assert_eq!(
            err,
            SliceBoundsError::PickOutOfBounds { axis: 0, index: 9, extent: 8 }
        );

        let spec = KeepRange::inclusive(3, 20, All::new(Nil));
        let err = ElimSlice::<R2, R2>::outcomes(&spec, &[10, 4]).unwrap_err();
        assert_eq!(
            err,
            SliceBoundsError::RangeOutOfBounds { axis: 0, lo: 3, hi: 20, extent: 10 }
        );
    }

    /// The derivation and the flattened list agree on selectors; the
    /// eliminator additionally reports extents, which the list cannot.
    #[test]
    fn eliminator_agrees_with_flattened_axes() {
        use crate::slice::AxisSlice;
        let spec = Pick::new(1, KeepRange::inclusive(0, 2, Nil));
        let axes = RSlice::<R2, R1>::axes(&spec);
        assert_eq!(
            axes,
            vec![AxisSlice::Pick(1), AxisSlice::RangeInclusive { lo: 0, hi: 2 }]
        );
        let outcomes = ElimSlice::<R2, R1>::outcomes(&spec, &[4, 7]).unwrap();
        assert_eq!(outcomes[0], AxisOutcome::Fixed(1));
        assert_eq!(outcomes[1], AxisOutcome::Kept { offset: 0, extent: 3 });
    }
}
