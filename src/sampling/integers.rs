//! Integer sampling combinators and shared bounded-word policy.

use super::{Action, SplitState};

/// Draw uniformly from `[0, bound)` using words supplied by one sequential stream.
///
/// Rejection may consume more than one word. The selected sampling operation is
/// therefore part of any bit-exact replay protocol, independently of the engine.
pub(super) fn uniform_below_from(bound: u64, mut next_word: impl FnMut() -> u64) -> u64 {
    assert!(bound > 0, "a random bound must be positive");
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let word = next_word();
        if word >= threshold {
            return word % bound;
        }
    }
}

/// Sample the closed interval `[min(lo, hi), max(lo, hi)]`.
///
/// As in Orange, a singleton interval is pure and consumes no random action.
pub fn sample_word_range<S, W>(word: &mut W, state: S, (lo, hi): (u64, u64)) -> (u64, S)
where
    S: SplitState,
    W: Action<S, Output = u64>,
{
    if lo == hi {
        return (lo, state);
    }
    let real_lo = lo.min(hi);
    let difference = lo.max(hi) - real_lo;

    // The outer Orange bind gives the sub-sampler the left child and returns
    // the untouched continuation branch, discarding the sub-sampler residual.
    let (sample_state, continuation_state) = state.split();
    let (offset, _) = sample_word_range_zero_to(word, sample_state, difference);
    (real_lo + offset, continuation_state)
}

/// Sample the closed interval `[0, upper]` with unbiased rejection sampling.
pub fn sample_word_range_zero_to<S, W>(word: &mut W, mut state: S, upper: u64) -> (u64, S)
where
    S: SplitState,
    W: Action<S, Output = u64>,
{
    let width = upper.wrapping_add(1);
    if width == 0 {
        return word.run(state);
    }
    if width.is_power_of_two() {
        let (draw_state, continuation_state) = state.split();
        let (draw, _) = word.run(draw_state);
        return (draw % width, continuation_state);
    }

    let mask_width = u64::BITS - upper.leading_zeros();
    loop {
        // `awd <- adjustSampleValue` is itself a split boundary in Orange.
        let (adjust_state, continuation_state) = state.split();
        let adjusted = if mask_width == 64 {
            let (draw, _) = word.run(adjust_state);
            draw
        } else {
            // `wd <- mwd` inside adjustSampleValue adds the nested split.
            let (draw_state, _) = adjust_state.split();
            let (draw, _) = word.run(draw_state);
            draw % (1u64 << mask_width)
        };
        if adjusted <= upper {
            return (adjusted, continuation_state);
        }
        state = continuation_state;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::FnAction;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct BinaryState(u64);

    impl SplitState for BinaryState {
        fn split(self) -> (Self, Self) {
            (BinaryState(self.0 * 2), BinaryState(self.0 * 2 + 1))
        }
    }

    #[test]
    fn singleton_interval_is_pure() {
        let mut draws = 0;
        let mut word = FnAction(|state| {
            draws += 1;
            (99, state)
        });
        let result = sample_word_range(&mut word, BinaryState(1), (17, 17));
        assert_eq!(result, (17, BinaryState(1)));
        assert_eq!(draws, 0);
    }

    #[test]
    fn reversed_bounds_are_supported() {
        let mut word = FnAction(|state| (3, state));
        let (value, residual) = sample_word_range(&mut word, BinaryState(1), (20, 10));
        assert_eq!(value, 13);
        assert_eq!(residual, BinaryState(3));
    }

    #[test]
    fn rejection_retries_on_continuation_branch() {
        let mut calls = 0;
        let mut word = FnAction(|state| {
            calls += 1;
            (if calls == 1 { 7 } else { 2 }, state)
        });
        let (value, residual) = sample_word_range_zero_to(&mut word, BinaryState(1), 5);
        assert_eq!(value, 2);
        assert_eq!(calls, 2);
        assert_eq!(residual, BinaryState(7));
    }

    #[test]
    fn sequential_bounded_draw_rejects_low_words() {
        let mut words = [0, 2].into_iter();
        assert_eq!(uniform_below_from(3, || words.next().unwrap()), 2);
        assert_eq!(words.next(), None);
    }
}
