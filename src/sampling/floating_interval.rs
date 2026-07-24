//! Floating-interval sampling combinators.

use super::{Action, SplitState};

/// Orange's fast/sloppy dyadic sampler for `[0, 1)`.
///
/// The high 52 bits form a binary64 significand and the low source bit toggles
/// the low bit after subtraction, retaining one otherwise-discarded bit.
pub fn sample_unit_double_sloppy<S, W>(word: &mut W, state: S) -> (f64, S)
where
    S: SplitState,
    W: Action<S, Output = u64>,
{
    let (draw_state, continuation_state) = state.split();
    let (word, _) = word.run(draw_state);
    let cooked = f64::from_bits((0x3ffu64 << 52) | (word >> 12)) - 1.0;
    let value = f64::from_bits(cooked.to_bits() ^ (word & 1));
    (value, continuation_state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::FnAction;

    #[derive(Clone, Copy)]
    struct State;

    impl SplitState for State {
        fn split(self) -> (Self, Self) {
            (State, State)
        }
    }

    #[test]
    fn sloppy_samples_stay_in_half_open_unit_interval() {
        for source in [0, 1, u64::MAX, 0xabc_def0_1234_5678] {
            let mut word = FnAction(|state| (source, state));
            let (value, _) = sample_unit_double_sloppy(&mut word, State);
            assert!(value >= 0.0 && value < 1.0, "value={value}");
        }
    }
}
