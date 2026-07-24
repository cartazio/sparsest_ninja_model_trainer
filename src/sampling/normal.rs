//! Normal-distribution sampling combinators.

use super::{Action, SplitState};

/// Orange's one-output Marsaglia polar recipe.
///
/// This intentionally mirrors the source topology, including split boundaries
/// introduced by its monadic pure bindings. It returns one variate and does not
/// cache the second.
pub fn unit_normal_polar<S, U, B>(unit: &mut U, sign: &mut B, mut state: S) -> (f64, S)
where
    S: SplitState,
    U: Action<S, Output = f64>,
    B: Action<S, Output = bool>,
{
    loop {
        let (x_state, continuation) = state.split();
        let (x, _) = unit.run(x_state);
        state = continuation;

        let (y_state, continuation) = state.split();
        let (y, _) = unit.run(y_state);
        state = continuation;

        // `sqrtSumSq <- return ...` and `straightSum <- return ...` are real
        // bind boundaries under Orange's carrier, despite drawing no entropy.
        let (_, continuation) = state.split();
        let radius = x.hypot(y);
        state = continuation;
        let (_, continuation) = state.split();
        let squared = x * x + y * y;
        state = continuation;

        if squared >= 1.0 || squared == 0.0 {
            continue;
        }

        let (sign_state, continuation) = state.split();
        let (positive, _) = sign.run(sign_state);
        state = continuation;

        // `signed <- return ...` is the final pure bind in the Orange source.
        let (_, continuation) = state.split();
        let signed = if positive { 1.0 } else { -1.0 };
        return (
            signed * x * (-2.0 * squared.ln()).sqrt() / radius,
            continuation,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::FnAction;

    #[derive(Clone, Copy)]
    struct State(u64);

    impl SplitState for State {
        fn split(self) -> (Self, Self) {
            (State(self.0 * 2), State(self.0 * 2 + 1))
        }
    }

    #[test]
    fn polar_recipe_rejects_outside_unit_disk() {
        let values = [0.9, 0.9, 0.25, 0.5];
        let mut index = 0;
        let mut unit = FnAction(|state| {
            let value = values[index];
            index += 1;
            (value, state)
        });
        let mut sign = FnAction(|state| (true, state));
        let (sample, _) = unit_normal_polar(&mut unit, &mut sign, State(1));
        assert!(sample.is_finite() && sample > 0.0);
        assert_eq!(index, 4);
    }
}
