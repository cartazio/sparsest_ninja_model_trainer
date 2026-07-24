//! Permutation sampling combinators.

use super::{sample_word_range, Action, SplitState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermutationError {
    EmptyPermutation,
    TooLarge,
    WrongPlanLength { expected: usize, actual: usize },
    TargetOutOfRange { source: u32, target: u32, size: u32 },
}

/// Fill a caller-owned Fisher-Yates swap plan.
///
/// Entry `i` stores the target for the implicit source `i`; therefore a size-N
/// permutation needs exactly N-1 words and size one has a valid empty plan.
pub fn fill_permutation_plan<S, W>(
    word: &mut W,
    size: u32,
    targets: &mut [u32],
    mut state: S,
) -> Result<S, PermutationError>
where
    S: SplitState,
    W: Action<S, Output = u64>,
{
    if size == 0 {
        return Err(PermutationError::EmptyPermutation);
    }
    if size > i32::MAX as u32 {
        return Err(PermutationError::TooLarge);
    }
    let expected = size as usize - 1;
    if targets.len() != expected {
        return Err(PermutationError::WrongPlanLength {
            expected,
            actual: targets.len(),
        });
    }
    for (source, target) in targets.iter_mut().enumerate() {
        let (sample, residual) =
            sample_word_range(word, state, (source as u64, u64::from(size - 1)));
        *target = sample as u32;
        state = residual;
    }
    Ok(state)
}

/// Apply a validated plan without allocating. Validation completes before the
/// first swap, so an invalid plan cannot leave a partially permuted slice.
pub fn apply_permutation_plan<T>(
    values: &mut [T],
    targets: &[u32],
) -> Result<(), PermutationError> {
    let size = u32::try_from(values.len()).map_err(|_| PermutationError::TooLarge)?;
    if size == 0 {
        return Err(PermutationError::EmptyPermutation);
    }
    if size > i32::MAX as u32 {
        return Err(PermutationError::TooLarge);
    }
    let expected = values.len() - 1;
    if targets.len() != expected {
        return Err(PermutationError::WrongPlanLength {
            expected,
            actual: targets.len(),
        });
    }
    for (source, &target) in targets.iter().enumerate() {
        if target < source as u32 || target >= size {
            return Err(PermutationError::TargetOutOfRange {
                source: source as u32,
                target,
                size,
            });
        }
    }
    for (source, &target) in targets.iter().enumerate() {
        values.swap(source, target as usize);
    }
    Ok(())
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
    fn size_one_uses_a_valid_empty_plan() {
        let mut word = FnAction(|state| (0, state));
        assert!(fill_permutation_plan(&mut word, 1, &mut [], State(1)).is_ok());
        let mut singleton = ["only"];
        assert_eq!(apply_permutation_plan(&mut singleton, &[]), Ok(()));
        assert_eq!(singleton, ["only"]);
    }

    #[test]
    fn invalid_plan_does_not_partially_mutate_values() {
        let mut values = [0, 1, 2, 3];
        let error = apply_permutation_plan(&mut values, &[3, 0, 3]);
        assert_eq!(
            error,
            Err(PermutationError::TargetOutOfRange {
                source: 1,
                target: 0,
                size: 4,
            })
        );
        assert_eq!(values, [0, 1, 2, 3]);
    }

    #[test]
    fn valid_plan_is_applied_in_source_order() {
        let mut values = [0, 1, 2, 3];
        apply_permutation_plan(&mut values, &[2, 3, 3]).unwrap();
        assert_eq!(values, [2, 3, 1, 0]);
    }
}
