//! Zero-box sampling action algebra corresponding to Orange's `Random` carrier.

/// State with a meaningful, engine-defined split operation.
///
/// This deliberately has no blanket implementation for NightRoad's LXM engine:
/// advancing, hashing, and algebraic jumping are different scientific contracts.
pub trait SplitState: Sized {
    fn split(self) -> (Self, Self);
}

/// A statically dispatched state transition.
pub trait Action<S> {
    type Output;

    fn run(&mut self, state: S) -> (Self::Output, S);
}

#[derive(Clone, Debug)]
pub struct Pure<T>(pub T);

impl<S, T: Clone> Action<S> for Pure<T> {
    type Output = T;

    fn run(&mut self, state: S) -> (T, S) {
        (self.0.clone(), state)
    }
}

pub struct FnAction<F>(pub F);

impl<S, T, F> Action<S> for FnAction<F>
where
    F: FnMut(S) -> (T, S),
{
    type Output = T;

    fn run(&mut self, state: S) -> (T, S) {
        (self.0)(state)
    }
}

pub struct Map<A, F> {
    action: A,
    map: F,
}

impl<A, F> Map<A, F> {
    pub fn new(action: A, map: F) -> Self {
        Self { action, map }
    }
}

impl<S, A, F, U> Action<S> for Map<A, F>
where
    A: Action<S>,
    F: FnMut(A::Output) -> U,
{
    type Output = U;

    fn run(&mut self, state: S) -> (U, S) {
        let (value, state) = self.action.run(state);
        ((self.map)(value), state)
    }
}

/// Orange Applicative topology: both arms receive siblings; the left residual
/// is discarded and the right residual becomes the result state.
pub struct ZipSplit<A, B> {
    left: A,
    right: B,
}

impl<A, B> ZipSplit<A, B> {
    pub fn new(left: A, right: B) -> Self {
        Self { left, right }
    }
}

impl<S, A, B> Action<S> for ZipSplit<A, B>
where
    S: SplitState,
    A: Action<S>,
    B: Action<S>,
{
    type Output = (A::Output, B::Output);

    fn run(&mut self, state: S) -> (Self::Output, S) {
        let (left_state, right_state) = state.split();
        let (left, _) = self.left.run(left_state);
        let (right, residual) = self.right.run(right_state);
        ((left, right), residual)
    }
}

/// Orange bind topology: the source receives the left child; its residual is
/// discarded; the value-dependent continuation receives the right child.
pub struct AndThenSplit<A, F> {
    action: A,
    next: F,
}

impl<A, F> AndThenSplit<A, F> {
    pub fn new(action: A, next: F) -> Self {
        Self { action, next }
    }
}

impl<S, A, B, F> Action<S> for AndThenSplit<A, F>
where
    S: SplitState,
    A: Action<S>,
    B: Action<S>,
    F: FnMut(A::Output) -> B,
{
    type Output = B::Output;

    fn run(&mut self, state: S) -> (Self::Output, S) {
        let (source_state, continuation_state) = state.split();
        let (value, _) = self.action.run(source_state);
        (self.next)(value).run(continuation_state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Path(String);

    impl SplitState for Path {
        fn split(self) -> (Self, Self) {
            (Path(format!("{}L", self.0)), Path(format!("{}R", self.0)))
        }
    }

    fn observe() -> FnAction<impl FnMut(Path) -> (String, Path)> {
        FnAction(|state: Path| {
            let observed = state.0.clone();
            (observed, Path(format!("{}!", state.0)))
        })
    }

    #[test]
    fn zip_uses_siblings_and_keeps_only_the_right_residual() {
        let mut action = ZipSplit::new(observe(), observe());
        let (observed, residual) = action.run(Path(String::new()));
        assert_eq!(observed, ("L".to_string(), "R".to_string()));
        assert_eq!(residual, Path("R!".to_string()));
    }

    #[test]
    fn and_then_discards_source_residual_and_continues_on_right_child() {
        let mut action = AndThenSplit::new(observe(), |source_path: String| {
            Map::new(observe(), move |continuation_path| {
                (source_path.clone(), continuation_path)
            })
        });
        let (observed, residual) = action.run(Path(String::new()));
        assert_eq!(observed, ("L".to_string(), "R".to_string()));
        assert_eq!(residual, Path("R!".to_string()));
    }

    #[test]
    fn map_does_not_introduce_a_split() {
        let mut action = Map::new(observe(), |path| format!("seen:{path}"));
        let (observed, residual) = action.run(Path("root".to_string()));
        assert_eq!(observed, "seen:root");
        assert_eq!(residual, Path("root!".to_string()));
    }
}
