//! Static distribution combinators derived from Carter Schonwald's `orange` package.
//!
//! The important object is not a kitchen-sink RNG trait. An [`Action`] consumes a
//! state by value, and [`SplitState`] makes Orange's branch/discard topology
//! explicit. Concrete engines may opt in only when they have a defined split.

mod action;
mod floating_interval;
mod integers;
mod normal;
mod permutation;

pub use action::{Action, AndThenSplit, FnAction, Map, Pure, SplitState, ZipSplit};
pub use floating_interval::sample_unit_double_sloppy;
pub use integers::{sample_word_range, sample_word_range_zero_to};
pub use normal::unit_normal_polar;
pub use permutation::{apply_permutation_plan, fill_permutation_plan, PermutationError};
