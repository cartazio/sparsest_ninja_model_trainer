//! Format-agnostic leapfrog join.
//!
//! Intersecting two sorted supports does not require knowing either format.
//! It requires one operation: given a key, position at the least manifest
//! index `>= k`. That is [`Layout::seek_ge_from`], which every layout has, so
//! the join works for any pair of rank-1 layouts — dense against sparse,
//! sparse against sparse, a projected CSR row against a projected CSC
//! column, without a special case for either side.
//!
//! # The move
//!
//! Two cursors. Whichever is *trailing* seeks up to the leading key. If it
//! lands on that key, both agree and the pair is emitted. If it overshoots,
//! it becomes the leader and the other side seeks. Repeat until either side
//! runs out.
//!
//! ```text
//!   a: 2  5  9 40
//!   b:    5 20 40
//!
//!   a@2 b@5   a trails -> a.seek(>=5) -> a@5   match, emit 5
//!   a@9 b@20  a trails -> a.seek(>=20) -> a@40
//!   a@40 b@20 b trails -> b.seek(>=40) -> b@40 match, emit 40
//! ```
//!
//! The work is proportional to the number of seeks, not to the length of
//! either side. On a 7-nonzero row against a 21504-column dense operand,
//! that is 7 seeks rather than 21504 steps — which is why the join, and not
//! iteration, is the right shape for this regime.
//!
//! # Hints
//!
//! `seek_ge_from` takes an address hint. A cursor's own previous address is
//! the correct hint: the next seek target is `>=` the current key, so a
//! layout that can search forward from a known position does so instead of
//! searching from the start. Sparse layouts turn `O(log n)` into `O(1)`
//! amortised over a scan; dense layouts ignore it. Passing the hint is what
//! makes the join linear rather than log-linear, and it costs nothing to do.

use crate::{Layout, LayoutArray};
use std::cmp::Ordering;

/// Dot product of two rank-1 arrays over their shared coordinates.
///
/// Two cursors. Whichever trails seeks up to the leader; when both agree,
/// multiply and step. The work is proportional to the number of seeks, not to
/// the length of either side.
///
/// Neither array's format is inspected. The whole thing is `seek_ge_from`,
/// `next_addr`, `to_index`, `compare_index`, and each array reading itself by
/// its own address.
///
/// ```
/// # use numerical_layout::{leapfrog_dot, Array, Csr, ProjectArray};
/// let a = Csr::new(1, 16, vec![0, 4], vec![0, 2, 5, 7]).unwrap();
/// let b = Csr::new(1, 16, vec![0, 4], vec![2, 3, 5, 9]).unwrap();
/// let wa = Array::<Csr, f32, 2>::from_vec(a, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let wb = Array::<Csr, f32, 2>::from_vec(b, vec![10.0, 20.0, 30.0, 40.0]).unwrap();
/// let (ra, rb) = (wa.project(0).unwrap(), wb.project(0).unwrap());
/// // shared columns are 2 and 5
/// assert_eq!(leapfrog_dot(&ra, &rb), 2.0 * 10.0 + 3.0 * 30.0);
/// ```
/// Panic text for a layout/array contradiction.
///
/// Not a recoverable condition and not a data problem: two code paths that
/// must agree have disagreed, so the layout, the array, or whatever last
/// rebuilt them is wrong. Anything computed after this point is garbage.
const BROKEN: &str = "\
BROKEN INVARIANT in leapfrog_dot: a layout reported a coordinate live and \
handed back its address; the array over that same layout then had no value \
there. These cannot both hold. Do not trust this result or any result \
computed alongside it. Fix the producer.";

pub fn leapfrog_dot<A, B>(a: &A, b: &B) -> f32
where
    A: LayoutArray<1, Elem = f32>,
    B: LayoutArray<1, Elem = f32>,
{
    let (la, lb) = (a.layout(), b.layout());
    let mut at_a = la.seek_ge_from([0], None);
    let mut at_b = lb.seek_ge_from([0], None);
    let mut acc = 0.0f32;

    while let (Some((ia, aa)), Some((ib, ab))) = (&at_a, &at_b) {
        match la.compare_index(ia, ib) {
            Ordering::Equal => {
                // INVARIANT VIOLATION. The layout was just asked for a live
                // coordinate and answered with this address. The array backed
                // by that same layout then failed to produce a value for it.
                // Those two statements cannot both be true. Something upstream
                // is broken and every number computed since is suspect.
                let va = a.at(aa).expect(BROKEN);
                let vb = b.at(ab).expect(BROKEN);
                acc += va * vb;
                at_a = la.next_addr(aa).map(|next| (la.to_index(&next), next));
            }
            Ordering::Less => {
                at_a = la.seek_ge_from(*ib, Some(aa));
            }
            Ordering::Greater => {
                at_b = lb.seek_ge_from(*ia, Some(ab));
            }
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dense, Sparse1d, View};

    fn row(coords: &'static [u32], vals: &'static [f32]) -> View<'static, Sparse1d<'static>, f32, 1> {
        View::new(Sparse1d::new(64, 0, coords), vals)
    }

    #[test]
    fn shared_coordinates_contribute() {
        static A: [u32; 4] = [0, 2, 5, 7];
        static B: [u32; 4] = [2, 3, 5, 9];
        static VA: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        static VB: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
        // shared: 2 -> 2*10, 5 -> 3*30
        assert_eq!(leapfrog_dot(&row(&A, &VA), &row(&B, &VB)), 20.0 + 90.0);
    }

    #[test]
    fn disjoint_supports_are_zero() {
        static A: [u32; 3] = [1, 3, 5];
        static B: [u32; 3] = [2, 4, 6];
        static V: [f32; 3] = [1.0, 1.0, 1.0];
        assert_eq!(leapfrog_dot(&row(&A, &V), &row(&B, &V)), 0.0);
    }

    #[test]
    fn identical_supports_are_the_full_dot() {
        static A: [u32; 3] = [4, 8, 15];
        static V: [f32; 3] = [2.0, 3.0, 4.0];
        assert_eq!(leapfrog_dot(&row(&A, &V), &row(&A, &V)), 4.0 + 9.0 + 16.0);
    }

    #[test]
    fn empty_side_is_zero() {
        static A: [u32; 2] = [1, 2];
        static VA: [f32; 2] = [5.0, 6.0];
        static E: [u32; 0] = [];
        static VE: [f32; 0] = [];
        assert_eq!(leapfrog_dot(&row(&A, &VA), &row(&E, &VE)), 0.0);
    }

    #[test]
    fn sparse_against_dense_needs_no_special_case() {
        // A dense side is manifest everywhere, so the result is the sparse
        // side's values against the dense values at those coordinates —
        // reached in nnz seeks, not extent steps.
        static A: [u32; 3] = [1, 3, 5];
        static VA: [f32; 3] = [2.0, 3.0, 4.0];
        static VD: [f32; 8] = [0.0, 10.0, 0.0, 100.0, 0.0, 1000.0, 0.0, 0.0];
        let sparse = row(&A, &VA);
        let dense = View::new(Dense::row([8usize]), &VD[..]);
        assert_eq!(leapfrog_dot(&sparse, &dense), 20.0 + 300.0 + 4000.0);
    }

    #[test]
    fn leading_side_alternates() {
        // a leads, then b leads, then a again
        static A: [u32; 3] = [1, 50, 51];
        static B: [u32; 3] = [40, 50, 60];
        static VA: [f32; 3] = [1.0, 2.0, 3.0];
        static VB: [f32; 3] = [1.0, 5.0, 1.0];
        assert_eq!(leapfrog_dot(&row(&A, &VA), &row(&B, &VB)), 10.0);
    }
}
