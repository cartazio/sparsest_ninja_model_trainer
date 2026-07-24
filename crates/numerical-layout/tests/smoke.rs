use layout_golf::*;

#[test]
fn copy_dense_order() {
    let src = Array::from_vec(Dense::<2>::left_inner([2, 3]), vec![0, 1, 2, 3, 4, 5]);
    let dst = copy_layout(&src, Dense::<2>::right_inner([2, 3]), -1);
    assert_eq!(dst.at([0, 0]), Some(&0));
    assert_eq!(dst.at([1, 0]), Some(&1));
    assert_eq!(dst.at([0, 1]), Some(&2));
}
