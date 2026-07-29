use crate::static_paged_qkv::{CompiledLine, PanelFormat, StaticPagedQkv};
use crate::streaming_sink_attention::{
    attends, indexed_key_blocks, rectangle_fully_attended, OuterTraversal, StreamingSinkLayout,
};
use numerical_layout::{
    AllocateLayout, AllocatedFormat, Array, CompiledAffineRun, Dense, Layout, Nest, Padded, Tiled,
};
use rayon::prelude::*;

type ScoreTiles = Nest<Dense<2>, Tiled<Dense<2>, 2>, 2>;
type ScorePage = Padded<ScoreTiles, 2>;
type ScoreFormat = AllocatedFormat<ScorePage, f32, 2>;
type ScoreArray = Array<ScoreFormat>;

#[inline]
fn axpy(scale: f32, input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            return axpy_avx2_fma(scale, input, output);
        }
    }
    for (input, output) in input.iter().zip(output) {
        *output += scale * input;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2_fma(scale_scalar: f32, input: &[f32], output: &mut [f32]) {
    use std::arch::x86_64::*;
    let scale = _mm256_set1_ps(scale_scalar);
    let mut lane = 0;
    while lane + 8 <= input.len() {
        let x = _mm256_loadu_ps(input.as_ptr().add(lane));
        let y = _mm256_loadu_ps(output.as_ptr().add(lane));
        _mm256_storeu_ps(output.as_mut_ptr().add(lane), _mm256_fmadd_ps(scale, x, y));
        lane += 8;
    }
    for lane in lane..input.len() {
        output[lane] += scale_scalar * input[lane];
    }
}

fn axpy_line(
    scale: f32,
    format: &PanelFormat,
    line: &CompiledLine,
    start: usize,
    end: usize,
    output: &mut [f32],
) {
    assert_eq!(end - start, output.len());
    if let Some(values) = line.contiguous_values(format) {
        axpy(scale, &values[start..end], output);
    } else {
        line.visit_values(format, start, end, |step, value| {
            output[step - start] += scale * value;
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn line_qk_avx2_mr6_nr16<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    query_tokens: [Option<usize>; 6],
    head: usize,
    page: usize,
    k_run_index: usize,
    source: usize,
    scale_scalar: f32,
    scores: *mut f32,
    score_stride: usize,
) {
    use std::arch::x86_64::*;

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c40 = _mm256_setzero_ps();
    let mut c41 = _mm256_setzero_ps();
    let mut c50 = _mm256_setzero_ps();
    let mut c51 = _mm256_setzero_ps();
    let fallback = query_tokens[0].expect("a 6x16 query panel has at least one logical row");
    let q0 = qkv.q_line(head, query_tokens[0].unwrap_or(fallback));
    let q1 = qkv.q_line(head, query_tokens[1].unwrap_or(fallback));
    let q2 = qkv.q_line(head, query_tokens[2].unwrap_or(fallback));
    let q3 = qkv.q_line(head, query_tokens[3].unwrap_or(fallback));
    let q4 = qkv.q_line(head, query_tokens[4].unwrap_or(fallback));
    let q5 = qkv.q_line(head, query_tokens[5].unwrap_or(fallback));
    for q_run_index in 0..q0.1.run_count() {
        let qr0 = q0.1.run_view(q0.0, q_run_index).unwrap();
        let qr1 = q1.1.run_view(q1.0, q_run_index).unwrap();
        let qr2 = q2.1.run_view(q2.0, q_run_index).unwrap();
        let qr3 = q3.1.run_view(q3.0, q_run_index).unwrap();
        let qr4 = q4.1.run_view(q4.0, q_run_index).unwrap();
        let qr5 = q5.1.run_view(q5.0, q_run_index).unwrap();
        for step in 0..qr0.len {
            let lane = qr0.logical_start + step;
            let (k_format, k_line) = qkv.k_line(head, page, lane);
            let kr = k_line.run_view(k_format, k_run_index).unwrap();
            let k = kr
                .contiguous()
                .expect("6x16 dispatch checked the K run")
                .as_ptr()
                .add(source - kr.logical_start);
            let k0 = _mm256_loadu_ps(k);
            let k1 = _mm256_loadu_ps(k.add(8));
            let q0 = _mm256_set1_ps(if query_tokens[0].is_some() {
                qr0.values.get(step)
            } else {
                0.0
            });
            c00 = _mm256_fmadd_ps(q0, k0, c00);
            c01 = _mm256_fmadd_ps(q0, k1, c01);
            let q1 = _mm256_set1_ps(if query_tokens[1].is_some() {
                qr1.values.get(step)
            } else {
                0.0
            });
            c10 = _mm256_fmadd_ps(q1, k0, c10);
            c11 = _mm256_fmadd_ps(q1, k1, c11);
            let q2 = _mm256_set1_ps(if query_tokens[2].is_some() {
                qr2.values.get(step)
            } else {
                0.0
            });
            c20 = _mm256_fmadd_ps(q2, k0, c20);
            c21 = _mm256_fmadd_ps(q2, k1, c21);
            let q3 = _mm256_set1_ps(if query_tokens[3].is_some() {
                qr3.values.get(step)
            } else {
                0.0
            });
            c30 = _mm256_fmadd_ps(q3, k0, c30);
            c31 = _mm256_fmadd_ps(q3, k1, c31);
            let q4 = _mm256_set1_ps(if query_tokens[4].is_some() {
                qr4.values.get(step)
            } else {
                0.0
            });
            c40 = _mm256_fmadd_ps(q4, k0, c40);
            c41 = _mm256_fmadd_ps(q4, k1, c41);
            let q5 = _mm256_set1_ps(if query_tokens[5].is_some() {
                qr5.values.get(step)
            } else {
                0.0
            });
            c50 = _mm256_fmadd_ps(q5, k0, c50);
            c51 = _mm256_fmadd_ps(q5, k1, c51);
        }
    }
    let scale = _mm256_set1_ps(scale_scalar);
    for value in [
        &mut c00, &mut c01, &mut c10, &mut c11, &mut c20, &mut c21, &mut c30, &mut c31, &mut c40,
        &mut c41, &mut c50, &mut c51,
    ] {
        *value = _mm256_mul_ps(*value, scale);
    }
    _mm256_storeu_ps(scores, c00);
    _mm256_storeu_ps(scores.add(8), c01);
    _mm256_storeu_ps(scores.add(score_stride), c10);
    _mm256_storeu_ps(scores.add(score_stride + 8), c11);
    _mm256_storeu_ps(scores.add(2 * score_stride), c20);
    _mm256_storeu_ps(scores.add(2 * score_stride + 8), c21);
    _mm256_storeu_ps(scores.add(3 * score_stride), c30);
    _mm256_storeu_ps(scores.add(3 * score_stride + 8), c31);
    _mm256_storeu_ps(scores.add(4 * score_stride), c40);
    _mm256_storeu_ps(scores.add(4 * score_stride + 8), c41);
    _mm256_storeu_ps(scores.add(5 * score_stride), c50);
    _mm256_storeu_ps(scores.add(5 * score_stride + 8), c51);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn nested_qk_avx2_mr6_nr16(
    q_tiles: &[*const f32],
    k_tiles: &[*const f32],
    scale_scalar: f32,
    scores: *mut f32,
) {
    use std::arch::x86_64::*;
    assert_eq!(q_tiles.len(), k_tiles.len());

    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c40 = _mm256_setzero_ps();
    let mut c41 = _mm256_setzero_ps();
    let mut c50 = _mm256_setzero_ps();
    let mut c51 = _mm256_setzero_ps();

    for panel in 0..q_tiles.len() {
        let q = q_tiles[panel];
        let k = k_tiles[panel];
        for contracted in 0..16 {
            let q = q.add(contracted * 6);
            let k = k.add(contracted * 16);
            let k0 = _mm256_loadu_ps(k);
            let k1 = _mm256_loadu_ps(k.add(8));

            let q0 = _mm256_set1_ps(*q);
            c00 = _mm256_fmadd_ps(q0, k0, c00);
            c01 = _mm256_fmadd_ps(q0, k1, c01);
            let q1 = _mm256_set1_ps(*q.add(1));
            c10 = _mm256_fmadd_ps(q1, k0, c10);
            c11 = _mm256_fmadd_ps(q1, k1, c11);
            let q2 = _mm256_set1_ps(*q.add(2));
            c20 = _mm256_fmadd_ps(q2, k0, c20);
            c21 = _mm256_fmadd_ps(q2, k1, c21);
            let q3 = _mm256_set1_ps(*q.add(3));
            c30 = _mm256_fmadd_ps(q3, k0, c30);
            c31 = _mm256_fmadd_ps(q3, k1, c31);
            let q4 = _mm256_set1_ps(*q.add(4));
            c40 = _mm256_fmadd_ps(q4, k0, c40);
            c41 = _mm256_fmadd_ps(q4, k1, c41);
            let q5 = _mm256_set1_ps(*q.add(5));
            c50 = _mm256_fmadd_ps(q5, k0, c50);
            c51 = _mm256_fmadd_ps(q5, k1, c51);
        }
    }

    let scale = _mm256_set1_ps(scale_scalar);
    _mm256_storeu_ps(scores, _mm256_mul_ps(c00, scale));
    _mm256_storeu_ps(scores.add(8), _mm256_mul_ps(c01, scale));
    _mm256_storeu_ps(scores.add(16), _mm256_mul_ps(c10, scale));
    _mm256_storeu_ps(scores.add(24), _mm256_mul_ps(c11, scale));
    _mm256_storeu_ps(scores.add(32), _mm256_mul_ps(c20, scale));
    _mm256_storeu_ps(scores.add(40), _mm256_mul_ps(c21, scale));
    _mm256_storeu_ps(scores.add(48), _mm256_mul_ps(c30, scale));
    _mm256_storeu_ps(scores.add(56), _mm256_mul_ps(c31, scale));
    _mm256_storeu_ps(scores.add(64), _mm256_mul_ps(c40, scale));
    _mm256_storeu_ps(scores.add(72), _mm256_mul_ps(c41, scale));
    _mm256_storeu_ps(scores.add(80), _mm256_mul_ps(c50, scale));
    _mm256_storeu_ps(scores.add(88), _mm256_mul_ps(c51, scale));
}

/// Arithmetic-only harness for the active MR6xNR16 nested QK leaf.
///
/// Inputs are already in the leaf's physical orientation.  This deliberately
/// excludes layout resolution, allocation, softmax, and traversal.
#[doc(hidden)]
pub fn microbench_qk_mr6_nr16(
    q: &[f32],
    k: &[f32],
    lane_panels: usize,
    scale: f32,
    scores: &mut [f32],
) -> f32 {
    assert_eq!(q.len(), lane_panels * 16 * 6);
    assert_eq!(k.len(), lane_panels * 16 * 16);
    assert_eq!(scores.len(), 6 * 16);
    assert!(lane_panels <= 32);
    let mut q_tiles = [std::ptr::null(); 32];
    let mut k_tiles = [std::ptr::null(); 32];
    for panel in 0..lane_panels {
        q_tiles[panel] = q[panel * 96..].as_ptr();
        k_tiles[panel] = k[panel * 256..].as_ptr();
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            nested_qk_avx2_mr6_nr16(
                &q_tiles[..lane_panels],
                &k_tiles[..lane_panels],
                scale,
                scores.as_mut_ptr(),
            );
        }
    } else {
        for query in 0..6 {
            for source in 0..16 {
                scores[query * 16 + source] = scale
                    * (0..lane_panels)
                        .flat_map(|panel| (0..16).map(move |lane| (panel, lane)))
                        .map(|(panel, lane)| {
                            q[panel * 96 + lane * 6 + query]
                                * k[panel * 256 + lane * 16 + source]
                        })
                        .sum::<f32>();
            }
        }
    }
    scores.iter().step_by(16).sum()
}

fn qk_tile_panel<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    query_token: usize,
    head: usize,
    key_page: usize,
    source: usize,
    scale: f32,
    scores: &mut [f32],
) -> bool {
    if qkv.lanes() != 128
        || query_token % qkv.page_tokens() % 6 != 0
        || source % 16 != 0
        || scores.len() != 96
    {
        return false;
    }
    let query_page = query_token / qkv.page_tokens();
    let query_tile = query_token % qkv.page_tokens() / 6;
    let source_tile = source / 16;
    let mut q_tiles = [std::ptr::null(); 8];
    let mut k_tiles = [std::ptr::null(); 8];
    for lane_tile in 0..8 {
        let Some(q) = qkv.q_tile(head, query_page, lane_tile, query_tile) else {
            return false;
        };
        let Some(k) = qkv.k_tile(head, key_page, lane_tile, source_tile) else {
            return false;
        };
        if q.shape != [16, 6]
            || k.shape != [16, 16]
            || q.values.len() != 96
            || k.values.len() != 256
        {
            return false;
        }
        q_tiles[lane_tile] = q.values.as_ptr();
        k_tiles[lane_tile] = k.values.as_ptr();
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            nested_qk_avx2_mr6_nr16(&q_tiles, &k_tiles, scale, scores.as_mut_ptr());
        }
        return true;
    }
    false
}

fn q_group_runs_synchronize<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    head: usize,
    query_tokens: &[usize],
) -> bool {
    let reference = qkv.q_line(head, query_tokens[0]);
    let run_count = reference.1.run_count();
    query_tokens[1..].iter().all(|&query_token| {
        let right = qkv.q_line(head, query_token);
        right.1.run_count() == run_count
            && (0..run_count).all(|run| {
                let left_run = reference.1.run_view(reference.0, run).unwrap();
                let right_run = right.1.run_view(right.0, run).unwrap();
                right_run.logical_start == left_run.logical_start && right_run.len == left_run.len
            })
    })
}

fn k_run_vector_bounds<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    head: usize,
    page: usize,
    run_index: usize,
    sources: usize,
) -> Option<(usize, usize)> {
    let first = qkv.k_line(head, page, 0);
    let reference = first.1.run_view(first.0, run_index)?;
    let end = (reference.logical_start + reference.len).min(sources);
    if reference.logical_start >= end || reference.contiguous().is_none() {
        return None;
    }
    for lane in 1..qkv.lanes() {
        let (format, line) = qkv.k_line(head, page, lane);
        let run = line.run_view(format, run_index)?;
        if run.logical_start != reference.logical_start
            || run.len != reference.len
            || run.contiguous().is_none()
        {
            return None;
        }
    }
    Some((reference.logical_start, end))
}

fn qk_scalar_range<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    query_token: usize,
    head: usize,
    page: usize,
    start: usize,
    end: usize,
    output_start: usize,
    scale: f32,
    row: &mut [f32],
) {
    if start == end {
        return;
    }
    let (q_format, q_line) = qkv.q_line(head, query_token);
    q_line.visit_values(q_format, 0, qkv.lanes(), |lane, q_lane| {
        let (k_format, k_line) = qkv.k_line(head, page, lane);
        axpy_line(
            q_lane,
            k_format,
            k_line,
            start,
            end,
            &mut row[start - output_start..end - output_start],
        );
    });
    for score in &mut row[start - output_start..end - output_start] {
        *score *= scale;
    }
}

#[cfg(test)]
static QK_RUN_CHUNKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static QK_6X16_CHUNKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn qk_scores<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    query_start: usize,
    logical_queries: usize,
    head: usize,
    page: usize,
    source_start: usize,
    source_end: usize,
    scale: f32,
    scores: &mut [f32],
    score_stride: usize,
) {
    assert!(source_start <= source_end);
    assert!(score_stride >= source_end - source_start);
    let padded_queries = scores.len() / score_stride;
    assert_eq!(padded_queries % 6, 0);
    assert!(logical_queries <= padded_queries);
    let mut query = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        while query < padded_queries {
            let actual_queries = (logical_queries - query.min(logical_queries)).min(6);
            let query_tokens: [Option<usize>; 6] = std::array::from_fn(|row| {
                (row < actual_queries).then_some(query_start + query + row)
            });
            let mut logical_tokens = [query_start + query; 6];
            for row in 0..actual_queries {
                logical_tokens[row] = query_start + query + row;
            }
            if !q_group_runs_synchronize(qkv, head, &logical_tokens[..actual_queries]) {
                break;
            }
            let k0 = qkv.k_line(head, page, 0);
            for run_index in 0..k0.1.run_count() {
                let reference = k0.1.run_view(k0.0, run_index).unwrap();
                let run_start = reference.logical_start.max(source_start);
                let run_end = (reference.logical_start + reference.len).min(source_end);
                if run_start >= run_end {
                    continue;
                }
                let vector_end = if let Some((start, end)) =
                    k_run_vector_bounds(qkv, head, page, run_index, source_end)
                {
                    let start = start.max(source_start);
                    start + (end.saturating_sub(start)) / 16 * 16
                } else {
                    run_start
                };
                for source in (run_start..vector_end).step_by(16) {
                    #[cfg(test)]
                    {
                        QK_RUN_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        QK_6X16_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    unsafe {
                        line_qk_avx2_mr6_nr16(
                            qkv,
                            query_tokens,
                            head,
                            page,
                            run_index,
                            source,
                            scale,
                            scores
                                .as_mut_ptr()
                                .add(query * score_stride + source - source_start),
                            score_stride,
                        );
                    }
                }
                for local_query in query..query + actual_queries {
                    let row =
                        &mut scores[local_query * score_stride..(local_query + 1) * score_stride];
                    qk_scalar_range(
                        qkv,
                        query_start + local_query,
                        head,
                        page,
                        vector_end,
                        run_end,
                        source_start,
                        scale,
                        row,
                    );
                }
            }
            query += 6;
        }
    }

    for query in query.min(logical_queries)..logical_queries {
        let (q_format, q_line) = qkv.q_line(head, query_start + query);
        let row = &mut scores[query * score_stride..(query + 1) * score_stride];
        q_line.visit_values(q_format, 0, qkv.lanes(), |lane, q_lane| {
            let (k_format, k_line) = qkv.k_line(head, page, lane);
            axpy_line(
                q_lane,
                k_format,
                k_line,
                source_start,
                source_end,
                &mut row[..source_end - source_start],
            );
        });
        for score in &mut row[..source_end - source_start] {
            *score *= scale;
        }
    }
}

fn qk_score_tiles<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    query_start: usize,
    logical_queries: usize,
    head: usize,
    page: usize,
    sources: usize,
    scale: f32,
    score_weights: &mut ScoreWeightWorkspace,
    q_tiles: &mut [*const f32],
    k_tiles: &mut [*const f32],
) {
    assert!(logical_queries <= score_weights.logical_queries);
    assert!(sources <= score_weights.logical_sources);
    let query_panels = logical_queries.next_multiple_of(6) / 6;
    let source_tiles = sources.next_multiple_of(16) / 16;
    assert_eq!(qkv.lanes() % 16, 0);
    let lane_tiles = qkv.lanes() / 16;
    assert!(q_tiles.len() >= query_panels * lane_tiles);
    assert!(k_tiles.len() >= source_tiles * lane_tiles);
    for query_panel in 0..query_panels {
        let query_token = query_start + query_panel * 6;
        let query_page = query_token / qkv.page_tokens();
        let query_tile = query_token % qkv.page_tokens() / 6;
        for lane_tile in 0..lane_tiles {
            let q = qkv
                .q_tile(head, query_page, lane_tile, query_tile)
                .expect("tiled QK requires a complete physical Q tile");
            assert_eq!(q.shape, [16, 6]);
            assert_eq!(q.values.len(), 96);
            q_tiles[query_panel * lane_tiles + lane_tile] = q.values.as_ptr();
        }
    }
    for source_tile in 0..source_tiles {
        for lane_tile in 0..lane_tiles {
            let k = qkv
                .k_tile(head, page, lane_tile, source_tile)
                .expect("tiled QK requires a complete physical K tile");
            assert_eq!(k.shape, [16, 16]);
            assert_eq!(k.values.len(), 256);
            k_tiles[source_tile * lane_tiles + lane_tile] = k.values.as_ptr();
        }
    }
    #[cfg(target_arch = "x86_64")]
    assert!(
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"),
        "tiled QK requires AVX2 and FMA"
    );
    for query in (0..logical_queries.next_multiple_of(6)).step_by(6) {
        for source in (0..sources.next_multiple_of(16)).step_by(16) {
            score_weights.with_tile_mut(query, source, |tile| {
                let q_tiles = &q_tiles[query / 6 * lane_tiles..(query / 6 + 1) * lane_tiles];
                let k_tiles = &k_tiles[source / 16 * lane_tiles..(source / 16 + 1) * lane_tiles];
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    nested_qk_avx2_mr6_nr16(q_tiles, k_tiles, scale, tile.as_mut_ptr());
                }
            });
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn line_pv_avx2_mr6_nr16<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    weights: &[f32],
    head: usize,
    page: usize,
    source_start: usize,
    sources: usize,
    v_run_index: usize,
    lane: usize,
    output: *mut f32,
    output_stride: usize,
) {
    use std::arch::x86_64::*;

    let mut c00 = _mm256_loadu_ps(output);
    let mut c01 = _mm256_loadu_ps(output.add(8));
    let mut c10 = _mm256_loadu_ps(output.add(output_stride));
    let mut c11 = _mm256_loadu_ps(output.add(output_stride + 8));
    let mut c20 = _mm256_loadu_ps(output.add(2 * output_stride));
    let mut c21 = _mm256_loadu_ps(output.add(2 * output_stride + 8));
    let mut c30 = _mm256_loadu_ps(output.add(3 * output_stride));
    let mut c31 = _mm256_loadu_ps(output.add(3 * output_stride + 8));
    let mut c40 = _mm256_loadu_ps(output.add(4 * output_stride));
    let mut c41 = _mm256_loadu_ps(output.add(4 * output_stride + 8));
    let mut c50 = _mm256_loadu_ps(output.add(5 * output_stride));
    let mut c51 = _mm256_loadu_ps(output.add(5 * output_stride + 8));
    for local_source in 0..sources {
        let source = source_start + local_source;
        let (format, line) = qkv.v_line(head, page, source);
        let run = line.run_view(format, v_run_index).unwrap();
        let v = run
            .contiguous()
            .expect("6x16 dispatch checked the V run")
            .as_ptr()
            .add(lane - run.logical_start);
        let v0 = _mm256_loadu_ps(v);
        let v1 = _mm256_loadu_ps(v.add(8));
        let w0 = _mm256_set1_ps(weights[local_source]);
        c00 = _mm256_fmadd_ps(w0, v0, c00);
        c01 = _mm256_fmadd_ps(w0, v1, c01);
        let w1 = _mm256_set1_ps(weights[16 + local_source]);
        c10 = _mm256_fmadd_ps(w1, v0, c10);
        c11 = _mm256_fmadd_ps(w1, v1, c11);
        let w2 = _mm256_set1_ps(weights[32 + local_source]);
        c20 = _mm256_fmadd_ps(w2, v0, c20);
        c21 = _mm256_fmadd_ps(w2, v1, c21);
        let w3 = _mm256_set1_ps(weights[48 + local_source]);
        c30 = _mm256_fmadd_ps(w3, v0, c30);
        c31 = _mm256_fmadd_ps(w3, v1, c31);
        let w4 = _mm256_set1_ps(weights[64 + local_source]);
        c40 = _mm256_fmadd_ps(w4, v0, c40);
        c41 = _mm256_fmadd_ps(w4, v1, c41);
        let w5 = _mm256_set1_ps(weights[80 + local_source]);
        c50 = _mm256_fmadd_ps(w5, v0, c50);
        c51 = _mm256_fmadd_ps(w5, v1, c51);
    }
    _mm256_storeu_ps(output, c00);
    _mm256_storeu_ps(output.add(8), c01);
    _mm256_storeu_ps(output.add(output_stride), c10);
    _mm256_storeu_ps(output.add(output_stride + 8), c11);
    _mm256_storeu_ps(output.add(2 * output_stride), c20);
    _mm256_storeu_ps(output.add(2 * output_stride + 8), c21);
    _mm256_storeu_ps(output.add(3 * output_stride), c30);
    _mm256_storeu_ps(output.add(3 * output_stride + 8), c31);
    _mm256_storeu_ps(output.add(4 * output_stride), c40);
    _mm256_storeu_ps(output.add(4 * output_stride + 8), c41);
    _mm256_storeu_ps(output.add(5 * output_stride), c50);
    _mm256_storeu_ps(output.add(5 * output_stride + 8), c51);
}

fn v_run_vector_bounds<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    head: usize,
    page: usize,
    source_start: usize,
    sources: usize,
    run_index: usize,
) -> Option<(usize, usize)> {
    let first = qkv.v_line(head, page, source_start);
    let reference = first.1.run_view(first.0, run_index)?;
    if reference.contiguous().is_none() {
        return None;
    }
    for source in source_start + 1..source_start + sources {
        let (format, line) = qkv.v_line(head, page, source);
        let run = line.run_view(format, run_index)?;
        if run.logical_start != reference.logical_start
            || run.len != reference.len
            || run.contiguous().is_none()
        {
            return None;
        }
    }
    Some((
        reference.logical_start,
        reference.logical_start + reference.len,
    ))
}

fn pv_scalar_range<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    weights: &[f32],
    query: usize,
    head: usize,
    page: usize,
    source_start: usize,
    sources: usize,
    weight_stride: usize,
    lane_start: usize,
    lane_end: usize,
    values: &mut [f32],
) {
    if lane_start == lane_end {
        return;
    }
    let lanes = qkv.lanes();
    let output = &mut values[query * lanes + lane_start..query * lanes + lane_end];
    for local_source in 0..sources {
        let source = source_start + local_source;
        let (format, line) = qkv.v_line(head, page, source);
        axpy_line(
            weights[query * weight_stride + local_source],
            format,
            line,
            lane_start,
            lane_end,
            output,
        );
    }
}

#[cfg(test)]
static PV_RUN_CHUNKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static PV_6X16_CHUNKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn weighted_values<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    head: usize,
    page: usize,
    source_start: usize,
    sources: usize,
    weights: &[f32],
    weight_stride: usize,
    values: &mut [f32],
) {
    let lanes = qkv.lanes();
    assert!(weight_stride >= sources);
    let queries = weights.len() / weight_stride;
    assert_eq!(queries % 6, 0);
    let mut query = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        while query < queries {
            let first = qkv.v_line(head, page, source_start);
            for run_index in 0..first.1.run_count() {
                let reference = first.1.run_view(first.0, run_index).unwrap();
                let run_start = reference.logical_start;
                let run_end = (run_start + reference.len).min(lanes);
                if run_start >= run_end {
                    continue;
                }
                let vector_end = if let Some((start, end)) =
                    v_run_vector_bounds(qkv, head, page, source_start, sources, run_index)
                {
                    start + (end.min(lanes) - start) / 16 * 16
                } else {
                    run_start
                };
                for lane in (run_start..vector_end).step_by(16) {
                    #[cfg(test)]
                    {
                        PV_RUN_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        PV_6X16_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    unsafe {
                        line_pv_avx2_mr6_nr16(
                            qkv,
                            &weights[query * weight_stride..(query + 6) * weight_stride],
                            head,
                            page,
                            source_start,
                            sources,
                            run_index,
                            lane,
                            values.as_mut_ptr().add(query * lanes + lane),
                            lanes,
                        );
                    }
                }
                for local_query in query..query + 6 {
                    pv_scalar_range(
                        qkv,
                        weights,
                        local_query,
                        head,
                        page,
                        source_start,
                        sources,
                        weight_stride,
                        vector_end,
                        run_end,
                        values,
                    );
                }
            }
            query += 6;
        }
    }

    for query in query..queries {
        pv_scalar_range(
            qkv,
            weights,
            query,
            head,
            page,
            source_start,
            sources,
            weight_stride,
            0,
            lanes,
            values,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn nested_pv_avx2_mr6_nr16(
    weight_tiles: *const *const f32,
    v_tiles: *const *const f32,
    source_tiles: usize,
    output: *mut f32,
    output_stride: usize,
) {
    use std::arch::x86_64::*;

    let mut c00 = _mm256_loadu_ps(output);
    let mut c01 = _mm256_loadu_ps(output.add(8));
    let mut c10 = _mm256_loadu_ps(output.add(output_stride));
    let mut c11 = _mm256_loadu_ps(output.add(output_stride + 8));
    let mut c20 = _mm256_loadu_ps(output.add(2 * output_stride));
    let mut c21 = _mm256_loadu_ps(output.add(2 * output_stride + 8));
    let mut c30 = _mm256_loadu_ps(output.add(3 * output_stride));
    let mut c31 = _mm256_loadu_ps(output.add(3 * output_stride + 8));
    let mut c40 = _mm256_loadu_ps(output.add(4 * output_stride));
    let mut c41 = _mm256_loadu_ps(output.add(4 * output_stride + 8));
    let mut c50 = _mm256_loadu_ps(output.add(5 * output_stride));
    let mut c51 = _mm256_loadu_ps(output.add(5 * output_stride + 8));
    for source_tile in 0..source_tiles {
        let weights = *weight_tiles.add(source_tile);
        let v = *v_tiles.add(source_tile);
        for source in 0..16 {
            let v = v.add(source * 16);
            let v0 = _mm256_loadu_ps(v);
            let v1 = _mm256_loadu_ps(v.add(8));
            let w0 = _mm256_set1_ps(*weights.add(source));
            c00 = _mm256_fmadd_ps(w0, v0, c00);
            c01 = _mm256_fmadd_ps(w0, v1, c01);
            let w1 = _mm256_set1_ps(*weights.add(16 + source));
            c10 = _mm256_fmadd_ps(w1, v0, c10);
            c11 = _mm256_fmadd_ps(w1, v1, c11);
            let w2 = _mm256_set1_ps(*weights.add(32 + source));
            c20 = _mm256_fmadd_ps(w2, v0, c20);
            c21 = _mm256_fmadd_ps(w2, v1, c21);
            let w3 = _mm256_set1_ps(*weights.add(48 + source));
            c30 = _mm256_fmadd_ps(w3, v0, c30);
            c31 = _mm256_fmadd_ps(w3, v1, c31);
            let w4 = _mm256_set1_ps(*weights.add(64 + source));
            c40 = _mm256_fmadd_ps(w4, v0, c40);
            c41 = _mm256_fmadd_ps(w4, v1, c41);
            let w5 = _mm256_set1_ps(*weights.add(80 + source));
            c50 = _mm256_fmadd_ps(w5, v0, c50);
            c51 = _mm256_fmadd_ps(w5, v1, c51);
        }
    }
    _mm256_storeu_ps(output, c00);
    _mm256_storeu_ps(output.add(8), c01);
    _mm256_storeu_ps(output.add(output_stride), c10);
    _mm256_storeu_ps(output.add(output_stride + 8), c11);
    _mm256_storeu_ps(output.add(2 * output_stride), c20);
    _mm256_storeu_ps(output.add(2 * output_stride + 8), c21);
    _mm256_storeu_ps(output.add(3 * output_stride), c30);
    _mm256_storeu_ps(output.add(3 * output_stride + 8), c31);
    _mm256_storeu_ps(output.add(4 * output_stride), c40);
    _mm256_storeu_ps(output.add(4 * output_stride + 8), c41);
    _mm256_storeu_ps(output.add(5 * output_stride), c50);
    _mm256_storeu_ps(output.add(5 * output_stride + 8), c51);
}

/// Arithmetic-only harness for the active MR6xNR16 nested PV leaf.
#[doc(hidden)]
pub fn microbench_pv_mr6_nr16(
    weights: &[f32],
    v: &[f32],
    source_tiles: usize,
    output: &mut [f32],
) -> f32 {
    assert_eq!(weights.len(), source_tiles * 6 * 16);
    assert_eq!(v.len(), source_tiles * 16 * 16);
    assert_eq!(output.len(), 6 * 16);
    assert!(source_tiles <= 16);
    let mut weight_tiles = [std::ptr::null(); 16];
    let mut v_tiles = [std::ptr::null(); 16];
    for tile in 0..source_tiles {
        weight_tiles[tile] = weights[tile * 96..].as_ptr();
        v_tiles[tile] = v[tile * 256..].as_ptr();
    }
    output.fill(0.0);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            nested_pv_avx2_mr6_nr16(
                weight_tiles[..source_tiles].as_ptr(),
                v_tiles[..source_tiles].as_ptr(),
                source_tiles,
                output.as_mut_ptr(),
                16,
            );
        }
    } else {
        for query in 0..6 {
            for lane in 0..16 {
                output[query * 16 + lane] = (0..source_tiles)
                    .flat_map(|tile| (0..16).map(move |source| (tile, source)))
                    .map(|(tile, source)| {
                        weights[tile * 96 + query * 16 + source]
                            * v[tile * 256 + source * 16 + lane]
                    })
                    .sum();
            }
        }
    }
    output.iter().step_by(16).sum()
}

fn weighted_tile_values<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    logical_queries: usize,
    head: usize,
    page: usize,
    sources: usize,
    score_weights: &ScoreWeightWorkspace,
    values: &mut [f32],
    weight_tiles: &mut [*const f32],
    v_tiles: &mut [*const f32],
) {
    let lanes = qkv.lanes();
    assert_eq!(lanes % 16, 0);
    let lane_tiles = lanes / 16;
    let source_tiles = sources.next_multiple_of(16) / 16;
    assert!(weight_tiles.len() >= source_tiles);
    assert!(v_tiles.len() >= lane_tiles * source_tiles);
    for lane_tile in 0..lane_tiles {
        for source_tile in 0..source_tiles {
            let v = qkv
                .v_tile(head, page, lane_tile, source_tile)
                .expect("tiled PV requires a complete physical V tile");
            assert_eq!(v.shape, [16, 16]);
            assert_eq!(v.values.len(), 256);
            v_tiles[lane_tile * source_tiles + source_tile] = v.values.as_ptr();
        }
    }
    for query in (0..logical_queries.next_multiple_of(6)).step_by(6) {
        for source_tile in 0..source_tiles {
            score_weights.with_tile(query, source_tile * 16, |tile| {
                weight_tiles[source_tile] = tile.as_ptr();
            });
        }
        for lane_tile in 0..lane_tiles {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                unsafe {
                    nested_pv_avx2_mr6_nr16(
                        weight_tiles.as_ptr(),
                        v_tiles[lane_tile * source_tiles..].as_ptr(),
                        source_tiles,
                        values.as_mut_ptr().add(query * lanes + lane_tile * 16),
                        lanes,
                    );
                }
            } else {
                panic!("tiled PV requires AVX2 and FMA");
            }
        }
    }
}

struct ScoreWeightWorkspace {
    logical_queries: usize,
    logical_sources: usize,
    physical_sources: usize,
    tiles: ScoreArray,
    tile_runs: Vec<CompiledAffineRun<(usize, usize)>>,
}

impl ScoreWeightWorkspace {
    fn new(logical_queries: usize, logical_sources: usize) -> Self {
        let physical_queries = logical_queries.next_multiple_of(6);
        let physical_sources = logical_sources.next_multiple_of(16);
        let outer = Dense::column([physical_queries / 6, physical_sources / 16]);
        let inner = Dense::column([6, 16]);
        let layout = Padded::new(
            Nest::new(outer, Tiled::new(inner)),
            [logical_queries, logical_sources],
        )
        .expect("score physical tiles cover their logical capacity");
        let tiles = layout
            .allocate_flat_with(0.0, |_| 0.0)
            .expect("score tile allocation is finite");
        let mut tile_runs = Vec::with_capacity((physical_queries / 6) * (physical_sources / 16));
        for query in (0..physical_queries).step_by(6) {
            for source in (0..physical_sources).step_by(16) {
                let first = tiles
                    .format()
                    .layout()
                    .physical()
                    .to_address([query, source])
                    .expect("physical score tile coordinate is addressable");
                tile_runs.push(
                    tiles
                        .format()
                        .compile_affine(&first, 6 * 16)
                        .expect("a complete score microtile is affine"),
                );
            }
        }
        Self {
            logical_queries,
            logical_sources,
            physical_sources,
            tiles,
            tile_runs,
        }
    }

    #[inline]
    fn source_tiles(&self) -> usize {
        self.physical_sources / 16
    }

    #[inline]
    fn tile_index(&self, query: usize, source: usize) -> usize {
        assert_eq!(query % 6, 0);
        assert_eq!(source % 16, 0);
        query / 6 * self.source_tiles() + source / 16
    }

    fn with_tile_mut<R>(
        &mut self,
        query: usize,
        source: usize,
        f: impl FnOnce(&mut [f32]) -> R,
    ) -> R {
        let index = self.tile_index(query, source);
        let run = &self.tile_runs[index];
        let mut view = self
            .tiles
            .format_mut()
            .view_mut(run)
            .expect("score microtile belongs to its allocation");
        f(view
            .contiguous_values_mut()
            .expect("score microtiles are contiguous"))
    }

    fn with_tile<R>(&self, query: usize, source: usize, f: impl FnOnce(&[f32]) -> R) -> R {
        let index = self.tile_index(query, source);
        let run = &self.tile_runs[index];
        let view = self
            .tiles
            .format()
            .view(run)
            .expect("score microtile belongs to its allocation");
        f(view
            .contiguous_values()
            .expect("score microtiles are contiguous"))
    }
}

struct ResolvedTilePlan {
    pv_weights: Vec<*const f32>,
    pv_v: Vec<*const f32>,
    qk_q: Vec<*const f32>,
    qk_k: Vec<*const f32>,
}

impl ResolvedTilePlan {
    fn new(query_capacity: usize, page_capacity: usize) -> Self {
        Self {
            pv_weights: vec![std::ptr::null(); page_capacity.div_ceil(16)],
            pv_v: vec![std::ptr::null(); 8 * page_capacity.div_ceil(16)],
            qk_q: vec![std::ptr::null(); 8 * query_capacity.div_ceil(6)],
            qk_k: vec![std::ptr::null(); 8 * page_capacity.div_ceil(16)],
        }
    }
}

pub struct StaticPagedAttentionWorkspace {
    query_capacity: usize,
    page_capacity: usize,
    lanes: usize,
    score_weights: ScoreWeightWorkspace,
    segment_maxima: Vec<f32>,
    segment_sums: Vec<f32>,
    segment_values: Vec<f32>,
    maxima: Vec<f32>,
    sums: Vec<f32>,
    values: Vec<f32>,
    resolved_tiles: ResolvedTilePlan,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horizontal_max_16_avx2(values: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let maxima = _mm256_max_ps(_mm256_loadu_ps(values), _mm256_loadu_ps(values.add(8)));
    let mut reduced = _mm_max_ps(
        _mm256_castps256_ps128(maxima),
        _mm256_extractf128_ps(maxima, 1),
    );
    reduced = _mm_max_ps(reduced, _mm_movehl_ps(reduced, reduced));
    reduced = _mm_max_ss(reduced, _mm_shuffle_ps(reduced, reduced, 0x55));
    _mm_cvtss_f32(reduced)
}

#[inline]
fn horizontal_max_16(values: &[f32]) -> f32 {
    assert_eq!(values.len(), 16);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { horizontal_max_16_avx2(values.as_ptr()) };
    }
    values.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_avx2(value: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let valid = _mm256_cmp_ps(value, _mm256_set1_ps(f32::NEG_INFINITY), _CMP_GT_OQ);
    let value = _mm256_max_ps(value, _mm256_set1_ps(-88.376_26));
    let value = _mm256_min_ps(value, _mm256_set1_ps(88.376_26));

    let scaled = _mm256_fmadd_ps(
        value,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
        _mm256_set1_ps(0.5),
    );
    let exponent = _mm256_cvttps_epi32(scaled);
    let exponent_float = _mm256_cvtepi32_ps(exponent);
    let correction = _mm256_and_ps(
        _mm256_cmp_ps(exponent_float, scaled, _CMP_GT_OQ),
        _mm256_set1_ps(1.0),
    );
    let exponent_float = _mm256_sub_ps(exponent_float, correction);
    let exponent = _mm256_cvttps_epi32(exponent_float);

    let reduced = _mm256_fnmadd_ps(exponent_float, _mm256_set1_ps(0.693_359_4), value);
    let reduced = _mm256_fnmadd_ps(exponent_float, _mm256_set1_ps(-2.121_944_4e-4), reduced);
    let square = _mm256_mul_ps(reduced, reduced);

    let fourth = _mm256_mul_ps(square, square);
    let high = _mm256_fmadd_ps(
        _mm256_set1_ps(1.987_569_1e-4),
        reduced,
        _mm256_set1_ps(1.398_2e-3),
    );
    let middle = _mm256_fmadd_ps(
        _mm256_set1_ps(8.333_452e-3),
        reduced,
        _mm256_set1_ps(4.166_579_6e-2),
    );
    let low = _mm256_fmadd_ps(
        _mm256_set1_ps(1.666_666_6e-1),
        reduced,
        _mm256_set1_ps(5.000_000_1e-1),
    );
    let polynomial = _mm256_fmadd_ps(high, fourth, _mm256_fmadd_ps(middle, square, low));
    let polynomial = _mm256_fmadd_ps(polynomial, square, reduced);
    let polynomial = _mm256_add_ps(polynomial, _mm256_set1_ps(1.0));

    let power_of_two = _mm256_slli_epi32(_mm256_add_epi32(exponent, _mm256_set1_epi32(127)), 23);
    _mm256_and_ps(
        _mm256_mul_ps(polynomial, _mm256_castsi256_ps(power_of_two)),
        valid,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn normalize_exp_sum_16_avx2(values: *mut f32, maximum: f32) -> f32 {
    use std::arch::x86_64::*;
    let maximum = _mm256_set1_ps(maximum);
    let low = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(values), maximum));
    let high = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(values.add(8)), maximum));
    _mm256_storeu_ps(values, low);
    _mm256_storeu_ps(values.add(8), high);
    let sum = _mm256_add_ps(low, high);
    let mut reduced = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    reduced = _mm_hadd_ps(reduced, reduced);
    reduced = _mm_hadd_ps(reduced, reduced);
    _mm_cvtss_f32(reduced)
}

#[inline]
fn normalize_exp_sum_16(values: &mut [f32], maximum: f32) -> f32 {
    assert_eq!(values.len(), 16);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { normalize_exp_sum_16_avx2(values.as_mut_ptr(), maximum) };
    }
    let mut sum = 0.0;
    for value in values {
        *value = (*value - maximum).exp();
        sum += *value;
    }
    sum
}

impl StaticPagedAttentionWorkspace {
    pub fn new(query_capacity: usize, page_capacity: usize, lanes: usize) -> Self {
        assert!(query_capacity > 0 && page_capacity > 0 && lanes > 0);
        let score_weights = ScoreWeightWorkspace::new(query_capacity, page_capacity);
        let query_capacity = query_capacity.next_multiple_of(6);
        Self {
            query_capacity,
            page_capacity,
            lanes,
            score_weights,
            segment_maxima: vec![f32::NEG_INFINITY; query_capacity],
            segment_sums: vec![0.0; query_capacity],
            segment_values: vec![0.0; query_capacity * lanes],
            maxima: vec![f32::NEG_INFINITY; query_capacity],
            sums: vec![0.0; query_capacity],
            values: vec![0.0; query_capacity * lanes],
            resolved_tiles: ResolvedTilePlan::new(query_capacity, page_capacity),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_segment<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    query_start: usize,
    queries: usize,
    head: usize,
    page: usize,
    kv_end: usize,
    sinks: usize,
    window: usize,
    dense_page: bool,
    workspace: &mut StaticPagedAttentionWorkspace,
) {
    let source_start = page * qkv.page_tokens();
    let Some(sources) = kv_end.checked_sub(source_start) else {
        return;
    };
    let sources = sources.min(qkv.segment_len(page));
    if sources == 0 {
        return;
    }
    let padded_queries = queries.next_multiple_of(6);
    let value_len = padded_queries * qkv.lanes();
    let segment_maxima = &mut workspace.segment_maxima[..queries];
    segment_maxima.fill(f32::NEG_INFINITY);
    let segment_sums = &mut workspace.segment_sums[..queries];
    segment_sums.fill(0.0);
    let segment_values = &mut workspace.segment_values[..value_len];
    segment_values.fill(0.0);

    qk_score_tiles(
        qkv,
        query_start,
        queries,
        head,
        page,
        sources,
        1.0 / (qkv.lanes() as f32).sqrt(),
        &mut workspace.score_weights,
        &mut workspace.resolved_tiles.qk_q,
        &mut workspace.resolved_tiles.qk_k,
    );
    let full_rectangle = dense_page
        || rectangle_fully_attended(
            query_start,
            query_start + queries,
            source_start,
            source_start + sources,
            sinks,
            window,
        );
    let mut any = false;
    for query in 0..queries {
        let target = query_start + query;
        let tile_query = query / 6 * 6;
        let local_query = query % 6;
        for source in (0..sources.next_multiple_of(16)).step_by(16) {
            let source_count = (sources - source.min(sources)).min(16);
            workspace
                .score_weights
                .with_tile_mut(tile_query, source, |tile| {
                    let row = &mut tile[local_query * 16..local_query * 16 + 16];
                    if !full_rectangle {
                        for (local_source, score) in row[..source_count].iter_mut().enumerate() {
                            if !attends(target, source_start + source + local_source, sinks, window)
                            {
                                *score = f32::NEG_INFINITY;
                            }
                        }
                    }
                    row[source_count..].fill(f32::NEG_INFINITY);
                    segment_maxima[query] = segment_maxima[query].max(horizontal_max_16(row));
                });
        }
        if !segment_maxima[query].is_finite() {
            continue;
        }
        any = true;
        for source in (0..sources.next_multiple_of(16)).step_by(16) {
            workspace
                .score_weights
                .with_tile_mut(tile_query, source, |tile| {
                    let row = &mut tile[local_query * 16..local_query * 16 + 16];
                    segment_sums[query] += normalize_exp_sum_16(row, segment_maxima[query]);
                });
        }
    }
    if !any {
        return;
    }
    weighted_tile_values(
        qkv,
        queries,
        head,
        page,
        sources,
        &workspace.score_weights,
        segment_values,
        &mut workspace.resolved_tiles.pv_weights,
        &mut workspace.resolved_tiles.pv_v,
    );

    for query in 0..queries {
        if segment_sums[query] == 0.0 {
            continue;
        }
        let range = query * qkv.lanes()..(query + 1) * qkv.lanes();
        if workspace.sums[query] == 0.0 {
            workspace.maxima[query] = segment_maxima[query];
            workspace.sums[query] = segment_sums[query];
            workspace.values[range.clone()].copy_from_slice(&segment_values[range]);
            continue;
        }
        let maximum = workspace.maxima[query].max(segment_maxima[query]);
        let left_scale = (workspace.maxima[query] - maximum).exp();
        let right_scale = (segment_maxima[query] - maximum).exp();
        workspace.sums[query] =
            workspace.sums[query] * left_scale + segment_sums[query] * right_scale;
        for lane in range {
            workspace.values[lane] =
                workspace.values[lane] * left_scale + segment_values[lane] * right_scale;
        }
        workspace.maxima[query] = maximum;
    }
}

#[allow(clippy::too_many_arguments)]
fn query_chunk<const QUERY_TILE: usize, const PAGE: usize>(
    traversal: OuterTraversal,
    relation: Option<&StreamingSinkLayout>,
    qkv: &StaticPagedQkv<PAGE>,
    query_start: usize,
    query_end: usize,
    requested_start: usize,
    requested_end: usize,
    kv_end: usize,
    sinks: usize,
    window: usize,
    dense_page: bool,
    output_origin: usize,
    output: &mut [f32],
    workspace: &mut StaticPagedAttentionWorkspace,
    mut logsumexp: Option<&mut [f32]>,
) {
    assert_eq!((query_start % qkv.page_tokens()) % 6, 0);
    assert!(query_start <= requested_start);
    assert!(requested_end <= query_end);
    let queries = query_end - query_start;
    let value_len = queries * qkv.lanes();
    for head in 0..qkv.heads() {
        workspace.maxima[..queries].fill(f32::NEG_INFINITY);
        workspace.sums[..queries].fill(0.0);
        workspace.values[..value_len].fill(0.0);
        let occupied = kv_end.div_ceil(qkv.page_tokens());
        let mut run_page = |page: usize| {
            if page < occupied {
                accumulate_segment(
                    qkv,
                    query_start,
                    queries,
                    head,
                    page,
                    kv_end,
                    sinks,
                    window,
                    dense_page,
                    workspace,
                );
            }
        };
        if dense_page {
            run_page(query_start / qkv.page_tokens());
        } else {
            match traversal {
                OuterTraversal::Dense => {
                    for page in 0..occupied {
                        run_page(page);
                    }
                }
                OuterTraversal::MaskScanned => {
                    for page in 0..occupied {
                        let source_start = page * qkv.page_tokens();
                        let source_end = (source_start + qkv.page_tokens()).min(kv_end);
                        if (query_start..query_end).any(|target| {
                            (source_start..source_end)
                                .any(|source| attends(target, source, sinks, window))
                        }) {
                            run_page(page);
                        }
                    }
                }
                OuterTraversal::Indexed => {
                    let relation = relation.expect("indexed traversal requires a relation");
                    for &page in indexed_key_blocks(relation, query_start / QUERY_TILE) {
                        run_page(page as usize);
                    }
                }
            }
        }

        for query in requested_start - query_start..requested_end - query_start {
            assert!(workspace.sums[query] > 0.0);
            let inverse = workspace.sums[query].recip();
            if let Some(values) = logsumexp.as_deref_mut() {
                values[(query_start + query - output_origin) * qkv.heads() + head] =
                    workspace.maxima[query] + workspace.sums[query].ln();
            }
            let source = query * qkv.lanes()..(query + 1) * qkv.lanes();
            let destination =
                ((query_start + query - output_origin) * qkv.heads() + head) * qkv.lanes();
            for (output, &value) in output[destination..destination + qkv.lanes()]
                .iter_mut()
                .zip(&workspace.values[source])
            {
                *output = value * inverse;
            }
        }
    }
}

/// Compute-only fused attention. All temporary storage is caller-owned and no
/// allocation occurs after entry.
#[allow(clippy::too_many_arguments)]
fn static_paged_fused_attention_range_with_workspace_impl<
    const QUERY_TILE: usize,
    const PAGE: usize,
>(
    traversal: OuterTraversal,
    _pool: &rayon::ThreadPool,
    relation: Option<&StreamingSinkLayout>,
    qkv: &StaticPagedQkv<PAGE>,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    output: &mut [f32],
    workspace: &mut StaticPagedAttentionWorkspace,
    mut logsumexp: Option<&mut [f32]>,
    dense_page: bool,
    output_origin: usize,
) -> f32 {
    assert!(QUERY_TILE > 0);
    assert_eq!(QUERY_TILE % 6, 0);
    assert!(first_target < end_target && end_target <= qkv.tokens());
    assert_eq!(PAGE, qkv.page_tokens());
    assert!(workspace.query_capacity >= QUERY_TILE);
    assert!(workspace.page_capacity >= qkv.page_tokens());
    assert_eq!(workspace.lanes, qkv.lanes());
    let row_width = qkv.heads() * qkv.lanes();
    assert!(output_origin <= first_target);
    assert!(output.len() >= (end_target - output_origin) * row_width);
    if let Some(values) = logsumexp.as_ref() {
        assert!(values.len() >= (end_target - output_origin) * qkv.heads());
    }

    let mut start = first_target;
    while start < end_target {
        let query_tile_end = (start / QUERY_TILE + 1) * QUERY_TILE;
        let page_start = start / qkv.page_tokens() * qkv.page_tokens();
        let page_end = page_start + qkv.page_tokens();
        let end = end_target.min(query_tile_end).min(page_end);
        let panel_start = page_start + (start - page_start) / 6 * 6;
        let panel_end = page_start + (end - page_start).next_multiple_of(6);
        query_chunk::<QUERY_TILE, PAGE>(
            traversal,
            relation,
            qkv,
            panel_start,
            panel_end,
            start,
            end,
            end_target,
            sinks,
            window,
            dense_page,
            output_origin,
            output,
            workspace,
            logsumexp.as_deref_mut(),
        );
        start = end;
    }
    output[(first_target - output_origin) * row_width..(end_target - output_origin) * row_width]
        .iter()
        .step_by(row_width)
        .sum()
}

/// Compute-only fused attention with caller-owned workspace.
#[allow(clippy::too_many_arguments)]
pub fn static_paged_fused_attention_range_with_workspace<
    const QUERY_TILE: usize,
    const PAGE: usize,
>(
    traversal: OuterTraversal,
    pool: &rayon::ThreadPool,
    relation: &StreamingSinkLayout,
    qkv: &StaticPagedQkv<PAGE>,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    output: &mut [f32],
    workspace: &mut StaticPagedAttentionWorkspace,
) -> f32 {
    static_paged_fused_attention_range_with_workspace_impl::<QUERY_TILE, PAGE>(
        traversal,
        pool,
        Some(relation),
        qkv,
        sinks,
        window,
        first_target,
        end_target,
        output,
        workspace,
        None,
        false,
        0,
    )
}

/// The same tile-native attention while retaining row log-normalizers for the
/// recomputed softmax training adjoint.
#[allow(clippy::too_many_arguments)]
pub fn static_paged_fused_attention_range_with_workspace_and_lse<
    const QUERY_TILE: usize,
    const PAGE: usize,
>(
    traversal: OuterTraversal,
    pool: &rayon::ThreadPool,
    relation: &StreamingSinkLayout,
    qkv: &StaticPagedQkv<PAGE>,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    output: &mut [f32],
    logsumexp: &mut [f32],
    workspace: &mut StaticPagedAttentionWorkspace,
) -> f32 {
    static_paged_fused_attention_range_with_workspace_impl::<QUERY_TILE, PAGE>(
        traversal,
        pool,
        Some(relation),
        qkv,
        sinks,
        window,
        first_target,
        end_target,
        output,
        workspace,
        Some(logsumexp),
        false,
        0,
    )
}

/// Full-square, non-triangular attention independently inside every static
/// page. `PAGE` is the logical block width; the nested Q/K/V layouts own all
/// physical microtile padding.
#[allow(clippy::too_many_arguments)]
pub fn static_paged_dense_pages_with_workspace_and_lse<
    const QUERY_TILE: usize,
    const PAGE: usize,
>(
    pool: &rayon::ThreadPool,
    qkv: &StaticPagedQkv<PAGE>,
    first_target: usize,
    end_target: usize,
    output: &mut [f32],
    logsumexp: &mut [f32],
    workspace: &mut StaticPagedAttentionWorkspace,
) -> f32 {
    static_paged_fused_attention_range_with_workspace_impl::<QUERY_TILE, PAGE>(
        OuterTraversal::Dense,
        pool,
        None,
        qkv,
        0,
        PAGE,
        first_target,
        end_target,
        output,
        workspace,
        Some(logsumexp),
        true,
        0,
    )
}

/// Parallel application of independent full-square dense pages.
///
/// The iterator's mutable chunks are the ownership proof: each worker receives
/// one disjoint logical page of output and LSE storage. `PAGE` remains logical;
/// the nested operand layouts and score workspace own physical tile padding.
pub fn static_paged_dense_pages_parallel_with_lse<const QUERY_TILE: usize, const PAGE: usize>(
    pool: &rayon::ThreadPool,
    qkv: &StaticPagedQkv<PAGE>,
    output: &mut [f32],
    logsumexp: &mut [f32],
) -> f32 {
    assert!(PAGE > 0);
    let row_width = qkv.heads() * qkv.lanes();
    assert_eq!(output.len(), qkv.tokens() * row_width);
    assert_eq!(logsumexp.len(), qkv.tokens() * qkv.heads());

    pool.install(|| {
        output
            .par_chunks_mut(PAGE * row_width)
            .zip(logsumexp.par_chunks_mut(PAGE * qkv.heads()))
            .enumerate()
            .for_each_init(
                || StaticPagedAttentionWorkspace::new(QUERY_TILE, PAGE, qkv.lanes()),
                |workspace, (page, (page_output, page_lse))| {
                    let first_target = page * PAGE;
                    let end_target = (first_target + PAGE).min(qkv.tokens());
                    static_paged_fused_attention_range_with_workspace_impl::<QUERY_TILE, PAGE>(
                        OuterTraversal::Dense,
                        pool,
                        None,
                        qkv,
                        0,
                        PAGE,
                        first_target,
                        end_target,
                        page_output,
                        workspace,
                        Some(page_lse),
                        true,
                        first_target,
                    );
                },
            );
    });

    output.iter().step_by(row_width).sum()
}

/// Compatibility wrapper that allocates a workspace. Keep this outside
/// measured compute regions; use `_with_workspace` for performance work.
#[allow(clippy::too_many_arguments)]
pub fn static_paged_fused_attention_range<const QUERY_TILE: usize, const PAGE: usize>(
    traversal: OuterTraversal,
    pool: &rayon::ThreadPool,
    relation: &StreamingSinkLayout,
    qkv: &StaticPagedQkv<PAGE>,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    output: &mut [f32],
) -> f32 {
    let mut workspace = StaticPagedAttentionWorkspace::new(QUERY_TILE, PAGE, qkv.lanes());
    static_paged_fused_attention_range_with_workspace::<QUERY_TILE, PAGE>(
        traversal,
        pool,
        relation,
        qkv,
        sinks,
        window,
        first_target,
        end_target,
        output,
        &mut workspace,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{domain::TokenAttentionValues, ExperimentSeed};
    use crate::static_paged_qkv::{OperandLayout, QkvLayoutConfig};
    use crate::streaming_sink_attention::scalar_streaming_sink_attention;
    use numerical_layout::{DenseOrder, Layout};

    #[test]
    fn tile_native_attention_matches_scalar_for_partial_range_and_padding() {
        let (tokens, lanes, sinks, window) = (257, 128, 0, 257);
        let root = ExperimentSeed::from_hex(
            "023796389073278688a16840f35181da6c29a227b59ec50ff420a19e5286c889",
        )
        .unwrap();
        let mut stream = root.stream::<TokenAttentionValues>(0);
        let mut draw = || {
            (0..tokens * lanes)
                .map(|_| stream.next_normal())
                .collect::<Vec<_>>()
        };
        let q = draw();
        let k = draw();
        let v = draw();
        let qkv = StaticPagedQkv::<192>::from_token_major_with_config(
            tokens,
            1,
            lanes,
            &q,
            &k,
            &v,
            QkvLayoutConfig::panelized(192, lanes),
        );
        let relation = crate::streaming_sink_attention::streaming_sink_layout::<96, 192, 3>(
            tokens, sinks, window,
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let mut scalar = vec![0.0; tokens * lanes];
        scalar_streaming_sink_attention(&q, &k, &v, tokens, lanes, sinks, window, &mut scalar);
        let mut workspace = StaticPagedAttentionWorkspace::new(96, 192, lanes);

        for traversal in [
            OuterTraversal::Dense,
            OuterTraversal::MaskScanned,
            OuterTraversal::Indexed,
        ] {
            let mut actual = vec![f32::NAN; tokens * lanes];
            static_paged_fused_attention_range_with_workspace::<96, 192>(
                traversal,
                &pool,
                &relation,
                &qkv,
                sinks,
                window,
                0,
                tokens,
                &mut actual,
                &mut workspace,
            );
            for index in 0..actual.len() {
                assert!(
                    (scalar[index] - actual[index]).abs() < 1.0e-4,
                    "traversal={traversal:?} index={index} scalar={} actual={}",
                    scalar[index],
                    actual[index]
                );
            }
        }
    }

    #[test]
    fn static_dense_prime_pages_are_full_square_and_mask_physical_padding() {
        const PAGE: usize = 29;
        const QUERY_TILE: usize = 96;
        let (tokens, heads, lanes) = (61, 2, 128);
        let mut q = vec![0.0f32; tokens * heads * lanes];
        let mut k = vec![0.0f32; q.len()];
        let mut v = vec![0.0f32; q.len()];
        for token in 0..tokens {
            for head in 0..heads {
                for lane in 0..lanes {
                    let slot = (token * heads + head) * lanes + lane;
                    q[slot] = ((slot * 17 + 3) % 101) as f32 / 101.0 - 0.5;
                    k[slot] = ((slot * 29 + 5) % 103) as f32 / 103.0 - 0.5;
                    v[slot] = ((slot * 43 + 7) % 107) as f32 / 107.0 - 0.5;
                }
            }
        }
        let qkv = StaticPagedQkv::<PAGE>::from_token_major_with_config(
            tokens,
            heads,
            lanes,
            &q,
            &k,
            &v,
            QkvLayoutConfig::panelized(PAGE, lanes),
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut output = vec![f32::NAN; q.len()];
        let mut lse = vec![f32::NAN; tokens * heads];
        let mut workspace = StaticPagedAttentionWorkspace::new(QUERY_TILE, PAGE, lanes);
        static_paged_dense_pages_with_workspace_and_lse::<QUERY_TILE, PAGE>(
            &pool,
            &qkv,
            0,
            tokens,
            &mut output,
            &mut lse,
            &mut workspace,
        );

        let scale = 1.0 / (lanes as f32).sqrt();
        for query in 0..tokens {
            let first = query / PAGE * PAGE;
            let end = (first + PAGE).min(tokens);
            for head in 0..heads {
                let mut scores = Vec::with_capacity(end - first);
                for source in first..end {
                    let q_row =
                        &q[(query * heads + head) * lanes..(query * heads + head + 1) * lanes];
                    let k_row =
                        &k[(source * heads + head) * lanes..(source * heads + head + 1) * lanes];
                    scores.push(
                        q_row
                            .iter()
                            .zip(k_row)
                            .map(|(left, right)| left * right)
                            .sum::<f32>()
                            * scale,
                    );
                }
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let denominator: f32 = scores.iter().map(|score| (*score - maximum).exp()).sum();
                let expected_lse = maximum + denominator.ln();
                assert!((lse[query * heads + head] - expected_lse).abs() < 3.0e-5);
                for lane in 0..lanes {
                    let expected: f32 = (first..end)
                        .zip(&scores)
                        .map(|(source, score)| {
                            let probability = (*score - maximum).exp() / denominator;
                            probability * v[(source * heads + head) * lanes + lane]
                        })
                        .sum();
                    let actual = output[(query * heads + head) * lanes + lane];
                    assert!(
                        (actual - expected).abs() < 3.0e-5,
                        "query={query} head={head} lane={lane} actual={actual} expected={expected}"
                    );
                }
            }
        }
    }

    fn assert_parallel_dense_prime_matches_serial<const PAGE: usize>() {
        const QUERY_TILE: usize = 96;
        let (tokens, heads, lanes) = (PAGE * 2 + 3, 2, 32);
        let values = tokens * heads * lanes;
        let q: Vec<_> = (0..values)
            .map(|slot| ((slot * 17 + 3) % 101) as f32 / 101.0 - 0.5)
            .collect();
        let k: Vec<_> = (0..values)
            .map(|slot| ((slot * 29 + 5) % 103) as f32 / 103.0 - 0.5)
            .collect();
        let v: Vec<_> = (0..values)
            .map(|slot| ((slot * 43 + 7) % 107) as f32 / 107.0 - 0.5)
            .collect();
        let qkv = StaticPagedQkv::<PAGE>::from_token_major_with_config(
            tokens,
            heads,
            lanes,
            &q,
            &k,
            &v,
            QkvLayoutConfig::panelized(PAGE, lanes),
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let mut serial = vec![f32::NAN; values];
        let mut serial_lse = vec![f32::NAN; tokens * heads];
        let mut workspace = StaticPagedAttentionWorkspace::new(QUERY_TILE, PAGE, lanes);
        static_paged_dense_pages_with_workspace_and_lse::<QUERY_TILE, PAGE>(
            &pool,
            &qkv,
            0,
            tokens,
            &mut serial,
            &mut serial_lse,
            &mut workspace,
        );

        let mut parallel = vec![f32::NAN; values];
        let mut parallel_lse = vec![f32::NAN; tokens * heads];
        static_paged_dense_pages_parallel_with_lse::<QUERY_TILE, PAGE>(
            &pool,
            &qkv,
            &mut parallel,
            &mut parallel_lse,
        );
        assert_eq!(parallel, serial, "PAGE={PAGE} output");
        assert_eq!(parallel_lse, serial_lse, "PAGE={PAGE} logsumexp");
    }

    #[test]
    fn every_prime_code_parallelizes_as_disjoint_dense_pages_with_a_tail() {
        assert_parallel_dense_prime_matches_serial::<29>();
        assert_parallel_dense_prime_matches_serial::<37>();
        assert_parallel_dense_prime_matches_serial::<53>();
        assert_parallel_dense_prime_matches_serial::<71>();
        assert_parallel_dense_prime_matches_serial::<89>();
    }

    #[test]
    fn score_weight_workspace_owns_column_major_padded_microtiles() {
        let mut scores = ScoreWeightWorkspace::new(64, 128);
        let physical = scores.tiles.format().layout().physical();
        assert_eq!(physical.outer.logical_shape(), [11, 8]);
        assert_eq!(physical.outer.order(), DenseOrder::Column);
        assert_eq!(physical.inner.inner().logical_shape(), [6, 16]);
        assert_eq!(physical.inner.inner().order(), DenseOrder::Column);
        assert_eq!(scores.tiles.format().layout().logical_shape(), [64, 128]);
        assert_eq!(physical.logical_shape(), [66, 128]);

        scores.with_tile_mut(60, 112, |tile| tile[4 * 16] = 1.0);
        scores.with_tile_mut(60, 112, |tile| tile.fill(0.0));
        scores.with_tile(60, 112, |tile| {
            assert!(tile[4 * 16..6 * 16].iter().all(|&value| value == 0.0));
        });
    }

    #[test]
    fn panelized_qk_tile_path_matches_direct_dots() {
        let (tokens, lanes) = (128, 128);
        let q: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.011).sin())
            .collect();
        let k: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.019).cos())
            .collect();
        let v: Vec<_> = (0..tokens * lanes)
            .map(|index| index as f32 * 0.003 - 0.7)
            .collect();
        let qkv = StaticPagedQkv::<128>::from_token_major_with_config(
            tokens,
            1,
            lanes,
            &q,
            &k,
            &v,
            QkvLayoutConfig::panelized(128, lanes),
        );
        let scale = 1.0 / (lanes as f32).sqrt();
        let mut scores = [f32::NAN; 96];
        assert!(qk_tile_panel(&qkv, 0, 0, 0, 0, scale, &mut scores));
        let v_tile = qkv.v_tile(0, 0, 0, 0).unwrap();
        for source in 0..16 {
            for lane in 0..16 {
                assert_eq!(
                    v_tile.values[source * 16 + lane],
                    v[source * lanes + lane],
                    "source={source} lane={lane}"
                );
            }
        }
        for query in 0..6 {
            for source in 0..16 {
                let expected = (0..lanes)
                    .map(|lane| q[query * lanes + lane] * k[source * lanes + lane])
                    .sum::<f32>()
                    * scale;
                assert!(
                    (scores[query * 16 + source] - expected).abs() < 2.0e-5,
                    "query={query} source={source} actual={} expected={expected}",
                    scores[query * 16 + source]
                );
            }
        }
    }

    #[test]
    #[ignore = "belongs to the separate line-address backend, not tiled attention"]
    fn multi_run_nested_panels_execute_vector_chunks_and_match_scalar() {
        let (tokens, lanes, sinks, window) = (73, 65, 7, 19);
        let q: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.011).sin())
            .collect();
        let k: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.019).cos())
            .collect();
        let v: Vec<_> = (0..tokens * lanes)
            .map(|index| index as f32 * 0.0007 - 0.3)
            .collect();
        let config = QkvLayoutConfig::new(
            40,
            DenseOrder::Row,
            OperandLayout::new([2, 2], DenseOrder::Column, [16, 2], DenseOrder::Row),
            OperandLayout::new([2, 2], DenseOrder::Row, [2, 16], DenseOrder::Column),
            OperandLayout::new([2, 2], DenseOrder::Column, [16, 2], DenseOrder::Row),
        );
        let qkv = StaticPagedQkv::<40>::from_token_major_with_config(
            tokens, 1, lanes, &q, &k, &v, config,
        );

        for layout in [qkv.q_layout(0), qkv.k_layout(0), qkv.v_layout(0)] {
            let outer = layout.pages()[0].physical().outer.logical_shape();
            assert!(outer[0] > 1 && outer[1] > 1);
        }
        assert!(qkv.q_line(0, 0).1.run_count() > 1);
        assert!(qkv.k_line(0, 0, 0).1.run_count() > 1);
        assert!(qkv.v_line(0, 0, 0).1.run_count() > 1);

        let relation = crate::streaming_sink_attention::streaming_sink_layout::<8, 40, 3>(
            tokens, sinks, window,
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut expected = vec![0.0; tokens * lanes];
        scalar_streaming_sink_attention(&q, &k, &v, tokens, lanes, sinks, window, &mut expected);
        let mut actual = vec![f32::NAN; tokens * lanes];
        let mut workspace = StaticPagedAttentionWorkspace::new(8, 40, lanes);
        QK_RUN_CHUNKS.store(0, std::sync::atomic::Ordering::Relaxed);
        QK_6X16_CHUNKS.store(0, std::sync::atomic::Ordering::Relaxed);
        PV_RUN_CHUNKS.store(0, std::sync::atomic::Ordering::Relaxed);
        PV_6X16_CHUNKS.store(0, std::sync::atomic::Ordering::Relaxed);
        static_paged_fused_attention_range_with_workspace::<8, 40>(
            OuterTraversal::Dense,
            &pool,
            &relation,
            &qkv,
            sinks,
            window,
            0,
            tokens,
            &mut actual,
            &mut workspace,
        );

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            assert!(QK_RUN_CHUNKS.load(std::sync::atomic::Ordering::Relaxed) > 0);
            assert!(QK_6X16_CHUNKS.load(std::sync::atomic::Ordering::Relaxed) > 0);
            assert!(PV_RUN_CHUNKS.load(std::sync::atomic::Ordering::Relaxed) > 0);
            assert!(PV_6X16_CHUNKS.load(std::sync::atomic::Ordering::Relaxed) > 0);
        }
        for index in 0..actual.len() {
            assert!(
                (expected[index] - actual[index]).abs() < 7.0e-5,
                "index={index} scalar={} actual={}",
                expected[index],
                actual[index]
            );
        }
    }
}
