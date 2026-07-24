use crate::static_paged_qkv::{CompiledLine, PanelFormat, StaticPagedQkv};
use crate::streaming_sink_attention::{
    attends, indexed_key_blocks, rectangle_fully_attended, OuterTraversal, StreamingSinkLayout,
};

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
unsafe fn qk_avx2_4x16_run<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    query_tokens: [usize; 4],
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
    let q0 = qkv.q_line(head, query_tokens[0]);
    let q1 = qkv.q_line(head, query_tokens[1]);
    let q2 = qkv.q_line(head, query_tokens[2]);
    let q3 = qkv.q_line(head, query_tokens[3]);
    for q_run_index in 0..q0.1.run_count() {
        let qr0 = q0.1.run_view(q0.0, q_run_index).unwrap();
        let qr1 = q1.1.run_view(q1.0, q_run_index).unwrap();
        let qr2 = q2.1.run_view(q2.0, q_run_index).unwrap();
        let qr3 = q3.1.run_view(q3.0, q_run_index).unwrap();
        for step in 0..qr0.len {
            let lane = qr0.logical_start + step;
            let (k_format, k_line) = qkv.k_line(head, page, lane);
            let kr = k_line.run_view(k_format, k_run_index).unwrap();
            let k = kr
                .contiguous()
                .expect("4x16 dispatch checked the K run")
                .as_ptr()
                .add(source - kr.logical_start);
            let k0 = _mm256_loadu_ps(k);
            let k1 = _mm256_loadu_ps(k.add(8));
            let q0 = _mm256_set1_ps(qr0.values.get(step));
            let q1 = _mm256_set1_ps(qr1.values.get(step));
            let q2 = _mm256_set1_ps(qr2.values.get(step));
            let q3 = _mm256_set1_ps(qr3.values.get(step));
            c00 = _mm256_fmadd_ps(q0, k0, c00);
            c01 = _mm256_fmadd_ps(q0, k1, c01);
            c10 = _mm256_fmadd_ps(q1, k0, c10);
            c11 = _mm256_fmadd_ps(q1, k1, c11);
            c20 = _mm256_fmadd_ps(q2, k0, c20);
            c21 = _mm256_fmadd_ps(q2, k1, c21);
            c30 = _mm256_fmadd_ps(q3, k0, c30);
            c31 = _mm256_fmadd_ps(q3, k1, c31);
        }
    }
    let scale = _mm256_set1_ps(scale_scalar);
    for value in [
        &mut c00, &mut c01, &mut c10, &mut c11, &mut c20, &mut c21, &mut c30, &mut c31,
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
}

fn q_group_runs_synchronize<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    head: usize,
    query_tokens: [usize; 4],
) -> bool {
    let q0 = qkv.q_line(head, query_tokens[0]);
    let q1 = qkv.q_line(head, query_tokens[1]);
    let q2 = qkv.q_line(head, query_tokens[2]);
    let q3 = qkv.q_line(head, query_tokens[3]);
    let run_count = q0.1.run_count();
    q1.1.run_count() == run_count
        && q2.1.run_count() == run_count
        && q3.1.run_count() == run_count
        && (0..run_count).all(|run| {
            let r0 = q0.1.run_view(q0.0, run).unwrap();
            let r1 = q1.1.run_view(q1.0, run).unwrap();
            let r2 = q2.1.run_view(q2.0, run).unwrap();
            let r3 = q3.1.run_view(q3.0, run).unwrap();
            [r1, r2, r3]
                .into_iter()
                .all(|right| right.logical_start == r0.logical_start && right.len == r0.len)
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
    scale: f32,
    row: &mut [f32],
) {
    if start == end {
        return;
    }
    let (q_format, q_line) = qkv.q_line(head, query_token);
    q_line.visit_values(q_format, 0, qkv.lanes(), |lane, q_lane| {
        let (k_format, k_line) = qkv.k_line(head, page, lane);
        axpy_line(q_lane, k_format, k_line, start, end, &mut row[start..end]);
    });
    for score in &mut row[start..end] {
        *score *= scale;
    }
}

#[cfg(test)]
static QK_RUN_CHUNKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn qk_scores<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    query_start: usize,
    head: usize,
    page: usize,
    sources: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let queries = scores.len() / sources;
    let full_queries = queries / 4 * 4;
    let mut query = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        while query < full_queries {
            let query_tokens = [
                query_start + query,
                query_start + query + 1,
                query_start + query + 2,
                query_start + query + 3,
            ];
            if !q_group_runs_synchronize(qkv, head, query_tokens) {
                break;
            }
            let k0 = qkv.k_line(head, page, 0);
            for run_index in 0..k0.1.run_count() {
                let reference = k0.1.run_view(k0.0, run_index).unwrap();
                let run_start = reference.logical_start;
                let run_end = (run_start + reference.len).min(sources);
                if run_start >= run_end {
                    continue;
                }
                let vector_end = if let Some((start, end)) =
                    k_run_vector_bounds(qkv, head, page, run_index, sources)
                {
                    start + (end - start) / 16 * 16
                } else {
                    run_start
                };
                for source in (run_start..vector_end).step_by(16) {
                    #[cfg(test)]
                    QK_RUN_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    unsafe {
                        qk_avx2_4x16_run(
                            qkv,
                            query_tokens,
                            head,
                            page,
                            run_index,
                            source,
                            scale,
                            scores.as_mut_ptr().add(query * sources + source),
                            sources,
                        );
                    }
                }
                for local_query in query..query + 4 {
                    let row = &mut scores[local_query * sources..(local_query + 1) * sources];
                    qk_scalar_range(
                        qkv,
                        query_start + local_query,
                        head,
                        page,
                        vector_end,
                        run_end,
                        scale,
                        row,
                    );
                }
            }
            query += 4;
        }
    }

    for query in query..queries {
        let (q_format, q_line) = qkv.q_line(head, query_start + query);
        let row = &mut scores[query * sources..(query + 1) * sources];
        q_line.visit_values(q_format, 0, qkv.lanes(), |lane, q_lane| {
            let (k_format, k_line) = qkv.k_line(head, page, lane);
            axpy_line(q_lane, k_format, k_line, 0, sources, row);
        });
        for score in row {
            *score *= scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pv_avx2_4x16_run<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    weights: [&[f32]; 4],
    head: usize,
    page: usize,
    sources: usize,
    v_run_index: usize,
    lane: usize,
    output: *mut f32,
    output_stride: usize,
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
    for source in 0..sources {
        let (format, line) = qkv.v_line(head, page, source);
        let run = line.run_view(format, v_run_index).unwrap();
        let v = run
            .contiguous()
            .expect("4x16 dispatch checked the V run")
            .as_ptr()
            .add(lane - run.logical_start);
        let v0 = _mm256_loadu_ps(v);
        let v1 = _mm256_loadu_ps(v.add(8));
        let w0 = _mm256_set1_ps(weights[0][source]);
        let w1 = _mm256_set1_ps(weights[1][source]);
        let w2 = _mm256_set1_ps(weights[2][source]);
        let w3 = _mm256_set1_ps(weights[3][source]);
        c00 = _mm256_fmadd_ps(w0, v0, c00);
        c01 = _mm256_fmadd_ps(w0, v1, c01);
        c10 = _mm256_fmadd_ps(w1, v0, c10);
        c11 = _mm256_fmadd_ps(w1, v1, c11);
        c20 = _mm256_fmadd_ps(w2, v0, c20);
        c21 = _mm256_fmadd_ps(w2, v1, c21);
        c30 = _mm256_fmadd_ps(w3, v0, c30);
        c31 = _mm256_fmadd_ps(w3, v1, c31);
    }
    _mm256_storeu_ps(output, c00);
    _mm256_storeu_ps(output.add(8), c01);
    _mm256_storeu_ps(output.add(output_stride), c10);
    _mm256_storeu_ps(output.add(output_stride + 8), c11);
    _mm256_storeu_ps(output.add(2 * output_stride), c20);
    _mm256_storeu_ps(output.add(2 * output_stride + 8), c21);
    _mm256_storeu_ps(output.add(3 * output_stride), c30);
    _mm256_storeu_ps(output.add(3 * output_stride + 8), c31);
}

fn v_run_vector_bounds<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    head: usize,
    page: usize,
    sources: usize,
    run_index: usize,
) -> Option<(usize, usize)> {
    let first = qkv.v_line(head, page, 0);
    let reference = first.1.run_view(first.0, run_index)?;
    if reference.contiguous().is_none() {
        return None;
    }
    for source in 1..sources {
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
    sources: usize,
    lane_start: usize,
    lane_end: usize,
    values: &mut [f32],
) {
    if lane_start == lane_end {
        return;
    }
    let lanes = qkv.lanes();
    let output = &mut values[query * lanes + lane_start..query * lanes + lane_end];
    for source in 0..sources {
        let (format, line) = qkv.v_line(head, page, source);
        axpy_line(
            weights[query * sources + source],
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

fn weighted_values<const PAGE: usize>(
    qkv: &StaticPagedQkv<PAGE>,
    head: usize,
    page: usize,
    sources: usize,
    weights: &[f32],
    values: &mut [f32],
) {
    let lanes = qkv.lanes();
    let queries = weights.len() / sources;
    let full_queries = queries / 4 * 4;
    let mut query = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        while query < full_queries {
            let w = [
                &weights[query * sources..(query + 1) * sources],
                &weights[(query + 1) * sources..(query + 2) * sources],
                &weights[(query + 2) * sources..(query + 3) * sources],
                &weights[(query + 3) * sources..(query + 4) * sources],
            ];
            let first = qkv.v_line(head, page, 0);
            for run_index in 0..first.1.run_count() {
                let reference = first.1.run_view(first.0, run_index).unwrap();
                let run_start = reference.logical_start;
                let run_end = (run_start + reference.len).min(lanes);
                if run_start >= run_end {
                    continue;
                }
                let vector_end = if let Some((start, end)) =
                    v_run_vector_bounds(qkv, head, page, sources, run_index)
                {
                    start + (end.min(lanes) - start) / 16 * 16
                } else {
                    run_start
                };
                for lane in (run_start..vector_end).step_by(16) {
                    #[cfg(test)]
                    PV_RUN_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    unsafe {
                        pv_avx2_4x16_run(
                            qkv,
                            w,
                            head,
                            page,
                            sources,
                            run_index,
                            lane,
                            values.as_mut_ptr().add(query * lanes + lane),
                            lanes,
                        );
                    }
                }
                for local_query in query..query + 4 {
                    pv_scalar_range(
                        qkv,
                        weights,
                        local_query,
                        head,
                        page,
                        sources,
                        vector_end,
                        run_end,
                        values,
                    );
                }
            }
            query += 4;
        }
    }

    for query in query..queries {
        pv_scalar_range(qkv, weights, query, head, page, sources, 0, lanes, values);
    }
}

pub struct StaticPagedAttentionWorkspace {
    query_capacity: usize,
    page_capacity: usize,
    lanes: usize,
    scores: Vec<f32>,
    segment_maxima: Vec<f32>,
    segment_sums: Vec<f32>,
    segment_values: Vec<f32>,
    maxima: Vec<f32>,
    sums: Vec<f32>,
    values: Vec<f32>,
}

impl StaticPagedAttentionWorkspace {
    pub fn new(query_capacity: usize, page_capacity: usize, lanes: usize) -> Self {
        assert!(query_capacity > 0 && page_capacity > 0 && lanes > 0);
        Self {
            query_capacity,
            page_capacity,
            lanes,
            scores: vec![0.0; query_capacity * page_capacity],
            segment_maxima: vec![f32::NEG_INFINITY; query_capacity],
            segment_sums: vec![0.0; query_capacity],
            segment_values: vec![0.0; query_capacity * lanes],
            maxima: vec![f32::NEG_INFINITY; query_capacity],
            sums: vec![0.0; query_capacity],
            values: vec![0.0; query_capacity * lanes],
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
    let score_len = queries * sources;
    let value_len = queries * qkv.lanes();
    let scores = &mut workspace.scores[..score_len];
    scores.fill(0.0);
    let segment_maxima = &mut workspace.segment_maxima[..queries];
    segment_maxima.fill(f32::NEG_INFINITY);
    let segment_sums = &mut workspace.segment_sums[..queries];
    segment_sums.fill(0.0);
    let segment_values = &mut workspace.segment_values[..value_len];
    segment_values.fill(0.0);

    qk_scores(
        qkv,
        query_start,
        head,
        page,
        sources,
        1.0 / (qkv.lanes() as f32).sqrt(),
        scores,
    );
    let full_rectangle = rectangle_fully_attended(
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
        let row = &mut scores[query * sources..(query + 1) * sources];
        for (local_source, score) in row.iter_mut().enumerate() {
            if full_rectangle || attends(target, source_start + local_source, sinks, window) {
                segment_maxima[query] = segment_maxima[query].max(*score);
            } else {
                *score = f32::NEG_INFINITY;
            }
        }
        if !segment_maxima[query].is_finite() {
            continue;
        }
        any = true;
        for score in row {
            if score.is_finite() {
                *score = (*score - segment_maxima[query]).exp();
                segment_sums[query] += *score;
            } else {
                *score = 0.0;
            }
        }
    }
    if !any {
        return;
    }
    weighted_values(qkv, head, page, sources, scores, segment_values);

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
    relation: &StreamingSinkLayout,
    qkv: &StaticPagedQkv<PAGE>,
    query_start: usize,
    query_end: usize,
    kv_end: usize,
    sinks: usize,
    window: usize,
    output: &mut [f32],
    workspace: &mut StaticPagedAttentionWorkspace,
) {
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
                    workspace,
                );
            }
        };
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
                for &page in indexed_key_blocks(relation, query_start / QUERY_TILE) {
                    run_page(page as usize);
                }
            }
        }

        for query in 0..queries {
            assert!(workspace.sums[query] > 0.0);
            let inverse = workspace.sums[query].recip();
            let source = query * qkv.lanes()..(query + 1) * qkv.lanes();
            let destination = ((query_start + query) * qkv.heads() + head) * qkv.lanes();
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
pub fn static_paged_fused_attention_range_with_workspace<
    const QUERY_TILE: usize,
    const PAGE: usize,
>(
    traversal: OuterTraversal,
    _pool: &rayon::ThreadPool,
    relation: &StreamingSinkLayout,
    qkv: &StaticPagedQkv<PAGE>,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    output: &mut [f32],
    workspace: &mut StaticPagedAttentionWorkspace,
) -> f32 {
    assert!(QUERY_TILE > 0);
    assert!(first_target < end_target && end_target <= qkv.tokens());
    assert_eq!(PAGE, qkv.page_tokens());
    assert!(workspace.query_capacity >= QUERY_TILE);
    assert!(workspace.page_capacity >= qkv.page_tokens());
    assert_eq!(workspace.lanes, qkv.lanes());
    let row_width = qkv.heads() * qkv.lanes();
    assert_eq!(output.len(), qkv.tokens() * row_width);

    let mut start = first_target;
    while start < end_target {
        let query_tile_end = (start / QUERY_TILE + 1) * QUERY_TILE;
        let page_end = (start / qkv.page_tokens() + 1) * qkv.page_tokens();
        let end = end_target.min(query_tile_end).min(page_end);
        query_chunk::<QUERY_TILE, PAGE>(
            traversal, relation, qkv, start, end, end_target, sinks, window, output, workspace,
        );
        start = end;
    }
    output[first_target * row_width..end_target * row_width]
        .iter()
        .step_by(row_width)
        .sum()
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
    use crate::static_paged_qkv::{OperandLayout, QkvLayoutConfig};
    use crate::streaming_sink_attention::scalar_streaming_sink_attention;
    use numerical_layout::{DenseOrder, Layout};

    fn check_config(config: QkvLayoutConfig) {
        let (tokens, lanes, sinks, window) = (37, 13, 5, 11);
        let q: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.011).sin())
            .collect();
        let k: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.019).cos())
            .collect();
        let v: Vec<_> = (0..tokens * lanes)
            .map(|index| index as f32 * 0.003 - 0.4)
            .collect();
        let qkv =
            StaticPagedQkv::<7>::from_token_major_with_config(tokens, 1, lanes, &q, &k, &v, config);
        let relation = crate::streaming_sink_attention::streaming_sink_layout::<8, 7, 3>(
            tokens, sinks, window,
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let mut scalar = vec![0.0; tokens * lanes];
        scalar_streaming_sink_attention(&q, &k, &v, tokens, lanes, sinks, window, &mut scalar);
        let mut workspace = StaticPagedAttentionWorkspace::new(8, 7, lanes);

        for traversal in [
            OuterTraversal::Dense,
            OuterTraversal::MaskScanned,
            OuterTraversal::Indexed,
        ] {
            let mut actual = vec![f32::NAN; tokens * lanes];
            static_paged_fused_attention_range_with_workspace::<8, 7>(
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
                    (scalar[index] - actual[index]).abs() < 5.0e-5,
                    "traversal={traversal:?} index={index} scalar={} actual={}",
                    scalar[index],
                    actual[index]
                );
            }
        }
    }

    #[test]
    fn compiled_panel_kernel_matches_scalar_for_fast_and_awkward_orders() {
        check_config(QkvLayoutConfig::panelized(7, 13));
        check_config(QkvLayoutConfig::new(
            7,
            DenseOrder::Row,
            OperandLayout::new([2, 2], DenseOrder::Row, [4, 2], DenseOrder::Column),
            OperandLayout::new([2, 2], DenseOrder::Column, [3, 2], DenseOrder::Row),
            OperandLayout::new([2, 3], DenseOrder::Row, [5, 2], DenseOrder::Column),
        ));
    }

    #[test]
    fn reusable_workspace_handles_slack_tail_and_partial_range() {
        let (tokens, lanes, sinks, window) = (19, 17, 3, 7);
        let q: Vec<_> = (0..tokens * lanes)
            .map(|i| (i as f32 * 0.03).sin())
            .collect();
        let k: Vec<_> = (0..tokens * lanes)
            .map(|i| (i as f32 * 0.05).cos())
            .collect();
        let v: Vec<_> = (0..tokens * lanes).map(|i| i as f32 * 0.002).collect();
        let qkv = StaticPagedQkv::<6>::from_token_major_with_config(
            tokens,
            1,
            lanes,
            &q,
            &k,
            &v,
            QkvLayoutConfig::panelized(6, lanes),
        );
        let relation = crate::streaming_sink_attention::streaming_sink_layout::<5, 6, 3>(
            tokens, sinks, window,
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut expected = vec![0.0; tokens * lanes];
        scalar_streaming_sink_attention(&q, &k, &v, tokens, lanes, sinks, window, &mut expected);
        let mut actual = vec![f32::NAN; tokens * lanes];
        let mut workspace = StaticPagedAttentionWorkspace::new(5, 6, lanes);
        static_paged_fused_attention_range_with_workspace::<5, 6>(
            OuterTraversal::Indexed,
            &pool,
            &relation,
            &qkv,
            sinks,
            window,
            3,
            tokens,
            &mut actual,
            &mut workspace,
        );
        for index in 3 * lanes..tokens * lanes {
            assert!((expected[index] - actual[index]).abs() < 5.0e-5);
        }
    }

    #[test]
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
            let outer = layout.pages()[0].physical().outer.outer.logical_shape();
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
        PV_RUN_CHUNKS.store(0, std::sync::atomic::Ordering::Relaxed);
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
            assert!(PV_RUN_CHUNKS.load(std::sync::atomic::Ordering::Relaxed) > 0);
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
