use crate::dense_kernels::{panel_axpy, panel_dot, sgemm, Transpose};
use numerical_layout::{Csr, Dense, Layout, Nest, StaticPaged, Tiled};
use rayon::prelude::*;

pub const DEFAULT_QUERY_TILE: usize = 64;
pub const DEFAULT_KEY_TILE: usize = 128;
pub const DEFAULT_PAGE_QUERY_TILES: usize = 16;

pub type StreamingSinkPage = Nest<Csr, Tiled<Dense<2>, 2>, 2>;
pub type StreamingSinkLayout = StaticPaged<StreamingSinkPage, 2>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OuterTraversal {
    /// Calculate every KV tile and apply the element mask afterward.
    Dense,
    /// Scan the element mask before calculating a tile, as ggml does.
    MaskScanned,
    /// Visit only KV tiles named by the sparse outer layout.
    Indexed,
}

pub struct FlatAttentionWorkspace {
    query_tile: usize,
    key_tile: usize,
    block_capacity: usize,
    maxima: Vec<f32>,
    denominators: Vec<f32>,
    scores: Vec<f32>,
}

impl FlatAttentionWorkspace {
    pub fn new(tokens: usize, query_tile: usize, key_tile: usize) -> Self {
        assert!(tokens > 0 && query_tile > 0 && key_tile > 0);
        let block_capacity = tokens.div_ceil(query_tile);
        Self {
            query_tile,
            key_tile,
            block_capacity,
            maxima: vec![f32::NEG_INFINITY; block_capacity * query_tile],
            denominators: vec![0.0; block_capacity * query_tile],
            scores: vec![0.0; block_capacity * query_tile * key_tile],
        }
    }
}

pub fn streaming_sink_layout<
    const QUERY_TILE: usize,
    const KEY_TILE: usize,
    const PAGE_QUERY_TILES: usize,
>(
    tokens: usize,
    sinks: usize,
    window: usize,
) -> StreamingSinkLayout {
    assert!(QUERY_TILE > 0 && KEY_TILE > 0 && PAGE_QUERY_TILES > 0);
    assert!(tokens > 0 && window > 0);
    let block_rows = tokens.div_ceil(QUERY_TILE);
    let block_columns = tokens.div_ceil(KEY_TILE);
    let mut pages = Vec::with_capacity(block_rows.div_ceil(PAGE_QUERY_TILES));

    for first_block_row in (0..block_rows).step_by(PAGE_QUERY_TILES) {
        let page_block_rows = (block_rows - first_block_row).min(PAGE_QUERY_TILES);
        let mut row_ptr = Vec::with_capacity(page_block_rows + 1);
        let mut col_idx = Vec::new();
        row_ptr.push(0);

        for local_block_row in 0..page_block_rows {
            let block_row = first_block_row + local_block_row;
            let first_target = block_row * QUERY_TILE;
            let last_target = (first_target + QUERY_TILE).min(tokens) - 1;
            let sink_end = sinks.min(tokens);
            let recent_start = (first_target + 1).saturating_sub(window);
            let mut previous = None;

            let mut append_blocks = |start: usize, end: usize| {
                if start >= end {
                    return;
                }
                for block in start / KEY_TILE..(end - 1) / KEY_TILE + 1 {
                    let block = u32::try_from(block).expect("key-block index exceeds u32");
                    if previous != Some(block) {
                        col_idx.push(block);
                        previous = Some(block);
                    }
                }
            };

            append_blocks(0, sink_end.min(last_target + 1));
            append_blocks(recent_start.max(sink_end), last_target + 1);
            row_ptr.push(u32::try_from(col_idx.len()).expect("tile count exceeds u32"));
        }

        let outer = Csr::new(
            u32::try_from(page_block_rows).expect("query-block count exceeds u32"),
            u32::try_from(block_columns).expect("key-block count exceeds u32"),
            row_ptr,
            col_idx,
        )
        .expect("streaming/sink tile construction must produce canonical CSR");
        let inner = Dense::row([KEY_TILE, QUERY_TILE]);
        pages.push(Nest::new(outer, Tiled::new(inner)));
    }

    StaticPaged::new(pages).expect("query pages must have a common tiled row layout")
}

fn block_rows(layout: &StreamingSinkLayout) -> usize {
    layout.block_extent()[1]
}

pub(crate) fn indexed_key_blocks(layout: &StreamingSinkLayout, block_row: usize) -> &[u32] {
    let mut local_block_row = block_row;
    for page in layout.pages() {
        let rows = page.outer.rows as usize;
        if local_block_row < rows {
            let start = page.outer.row_ptr[local_block_row] as usize;
            let end = page.outer.row_ptr[local_block_row + 1] as usize;
            return &page.outer.col_idx[start..end];
        }
        local_block_row -= rows;
    }
    panic!("query-block row exceeds paged layout")
}

pub fn exact_edges(tokens: usize, sinks: usize, window: usize) -> usize {
    (0..tokens)
        .map(|target| {
            let end = target + 1;
            let sink_end = sinks.min(end);
            let recent_start = end.saturating_sub(window);
            let overlap = sink_end.saturating_sub(recent_start);
            sink_end + (end - recent_start) - overlap
        })
        .sum()
}

pub fn evaluated_slots<const QUERY_TILE: usize, const KEY_TILE: usize>(
    layout: &StreamingSinkLayout,
    tokens: usize,
) -> usize {
    (0..block_rows(layout))
        .map(|block_row| {
            let query_count = (tokens - block_row * QUERY_TILE).min(QUERY_TILE);
            indexed_key_blocks(layout, block_row)
                .iter()
                .map(|&column| {
                    let source = column as usize * KEY_TILE;
                    query_count * (tokens - source).min(KEY_TILE)
                })
                .sum::<usize>()
        })
        .sum()
}

#[inline]
pub(crate) fn attends(target: usize, source: usize, sinks: usize, window: usize) -> bool {
    source <= target && (source < sinks || source >= (target + 1).saturating_sub(window))
}

/// Whether every edge in the rectangular query×source tile is live.
///
/// The causal condition is tightest at the earliest query. The recent-window
/// condition is tightest at the latest query; together with the sink prefix it
/// covers the whole source interval exactly in the three cases below.
pub(crate) fn rectangle_fully_attended(
    query_start: usize,
    query_end: usize,
    source_start: usize,
    source_end: usize,
    sinks: usize,
    window: usize,
) -> bool {
    if query_start >= query_end || source_start >= source_end {
        return false;
    }
    let causal = source_end <= query_start.saturating_add(1);
    let recent_start = query_end.saturating_sub(window);
    let visible = source_end <= sinks || source_start >= recent_start || sinks >= recent_start;
    causal && visible
}

struct AttentionPartial {
    maximum: f32,
    denominator: f32,
    output: Vec<f32>,
}

impl AttentionPartial {
    fn combine(mut self, other: Self) -> Self {
        let maximum = self.maximum.max(other.maximum);
        let self_scale = (self.maximum - maximum).exp();
        let other_scale = (other.maximum - maximum).exp();
        self.denominator = self.denominator * self_scale + other.denominator * other_scale;
        for (left, right) in self.output.iter_mut().zip(other.output) {
            *left = *left * self_scale + right * other_scale;
        }
        self.maximum = maximum;
        self
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_tile_partial<const KEY_TILE: usize>(
    target: usize,
    column_block: u32,
    query: &[f32],
    k: &[f32],
    v: &[f32],
    kv_end: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
) -> Option<AttentionPartial> {
    let first_source = column_block as usize * KEY_TILE;
    let end_source = (first_source + KEY_TILE).min(kv_end);
    let scale = 1.0 / (lanes as f32).sqrt();
    let mut maximum = f32::NEG_INFINITY;
    let mut denominator = 0.0f32;
    let mut output = vec![0.0f32; lanes];

    for source in first_source..end_source {
        if !attends(target, source, sinks, window) {
            continue;
        }
        let score = scale * panel_dot(query, &k[source * lanes..(source + 1) * lanes]);
        if score > maximum {
            let previous_scale = (maximum - score).exp();
            for value in &mut output {
                *value *= previous_scale;
            }
            denominator *= previous_scale;
            maximum = score;
            denominator += 1.0;
            panel_axpy(1.0, &v[source * lanes..(source + 1) * lanes], &mut output);
        } else {
            let weight = (score - maximum).exp();
            denominator += weight;
            panel_axpy(
                weight,
                &v[source * lanes..(source + 1) * lanes],
                &mut output,
            );
        }
    }

    maximum.is_finite().then_some(AttentionPartial {
        maximum,
        denominator,
        output,
    })
}

pub fn scalar_streaming_sink_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    output: &mut [f32],
) -> f32 {
    output.fill(0.0);
    let scale = 1.0 / (lanes as f32).sqrt();
    for target in 0..tokens {
        let end = target + 1;
        let sink_end = sinks.min(end);
        let recent_start = end.saturating_sub(window).max(sink_end);
        let query = &q[target * lanes..(target + 1) * lanes];

        let mut maximum = f32::NEG_INFINITY;
        for source in (0..sink_end).chain(recent_start..end) {
            maximum =
                maximum.max(scale * panel_dot(query, &k[source * lanes..(source + 1) * lanes]));
        }

        let mut denominator = 0.0f32;
        let destination = &mut output[target * lanes..(target + 1) * lanes];
        for source in (0..sink_end).chain(recent_start..end) {
            let score = scale * panel_dot(query, &k[source * lanes..(source + 1) * lanes]);
            let weight = (score - maximum).exp();
            denominator += weight;
            panel_axpy(
                weight,
                &v[source * lanes..(source + 1) * lanes],
                destination,
            );
        }
        for value in destination {
            *value /= denominator;
        }
    }
    output.iter().step_by(lanes).sum()
}

fn tile_contains_live_edge<const KEY_TILE: usize>(
    column_block: u32,
    first_target: usize,
    end_target: usize,
    kv_end: usize,
    sinks: usize,
    window: usize,
) -> bool {
    let first_source = column_block as usize * KEY_TILE;
    let end_source = (first_source + KEY_TILE).min(kv_end);
    (first_target..end_target).any(|target| {
        (first_source..end_source).any(|source| attends(target, source, sinks, window))
    })
}

#[allow(clippy::too_many_arguments)]
fn accumulate_key_tile<const KEY_TILE: usize>(
    column_block: u32,
    query: &[f32],
    k: &[f32],
    v: &[f32],
    kv_end: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    active_first_target: usize,
    query_count: usize,
    scale: f32,
    scores: &mut [f32],
    maxima: &mut [f32],
    denominators: &mut [f32],
    destination: &mut [f32],
) {
    let first_source = column_block as usize * KEY_TILE;
    let key_count = (kv_end - first_source).min(KEY_TILE);
    let score_tile = &mut scores[..query_count * key_count];
    sgemm(
        Transpose::No,
        Transpose::Yes,
        query_count,
        key_count,
        lanes,
        scale,
        query,
        &k[first_source * lanes..(first_source + key_count) * lanes],
        0.0,
        score_tile,
    );

    for query_row in 0..query_count {
        let target = active_first_target + query_row;
        let row = &mut score_tile[query_row * key_count..(query_row + 1) * key_count];
        let mut block_maximum = f32::NEG_INFINITY;
        for (source_offset, score) in row.iter_mut().enumerate() {
            let source = first_source + source_offset;
            if attends(target, source, sinks, window) {
                block_maximum = block_maximum.max(*score);
            } else {
                *score = f32::NEG_INFINITY;
            }
        }
        if !block_maximum.is_finite() {
            row.fill(0.0);
            continue;
        }

        let previous_maximum = maxima[query_row];
        let next_maximum = previous_maximum.max(block_maximum);
        let previous_scale = if previous_maximum.is_finite() {
            (previous_maximum - next_maximum).exp()
        } else {
            0.0
        };
        maxima[query_row] = next_maximum;
        denominators[query_row] *= previous_scale;
        let output_row = &mut destination[query_row * lanes..(query_row + 1) * lanes];
        for value in output_row {
            *value *= previous_scale;
        }
        for score in row {
            if score.is_finite() {
                *score = (*score - next_maximum).exp();
                denominators[query_row] += *score;
            } else {
                *score = 0.0;
            }
        }
    }

    sgemm(
        Transpose::No,
        Transpose::No,
        query_count,
        lanes,
        key_count,
        1.0,
        score_tile,
        &v[first_source * lanes..(first_source + key_count) * lanes],
        1.0,
        destination,
    );
}

#[allow(clippy::too_many_arguments)]
fn tiled_block_rows_with_scratch<const QUERY_TILE: usize, const KEY_TILE: usize>(
    traversal: OuterTraversal,
    layout: &StreamingSinkLayout,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    first_block_row: usize,
    block_rows: usize,
    output: &mut [f32],
    maxima_scratch: &mut [f32],
    denominators_scratch: &mut [f32],
    scores_scratch: &mut [f32],
) {
    assert_eq!(maxima_scratch.len(), block_rows * QUERY_TILE);
    assert_eq!(denominators_scratch.len(), block_rows * QUERY_TILE);
    assert_eq!(scores_scratch.len(), block_rows * QUERY_TILE * KEY_TILE);
    let scale = 1.0 / (lanes as f32).sqrt();
    for relative_block_row in 0..block_rows {
        let block_row = first_block_row + relative_block_row;
        let tile_first_target = block_row * QUERY_TILE;
        let tile_end_target = (tile_first_target + QUERY_TILE).min(tokens);
        let active_first_target = tile_first_target.max(first_target);
        let active_end_target = tile_end_target.min(end_target);
        if active_first_target >= active_end_target {
            continue;
        }
        let query_offset = active_first_target - tile_first_target;
        let query_count = active_end_target - active_first_target;
        let output_start = (relative_block_row * QUERY_TILE + query_offset) * lanes;
        let destination = &mut output[output_start..output_start + query_count * lanes];
        destination.fill(0.0);
        let query = &q[active_first_target * lanes..active_end_target * lanes];
        let scratch_start = relative_block_row * QUERY_TILE;
        let maxima = &mut maxima_scratch[scratch_start..scratch_start + query_count];
        let denominators = &mut denominators_scratch[scratch_start..scratch_start + query_count];
        let score_start = relative_block_row * QUERY_TILE * KEY_TILE;
        let scores = &mut scores_scratch[score_start..score_start + query_count * KEY_TILE];
        maxima.fill(f32::NEG_INFINITY);
        denominators.fill(0.0);

        let mut calculate = |column_block| {
            accumulate_key_tile::<KEY_TILE>(
                column_block,
                query,
                k,
                v,
                end_target,
                lanes,
                sinks,
                window,
                active_first_target,
                query_count,
                scale,
                scores,
                maxima,
                denominators,
                destination,
            );
        };
        match traversal {
            OuterTraversal::Dense => {
                for column_block in 0..end_target.div_ceil(KEY_TILE) as u32 {
                    calculate(column_block);
                }
            }
            OuterTraversal::MaskScanned => {
                for column_block in 0..end_target.div_ceil(KEY_TILE) as u32 {
                    if tile_contains_live_edge::<KEY_TILE>(
                        column_block,
                        active_first_target,
                        active_end_target,
                        end_target,
                        sinks,
                        window,
                    ) {
                        calculate(column_block);
                    }
                }
            }
            OuterTraversal::Indexed => {
                for &column_block in indexed_key_blocks(layout, block_row) {
                    if column_block as usize * KEY_TILE < end_target {
                        calculate(column_block);
                    }
                }
            }
        }

        for query_row in 0..query_count {
            let denominator = denominators[query_row];
            for value in &mut destination[query_row * lanes..(query_row + 1) * lanes] {
                *value /= denominator;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tiled_block_rows<const QUERY_TILE: usize, const KEY_TILE: usize>(
    traversal: OuterTraversal,
    layout: &StreamingSinkLayout,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    first_block_row: usize,
    block_rows: usize,
    output: &mut [f32],
) {
    let mut maxima = vec![f32::NEG_INFINITY; block_rows * QUERY_TILE];
    let mut denominators = vec![0.0; block_rows * QUERY_TILE];
    let mut scores = vec![0.0; block_rows * QUERY_TILE * KEY_TILE];
    tiled_block_rows_with_scratch::<QUERY_TILE, KEY_TILE>(
        traversal,
        layout,
        q,
        k,
        v,
        tokens,
        lanes,
        sinks,
        window,
        first_target,
        end_target,
        first_block_row,
        block_rows,
        output,
        &mut maxima,
        &mut denominators,
        &mut scores,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn tiled_streaming_sink_attention<const QUERY_TILE: usize, const KEY_TILE: usize>(
    layout: &StreamingSinkLayout,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    threads: usize,
    output: &mut [f32],
) -> f32 {
    tiled_streaming_sink_attention_range::<QUERY_TILE, KEY_TILE>(
        layout, q, k, v, tokens, lanes, sinks, window, 0, tokens, threads, output,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn tiled_streaming_sink_attention_range<const QUERY_TILE: usize, const KEY_TILE: usize>(
    layout: &StreamingSinkLayout,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    threads: usize,
    output: &mut [f32],
) -> f32 {
    tiled_streaming_sink_attention_range_with_traversal::<QUERY_TILE, KEY_TILE>(
        OuterTraversal::Indexed,
        layout,
        q,
        k,
        v,
        tokens,
        lanes,
        sinks,
        window,
        first_target,
        end_target,
        threads,
        output,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn tiled_streaming_sink_attention_range_with_traversal<
    const QUERY_TILE: usize,
    const KEY_TILE: usize,
>(
    traversal: OuterTraversal,
    layout: &StreamingSinkLayout,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    threads: usize,
    output: &mut [f32],
) -> f32 {
    assert!(threads > 0);
    assert!(first_target < end_target && end_target <= tokens);
    assert_eq!(output.len(), tokens * lanes);
    let first_block_row = first_target / QUERY_TILE;
    let end_block_row = end_target.div_ceil(QUERY_TILE);
    let range_block_rows = end_block_row - first_block_row;
    let block_rows_per_thread = range_block_rows.div_ceil(threads);
    let output_tokens_per_thread = block_rows_per_thread * QUERY_TILE;
    let output_region_start = first_block_row * QUERY_TILE * lanes;
    let output_region_end = (end_block_row * QUERY_TILE).min(tokens) * lanes;
    std::thread::scope(|scope| {
        for (worker, output_chunk) in output[output_region_start..output_region_end]
            .chunks_mut(output_tokens_per_thread * lanes)
            .enumerate()
        {
            let worker_first_block_row = first_block_row + worker * block_rows_per_thread;
            let worker_block_rows =
                (end_block_row - worker_first_block_row).min(block_rows_per_thread);
            scope.spawn(move || {
                tiled_block_rows::<QUERY_TILE, KEY_TILE>(
                    traversal,
                    layout,
                    q,
                    k,
                    v,
                    tokens,
                    lanes,
                    sinks,
                    window,
                    first_target,
                    end_target,
                    worker_first_block_row,
                    worker_block_rows,
                    output_chunk,
                )
            });
        }
    });
    output[first_target * lanes..end_target * lanes]
        .iter()
        .step_by(lanes)
        .sum()
}

#[allow(clippy::too_many_arguments)]
pub fn tiled_streaming_sink_attention_range_in_pool<
    const QUERY_TILE: usize,
    const KEY_TILE: usize,
>(
    pool: &rayon::ThreadPool,
    layout: &StreamingSinkLayout,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    output: &mut [f32],
) -> f32 {
    tiled_streaming_sink_attention_range_in_pool_with_traversal::<QUERY_TILE, KEY_TILE>(
        OuterTraversal::Indexed,
        pool,
        layout,
        q,
        k,
        v,
        tokens,
        lanes,
        sinks,
        window,
        first_target,
        end_target,
        output,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn tiled_streaming_sink_attention_range_in_pool_with_traversal<
    const QUERY_TILE: usize,
    const KEY_TILE: usize,
>(
    traversal: OuterTraversal,
    pool: &rayon::ThreadPool,
    layout: &StreamingSinkLayout,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    output: &mut [f32],
) -> f32 {
    assert!(first_target < end_target && end_target <= tokens);
    assert_eq!(output.len(), tokens * lanes);

    if end_target - first_target < QUERY_TILE {
        pool.install(|| {
            output[first_target * lanes..end_target * lanes]
                .par_chunks_mut(lanes)
                .enumerate()
                .for_each(|(relative_target, destination)| {
                    let target = first_target + relative_target;
                    let query = &q[target * lanes..(target + 1) * lanes];
                    let block_row = target / QUERY_TILE;
                    let calculate = |column_block| {
                        attention_tile_partial::<KEY_TILE>(
                            target,
                            column_block,
                            query,
                            k,
                            v,
                            end_target,
                            lanes,
                            sinks,
                            window,
                        )
                    };
                    let partial = match traversal {
                        OuterTraversal::Dense => (0..end_target.div_ceil(KEY_TILE) as u32)
                            .into_par_iter()
                            .filter_map(calculate)
                            .reduce_with(AttentionPartial::combine),
                        OuterTraversal::MaskScanned => (0..end_target.div_ceil(KEY_TILE) as u32)
                            .into_par_iter()
                            .filter(|&column_block| {
                                tile_contains_live_edge::<KEY_TILE>(
                                    column_block,
                                    target,
                                    target + 1,
                                    end_target,
                                    sinks,
                                    window,
                                )
                            })
                            .filter_map(calculate)
                            .reduce_with(AttentionPartial::combine),
                        OuterTraversal::Indexed => indexed_key_blocks(layout, block_row)
                            .par_iter()
                            .filter(|&&column_block| column_block as usize * KEY_TILE < end_target)
                            .filter_map(|&column_block| {
                                attention_tile_partial::<KEY_TILE>(
                                    target,
                                    column_block,
                                    query,
                                    k,
                                    v,
                                    end_target,
                                    lanes,
                                    sinks,
                                    window,
                                )
                            })
                            .reduce_with(AttentionPartial::combine),
                    }
                    .expect("every query attends to at least itself");
                    for (result, accumulated) in destination.iter_mut().zip(partial.output) {
                        *result = accumulated / partial.denominator;
                    }
                });
        });
    } else {
        let first_block_row = first_target / QUERY_TILE;
        let end_block_row = end_target.div_ceil(QUERY_TILE);
        let range_block_rows = end_block_row - first_block_row;
        let block_rows_per_worker = range_block_rows.div_ceil(pool.current_num_threads());
        let output_tokens_per_worker = block_rows_per_worker * QUERY_TILE;
        let output_region_start = first_block_row * QUERY_TILE * lanes;
        let output_region_end = (end_block_row * QUERY_TILE).min(tokens) * lanes;
        pool.install(|| {
            output[output_region_start..output_region_end]
                .par_chunks_mut(output_tokens_per_worker * lanes)
                .enumerate()
                .for_each(|(worker, output_chunk)| {
                    let worker_first_block_row = first_block_row + worker * block_rows_per_worker;
                    let worker_block_rows =
                        (end_block_row - worker_first_block_row).min(block_rows_per_worker);
                    tiled_block_rows::<QUERY_TILE, KEY_TILE>(
                        traversal,
                        layout,
                        q,
                        k,
                        v,
                        tokens,
                        lanes,
                        sinks,
                        window,
                        first_target,
                        end_target,
                        worker_first_block_row,
                        worker_block_rows,
                        output_chunk,
                    );
                });
        });
    }

    output[first_target * lanes..end_target * lanes]
        .iter()
        .step_by(lanes)
        .sum()
}

#[allow(clippy::too_many_arguments)]
pub fn tiled_streaming_sink_attention_range_in_pool_with_workspace<
    const QUERY_TILE: usize,
    const KEY_TILE: usize,
>(
    traversal: OuterTraversal,
    pool: &rayon::ThreadPool,
    layout: &StreamingSinkLayout,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
    first_target: usize,
    end_target: usize,
    output: &mut [f32],
    workspace: &mut FlatAttentionWorkspace,
) -> f32 {
    assert!(first_target < end_target && end_target <= tokens);
    assert_eq!(q.len(), tokens * lanes);
    assert_eq!(k.len(), tokens * lanes);
    assert_eq!(v.len(), tokens * lanes);
    assert_eq!(output.len(), tokens * lanes);
    assert_eq!(workspace.query_tile, QUERY_TILE);
    assert_eq!(workspace.key_tile, KEY_TILE);
    assert!(workspace.block_capacity >= tokens.div_ceil(QUERY_TILE));

    let first_block_row = first_target / QUERY_TILE;
    let end_block_row = end_target.div_ceil(QUERY_TILE);
    let range_block_rows = end_block_row - first_block_row;
    let block_rows_per_worker = range_block_rows.div_ceil(pool.current_num_threads());
    let output_tokens_per_worker = block_rows_per_worker * QUERY_TILE;
    let output_region_start = first_block_row * QUERY_TILE * lanes;
    let output_region_end = (end_block_row * QUERY_TILE).min(tokens) * lanes;
    let scratch_queries = range_block_rows * QUERY_TILE;
    let scratch_scores = scratch_queries * KEY_TILE;

    pool.install(|| {
        output[output_region_start..output_region_end]
            .par_chunks_mut(output_tokens_per_worker * lanes)
            .zip(
                workspace.maxima[..scratch_queries]
                    .par_chunks_mut(block_rows_per_worker * QUERY_TILE),
            )
            .zip(
                workspace.denominators[..scratch_queries]
                    .par_chunks_mut(block_rows_per_worker * QUERY_TILE),
            )
            .zip(
                workspace.scores[..scratch_scores]
                    .par_chunks_mut(block_rows_per_worker * QUERY_TILE * KEY_TILE),
            )
            .enumerate()
            .for_each(
                |(worker, (((output_chunk, maxima), denominators), scores))| {
                    let worker_first_block_row = first_block_row + worker * block_rows_per_worker;
                    let worker_block_rows =
                        (end_block_row - worker_first_block_row).min(block_rows_per_worker);
                    tiled_block_rows_with_scratch::<QUERY_TILE, KEY_TILE>(
                        traversal,
                        layout,
                        q,
                        k,
                        v,
                        tokens,
                        lanes,
                        sinks,
                        window,
                        first_target,
                        end_target,
                        worker_first_block_row,
                        worker_block_rows,
                        output_chunk,
                        maxima,
                        denominators,
                        scores,
                    );
                },
            );
    });

    output[first_target * lanes..end_target * lanes]
        .iter()
        .step_by(lanes)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_matches_scalar_streaming_sink_attention() {
        let (tokens, lanes, sinks, window) = (37, 11, 5, 13);
        let q: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.013).sin())
            .collect();
        let k: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.017).cos())
            .collect();
        let v: Vec<_> = (0..tokens * lanes)
            .map(|index| index as f32 * 0.007 - 0.8)
            .collect();
        let mut scalar = vec![0.0; tokens * lanes];
        let mut tiled = vec![0.0; tokens * lanes];
        scalar_streaming_sink_attention(&q, &k, &v, tokens, lanes, sinks, window, &mut scalar);
        let layout = streaming_sink_layout::<8, 7, 3>(tokens, sinks, window);
        tiled_streaming_sink_attention::<8, 7>(
            &layout, &q, &k, &v, tokens, lanes, sinks, window, 3, &mut tiled,
        );
        for (index, (&scalar, &tiled)) in scalar.iter().zip(&tiled).enumerate() {
            assert!(
                (scalar - tiled).abs() < 2.0e-5,
                "index={index} scalar={scalar} tiled={tiled}"
            );
        }
    }

    #[test]
    fn exact_edge_count_matches_the_predicate() {
        let layout = streaming_sink_layout::<8, 7, 3>(37, 5, 13);
        let counted = (0..37)
            .flat_map(|target| (0..37).map(move |source| (target, source)))
            .filter(|&(target, source)| attends(target, source, 5, 13))
            .count();
        assert_eq!(exact_edges(37, 5, 13), counted);
        assert!(evaluated_slots::<8, 7>(&layout, 37) >= counted);
        assert!(layout
            .pages()
            .iter()
            .all(|page| page.inner.logical_shape() == [7, 8]));
        assert_eq!(layout.block_extent(), [6, 5]);
    }

    #[test]
    fn full_rectangle_classifier_matches_exhaustive_edges() {
        for tokens in 1..12 {
            for sinks in 0..=tokens {
                for window in 1..=tokens + 2 {
                    for query_start in 0..tokens {
                        for query_end in query_start + 1..=tokens {
                            for source_start in 0..tokens {
                                for source_end in source_start + 1..=tokens {
                                    let exhaustive = (query_start..query_end).all(|target| {
                                        (source_start..source_end)
                                            .all(|source| attends(target, source, sinks, window))
                                    });
                                    assert_eq!(
                                        rectangle_fully_attended(
                                            query_start,
                                            query_end,
                                            source_start,
                                            source_end,
                                            sinks,
                                            window,
                                        ),
                                        exhaustive,
                                        "tokens={tokens} sinks={sinks} window={window} \
                                         queries={query_start}..{query_end} \
                                         sources={source_start}..{source_end}",
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ranged_tiled_attention_matches_the_same_scalar_rows() {
        let (tokens, lanes, sinks, window) = (83, 13, 7, 19);
        let q: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.011).sin())
            .collect();
        let k: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.019).cos())
            .collect();
        let v: Vec<_> = (0..tokens * lanes)
            .map(|index| index as f32 * 0.003 - 0.4)
            .collect();
        let layout = streaming_sink_layout::<8, 7, 3>(tokens, sinks, window);
        let mut scalar = vec![0.0; tokens * lanes];
        scalar_streaming_sink_attention(&q, &k, &v, tokens, lanes, sinks, window, &mut scalar);

        for (first, end) in [(0, 1), (3, 17), (17, 64), (63, 83)] {
            let mut ranged = vec![f32::NAN; tokens * lanes];
            tiled_streaming_sink_attention_range::<8, 7>(
                &layout,
                &q,
                &k,
                &v,
                tokens,
                lanes,
                sinks,
                window,
                first,
                end,
                3,
                &mut ranged,
            );
            for index in first * lanes..end * lanes {
                assert!(
                    (scalar[index] - ranged[index]).abs() < 2.0e-5,
                    "range={first}..{end} index={index} scalar={} tiled={}",
                    scalar[index],
                    ranged[index]
                );
            }
        }
    }

    #[test]
    fn pooled_hybrid_attention_matches_the_same_scalar_rows() {
        let (tokens, lanes, sinks, window) = (83, 13, 7, 19);
        let q: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.011).sin())
            .collect();
        let k: Vec<_> = (0..tokens * lanes)
            .map(|index| (index as f32 * 0.019).cos())
            .collect();
        let v: Vec<_> = (0..tokens * lanes)
            .map(|index| index as f32 * 0.003 - 0.4)
            .collect();
        let layout = streaming_sink_layout::<8, 7, 3>(tokens, sinks, window);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("test thread pool");
        let mut scalar = vec![0.0; tokens * lanes];
        scalar_streaming_sink_attention(&q, &k, &v, tokens, lanes, sinks, window, &mut scalar);

        for traversal in [
            OuterTraversal::Dense,
            OuterTraversal::MaskScanned,
            OuterTraversal::Indexed,
        ] {
            let mut workspace = FlatAttentionWorkspace::new(tokens, 8, 7);
            // Both sides of the hybrid cutoff, including unaligned query-tile boundaries.
            for (first, end) in [(0, 1), (3, 7), (3, 17), (17, 64), (63, 83)] {
                let mut ranged = vec![f32::NAN; tokens * lanes];
                tiled_streaming_sink_attention_range_in_pool_with_traversal::<8, 7>(
                    traversal,
                    &pool,
                    &layout,
                    &q,
                    &k,
                    &v,
                    tokens,
                    lanes,
                    sinks,
                    window,
                    first,
                    end,
                    &mut ranged,
                );
                for index in first * lanes..end * lanes {
                    assert!(
                        (scalar[index] - ranged[index]).abs() < 2.0e-5,
                        "traversal={traversal:?} range={first}..{end} index={index} scalar={} pooled={}",
                        scalar[index],
                        ranged[index]
                    );
                }

                let mut workspace_ranged = vec![f32::NAN; tokens * lanes];
                tiled_streaming_sink_attention_range_in_pool_with_workspace::<8, 7>(
                    traversal,
                    &pool,
                    &layout,
                    &q,
                    &k,
                    &v,
                    tokens,
                    lanes,
                    sinks,
                    window,
                    first,
                    end,
                    &mut workspace_ranged,
                    &mut workspace,
                );
                for index in first * lanes..end * lanes {
                    assert!(
                        (scalar[index] - workspace_ranged[index]).abs() < 2.0e-5,
                        "traversal={traversal:?} range={first}..{end} index={index} \
                         scalar={} workspace={}",
                        scalar[index],
                        workspace_ranged[index]
                    );
                }
            }
        }
    }
}
