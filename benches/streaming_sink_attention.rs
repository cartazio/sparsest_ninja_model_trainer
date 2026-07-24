mod support;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use numerical_layout::DenseOrder;
use sparsest_ninja_model_trainer::static_paged_attention::{
    static_paged_fused_attention_range_with_workspace, StaticPagedAttentionWorkspace,
};
use sparsest_ninja_model_trainer::static_paged_qkv::{
    OperandLayout, QkvLayoutConfig, StaticPagedQkv,
};
use sparsest_ninja_model_trainer::streaming_sink_attention::{
    exact_edges, scalar_streaming_sink_attention, streaming_sink_layout,
    tiled_streaming_sink_attention_range_in_pool_with_traversal,
    tiled_streaming_sink_attention_range_in_pool_with_workspace, FlatAttentionWorkspace,
    OuterTraversal, DEFAULT_KEY_TILE, DEFAULT_PAGE_QUERY_TILES, DEFAULT_QUERY_TILE,
};
use std::hint::black_box;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Duration;
use support::attention_contract::{
    append_schedules, flat_schedule_work, layout_schedule_work, schedules_contract,
    token_attention_fixture, write_fixture_bundle, write_schedule_jsonl, AppendSchedule,
    CaseContract, Manifest, TraversalContract,
};

const LANES: usize = 128;
const SINKS: usize = 128;
const WINDOW: usize = 2_048;
const MICRO_MR: usize = 6;
const MICRO_NR: usize = 16;
const QK_KC: usize = 16;
const PV_KC: usize = 16;

struct AdmissionAllocator;
static COUNT_ALLOCATIONS: AtomicBool = AtomicBool::new(false);
static ALLOCATION_CALLS: AtomicU64 = AtomicU64::new(0);

unsafe impl std::alloc::GlobalAlloc for AdmissionAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Relaxed) {
            ALLOCATION_CALLS.fetch_add(1, Relaxed);
        }
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Relaxed) {
            ALLOCATION_CALLS.fetch_add(1, Relaxed);
        }
        unsafe { std::alloc::System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(
        &self,
        pointer: *mut u8,
        layout: std::alloc::Layout,
        new_size: usize,
    ) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Relaxed) {
            ALLOCATION_CALLS.fetch_add(1, Relaxed);
        }
        unsafe { std::alloc::System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: AdmissionAllocator = AdmissionAllocator;
struct AttentionFixture {
    tokens: usize,
    sinks: usize,
    window: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    output: Vec<f32>,
    workspace: FlatAttentionWorkspace,
    layout: sparsest_ninja_model_trainer::streaming_sink_attention::StreamingSinkLayout,
}

impl AttentionFixture {
    fn new(tokens: usize, sinks: usize, window: usize) -> Self {
        let values = token_attention_fixture(tokens, 1, LANES);
        Self {
            tokens,
            sinks,
            window,
            q: values.q,
            k: values.k,
            v: values.v,
            output: vec![0.0; tokens * LANES],
            workspace: FlatAttentionWorkspace::new(tokens, DEFAULT_QUERY_TILE, DEFAULT_KEY_TILE),
            layout: streaming_sink_layout::<
                DEFAULT_QUERY_TILE,
                DEFAULT_KEY_TILE,
                DEFAULT_PAGE_QUERY_TILES,
            >(tokens, sinks, window),
        }
    }
}

struct LayoutAttentionFixture {
    tokens: usize,
    sinks: usize,
    window: usize,
    qkv: StaticPagedQkv<DEFAULT_KEY_TILE>,
    output: Vec<f32>,
    workspace: StaticPagedAttentionWorkspace,
    layout: sparsest_ninja_model_trainer::streaming_sink_attention::StreamingSinkLayout,
}

fn explicit_qkv_config() -> QkvLayoutConfig {
    QkvLayoutConfig::new(
        DEFAULT_KEY_TILE,
        DenseOrder::Row,
        OperandLayout::new(
            [2, 2],
            DenseOrder::Row,
            [QK_KC, MICRO_MR],
            DenseOrder::Column,
        ),
        OperandLayout::new(
            [2, 2],
            DenseOrder::Row,
            [QK_KC, MICRO_NR],
            DenseOrder::Column,
        ),
        OperandLayout::new([2, 2], DenseOrder::Row, [PV_KC, MICRO_NR], DenseOrder::Row),
    )
}

impl LayoutAttentionFixture {
    fn new(tokens: usize, sinks: usize, window: usize) -> Self {
        let values = token_attention_fixture(tokens, 1, LANES);
        let qkv = StaticPagedQkv::<DEFAULT_KEY_TILE>::from_token_major_with_config(
            tokens,
            1,
            LANES,
            &values.q,
            &values.k,
            &values.v,
            explicit_qkv_config(),
        );
        Self {
            tokens,
            sinks,
            window,
            qkv,
            output: vec![0.0; tokens * LANES],
            workspace: StaticPagedAttentionWorkspace::new(
                DEFAULT_QUERY_TILE,
                DEFAULT_KEY_TILE,
                LANES,
            ),
            layout: streaming_sink_layout::<
                DEFAULT_QUERY_TILE,
                DEFAULT_KEY_TILE,
                DEFAULT_PAGE_QUERY_TILES,
            >(tokens, sinks, window),
        }
    }
}

#[derive(Clone, Copy)]
struct SupportSpec {
    name: &'static str,
    sinks: usize,
    window: usize,
}

fn support_specs(tokens: usize) -> [SupportSpec; 3] {
    [
        SupportSpec {
            name: "causal_dense",
            sinks: 0,
            window: tokens,
        },
        SupportSpec {
            name: "causal_band",
            sinks: 0,
            window: WINDOW.min(tokens),
        },
        SupportSpec {
            name: "sink_plus_band",
            sinks: SINKS.min(tokens),
            window: WINDOW.min(tokens),
        },
    ]
}

fn traversal_name(traversal: OuterTraversal) -> &'static str {
    match traversal {
        OuterTraversal::Dense => "dense",
        OuterTraversal::MaskScanned => "mask_scanned",
        OuterTraversal::Indexed => "indexed",
    }
}

fn benchmark_threads() -> Vec<usize> {
    if std::env::var_os("SPARSE_THREAD_SWEEP").is_some() {
        vec![1, 2, 4, 8, 16]
    } else {
        vec![1, 16]
    }
}

fn replay_schedule(
    fixture: &mut AttentionFixture,
    pool: &rayon::ThreadPool,
    traversal: OuterTraversal,
    chunks: &[usize],
) -> f32 {
    let mut first_target = 0;
    let mut checksum = 0.0;
    for &chunk in chunks {
        let end_target = first_target + chunk;
        checksum += tiled_streaming_sink_attention_range_in_pool_with_traversal::<
            DEFAULT_QUERY_TILE,
            DEFAULT_KEY_TILE,
        >(
            traversal,
            pool,
            &fixture.layout,
            &fixture.q,
            &fixture.k,
            &fixture.v,
            fixture.tokens,
            LANES,
            fixture.sinks,
            fixture.window,
            first_target,
            end_target,
            &mut fixture.output,
        );
        first_target = end_target;
    }
    assert_eq!(first_target, fixture.tokens);
    checksum
}

fn replay_flat_workspace_schedule(
    fixture: &mut AttentionFixture,
    pool: &rayon::ThreadPool,
    traversal: OuterTraversal,
    chunks: &[usize],
) -> f32 {
    let mut first_target = 0;
    let mut checksum = 0.0;
    for &chunk in chunks {
        let end_target = first_target + chunk;
        checksum += tiled_streaming_sink_attention_range_in_pool_with_workspace::<
            DEFAULT_QUERY_TILE,
            DEFAULT_KEY_TILE,
        >(
            traversal,
            pool,
            &fixture.layout,
            &fixture.q,
            &fixture.k,
            &fixture.v,
            fixture.tokens,
            LANES,
            fixture.sinks,
            fixture.window,
            first_target,
            end_target,
            &mut fixture.output,
            &mut fixture.workspace,
        );
        first_target = end_target;
    }
    assert_eq!(first_target, fixture.tokens);
    checksum
}

fn replay_layout_schedule(
    fixture: &mut LayoutAttentionFixture,
    pool: &rayon::ThreadPool,
    traversal: OuterTraversal,
    chunks: &[usize],
) -> f32 {
    let mut first_target = 0;
    let mut checksum = 0.0;
    for &chunk in chunks {
        let end_target = first_target + chunk;
        checksum += static_paged_fused_attention_range_with_workspace::<
            DEFAULT_QUERY_TILE,
            DEFAULT_KEY_TILE,
        >(
            traversal,
            pool,
            &fixture.layout,
            &fixture.qkv,
            fixture.sinks,
            fixture.window,
            first_target,
            end_target,
            &mut fixture.output,
            &mut fixture.workspace,
        );
        first_target = end_target;
    }
    assert_eq!(first_target, fixture.tokens);
    checksum
}

fn correctness_gate() {
    const TOKENS: usize = 257;
    let schedules = append_schedules(TOKENS);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("correctness pool");
    for support in support_specs(TOKENS) {
        let values = token_attention_fixture(TOKENS, 1, LANES);
        let mut expected = vec![0.0; TOKENS * LANES];
        scalar_streaming_sink_attention(
            &values.q,
            &values.k,
            &values.v,
            TOKENS,
            LANES,
            support.sinks,
            support.window,
            &mut expected,
        );
        for traversal in [
            OuterTraversal::Dense,
            OuterTraversal::MaskScanned,
            OuterTraversal::Indexed,
        ] {
            for schedule in schedules.values() {
                let mut fixture =
                    LayoutAttentionFixture::new(TOKENS, support.sinks, support.window);
                replay_layout_schedule(&mut fixture, &pool, traversal, &schedule.chunks);
                for (index, (&reference, &actual)) in
                    expected.iter().zip(&fixture.output).enumerate()
                {
                    assert!(actual.is_finite(), "non-finite layout output at {index}");
                    assert!(
                        (reference - actual).abs() < 1.0e-4,
                        "correctness gate failed support={} traversal={traversal:?} \
                         schedule={} index={index} reference={reference} actual={actual}",
                        support.name,
                        schedule.name,
                    );
                }
            }
        }
    }
}

fn layout_allocation_gate() -> u64 {
    const TOKENS: usize = 257;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("allocation-gate pool");
    let mut fixture = LayoutAttentionFixture::new(TOKENS, 17, 71);
    static_paged_fused_attention_range_with_workspace::<DEFAULT_QUERY_TILE, DEFAULT_KEY_TILE>(
        OuterTraversal::Indexed,
        &pool,
        &fixture.layout,
        &fixture.qkv,
        fixture.sinks,
        fixture.window,
        0,
        TOKENS,
        &mut fixture.output,
        &mut fixture.workspace,
    );

    ALLOCATION_CALLS.store(0, Relaxed);
    COUNT_ALLOCATIONS.store(true, Relaxed);
    let checksum =
        static_paged_fused_attention_range_with_workspace::<DEFAULT_QUERY_TILE, DEFAULT_KEY_TILE>(
            OuterTraversal::Indexed,
            &pool,
            &fixture.layout,
            &fixture.qkv,
            fixture.sinks,
            fixture.window,
            0,
            TOKENS,
            &mut fixture.output,
            &mut fixture.workspace,
        );
    COUNT_ALLOCATIONS.store(false, Relaxed);
    black_box(checksum);
    let calls = ALLOCATION_CALLS.load(Relaxed);
    assert_eq!(
        calls, 0,
        "compute-only address-run kernel allocated {calls} times"
    );
    calls
}

fn flat_correctness_gate() {
    const TOKENS: usize = 257;
    let schedules = append_schedules(TOKENS);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("flat correctness pool");
    for support in support_specs(TOKENS) {
        let values = token_attention_fixture(TOKENS, 1, LANES);
        let mut expected = vec![0.0; TOKENS * LANES];
        scalar_streaming_sink_attention(
            &values.q,
            &values.k,
            &values.v,
            TOKENS,
            LANES,
            support.sinks,
            support.window,
            &mut expected,
        );
        for traversal in [
            OuterTraversal::Dense,
            OuterTraversal::MaskScanned,
            OuterTraversal::Indexed,
        ] {
            for schedule in schedules.values() {
                let mut fixture = AttentionFixture::new(TOKENS, support.sinks, support.window);
                replay_flat_workspace_schedule(&mut fixture, &pool, traversal, &schedule.chunks);
                for (index, (&reference, &actual)) in
                    expected.iter().zip(&fixture.output).enumerate()
                {
                    assert!(actual.is_finite(), "non-finite flat output at {index}");
                    assert!(
                        (reference - actual).abs() < 1.0e-4,
                        "flat correctness gate failed support={} traversal={traversal:?} \
                         schedule={} index={index} reference={reference} actual={actual}",
                        support.name,
                        schedule.name,
                    );
                }
            }
        }
    }
}

fn flat_allocation_gate() -> u64 {
    const TOKENS: usize = 257;
    let schedules = append_schedules(TOKENS);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("flat allocation-gate pool");
    let mut fixture = AttentionFixture::new(TOKENS, 17, 71);
    replay_flat_workspace_schedule(
        &mut fixture,
        &pool,
        OuterTraversal::Dense,
        &schedules["all"].chunks,
    );

    ALLOCATION_CALLS.store(0, Relaxed);
    COUNT_ALLOCATIONS.store(true, Relaxed);
    let checksum = replay_flat_workspace_schedule(
        &mut fixture,
        &pool,
        OuterTraversal::Dense,
        &schedules["all"].chunks,
    );
    COUNT_ALLOCATIONS.store(false, Relaxed);
    black_box(checksum);
    let initialization_calls = ALLOCATION_CALLS.load(Relaxed);

    ALLOCATION_CALLS.store(0, Relaxed);
    COUNT_ALLOCATIONS.store(true, Relaxed);
    let checksum = replay_flat_workspace_schedule(
        &mut fixture,
        &pool,
        OuterTraversal::Dense,
        &schedules["all"].chunks,
    );
    COUNT_ALLOCATIONS.store(false, Relaxed);
    black_box(checksum);
    let calls = ALLOCATION_CALLS.load(Relaxed);
    assert_eq!(
        calls, 0,
        "flat steady-state compute-only workspace kernel allocated {calls} times \
         after {initialization_calls} initialization allocations"
    );
    calls
}

fn traversal_contract(traversal: OuterTraversal) -> TraversalContract {
    match traversal {
        OuterTraversal::Dense => TraversalContract::Dense,
        OuterTraversal::MaskScanned => TraversalContract::MaskScanned,
        OuterTraversal::Indexed => TraversalContract::Indexed,
    }
}

fn context_tokens() -> usize {
    std::env::var("SPARSE_CONTEXT_TOKENS")
        .ok()
        .map(|value| value.parse().expect("SPARSE_CONTEXT_TOKENS must be usize"))
        .unwrap_or(4_096)
}

fn layout_benchmark_tokens(default_tokens: usize) -> Vec<usize> {
    let Some(encoded) = std::env::var_os("SPARSE_LAYOUT_TOKENS") else {
        return vec![default_tokens];
    };
    let mut tokens = encoded
        .to_string_lossy()
        .split(',')
        .map(|value| {
            let parsed = value
                .trim()
                .parse::<usize>()
                .expect("SPARSE_LAYOUT_TOKENS entries must be positive usize values");
            assert!(parsed > 0, "SPARSE_LAYOUT_TOKENS entries must be positive");
            parsed
        })
        .collect::<Vec<_>>();
    tokens.sort_unstable();
    tokens.dedup();
    tokens
}

fn register_layout_compute_benchmarks(
    criterion: &mut Criterion,
    manifest: &mut Manifest,
    default_tokens: usize,
    affinity: &str,
) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("layout benchmark compatibility pool");
    let traversals: &[OuterTraversal] =
        if std::env::var_os("SPARSE_LAYOUT_ALL_TRAVERSALS").is_some() {
            &[
                OuterTraversal::Dense,
                OuterTraversal::MaskScanned,
                OuterTraversal::Indexed,
            ]
        } else {
            &[OuterTraversal::Indexed]
        };
    let mut group = criterion.benchmark_group("layout_address_run_compute_only");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(6));
    group.sample_size(10);
    let support_filter = std::env::var("SPARSE_LAYOUT_SUPPORT").ok();
    let schedule_filter = std::env::var("SPARSE_LAYOUT_SCHEDULE").ok();

    for tokens in layout_benchmark_tokens(default_tokens) {
        let schedules = append_schedules(tokens);
        for support in support_specs(tokens) {
            if support_filter
                .as_deref()
                .is_some_and(|wanted| wanted != support.name)
            {
                continue;
            }
            for &traversal in traversals {
                for schedule in schedules.values() {
                    if schedule_filter
                        .as_deref()
                        .is_some_and(|wanted| wanted != schedule.name)
                    {
                        continue;
                    }
                    let work = layout_schedule_work::<DEFAULT_QUERY_TILE, DEFAULT_KEY_TILE>(
                        traversal_contract(traversal),
                        schedule,
                        support.sinks,
                        support.window,
                    );
                    let case_id = format!(
                        "layout/{}/{}/{}/1t/n{}",
                        support.name,
                        schedule.name,
                        traversal_name(traversal),
                        tokens,
                    );
                    manifest
                        .write(
                            &CaseContract {
                                case_id: &case_id,
                                phase: "compute_only",
                                backend: "nightroad_layout_address_run",
                                backend_status:
                                    "right_associated_operands_direct_allocator_owned_6x16_score_tiles",
                                operand_hierarchy:
                                    "StaticPaged<Padded<Nest<Dense_outer,Tiled<Nest<Dense_middle,Tiled<Dense_inner>>>>>>",
                                q_orientation:
                                    "outer_Row;middle_[2,2]_Column;inner_[16,6]_Row;compiled_feature_runs",
                                k_orientation:
                                    "outer_Row;middle_[2,2]_Row;inner_[16,16]_Column;compiled_token_runs",
                                v_orientation:
                                    "outer_Row;middle_[2,2]_Column;inner_[16,16]_Row;compiled_feature_runs",
                                support_kind: support.name,
                                schedule,
                                tokens,
                                heads: 1,
                                dk: LANES,
                                dv: LANES,
                                query_tile: DEFAULT_QUERY_TILE,
                                key_tile: DEFAULT_KEY_TILE,
                                page_tokens: DEFAULT_KEY_TILE,
                                valid_tokens_last_page: {
                                    let tail = tokens % DEFAULT_KEY_TILE;
                                    if tail == 0 {
                                        DEFAULT_KEY_TILE
                                    } else {
                                        tail
                                    }
                                },
                                tail_policy:
                                    "fixed_physical_tile_zero_padding_plus_valid_length",
                                kv_span_policy: "exact_logical_prefix",
                                threads: 1,
                                backend_threading:
                                    "sequential;rayon_pool_parameter_not_consumed_by_backend",
                                affinity,
                                work,
                                append_q_bytes: Some(0),
                                append_k_bytes: Some(0),
                                append_v_bytes: Some(0),
                                packed_bytes: Some(0),
                                pages_concatenated: Some(0),
                            }
                            .to_json(),
                        )
                        .expect("write admitted layout case");

                    group.throughput(Throughput::Elements(work.logical_edges));
                    let mut fixture =
                        LayoutAttentionFixture::new(tokens, support.sinks, support.window);
                    group.bench_function(&case_id, |bencher| {
                        bencher.iter(|| {
                            black_box(replay_layout_schedule(
                                &mut fixture,
                                &pool,
                                traversal,
                                &schedule.chunks,
                            ))
                        });
                    });
                }
            }
        }
    }
    group.finish();
}

fn register_flat_compute_benchmarks(
    criterion: &mut Criterion,
    manifest: &mut Manifest,
    default_tokens: usize,
    affinity: &str,
) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("flat benchmark pool");
    let mut group = criterion.benchmark_group("flat_workspace_compute_only");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(6));
    group.sample_size(10);

    for tokens in layout_benchmark_tokens(default_tokens) {
        let schedules = append_schedules(tokens);
        for support in support_specs(tokens) {
            for schedule in schedules.values() {
                let traversal = OuterTraversal::Dense;
                let work = flat_schedule_work::<DEFAULT_QUERY_TILE, DEFAULT_KEY_TILE>(
                    TraversalContract::Dense,
                    schedule,
                    support.sinks,
                    support.window,
                );
                let case_id = format!(
                    "flat_workspace/{}/{}/dense/1t/n{}",
                    support.name, schedule.name, tokens,
                );
                manifest
                    .write(
                        &CaseContract {
                            case_id: &case_id,
                            phase: "compute_only",
                            backend: "nightroad_flat_dense_qkv",
                            backend_status: "admitted",
                            operand_hierarchy: "flat_token_major_qkv_plus_caller_owned_scratch",
                            q_orientation: "token_rows_feature_contiguous",
                            k_orientation: "token_rows_feature_contiguous",
                            v_orientation: "token_rows_feature_contiguous",
                            support_kind: support.name,
                            schedule,
                            tokens,
                            heads: 1,
                            dk: LANES,
                            dv: LANES,
                            query_tile: DEFAULT_QUERY_TILE,
                            key_tile: DEFAULT_KEY_TILE,
                            page_tokens: 0,
                            valid_tokens_last_page: 0,
                            tail_policy: "short_key_tile_exact_extent",
                            kv_span_policy: "exact_logical_prefix",
                            threads: 1,
                            backend_threading: "rayon_pool_consumed_by_query_block_partition",
                            affinity,
                            work,
                            append_q_bytes: Some(0),
                            append_k_bytes: Some(0),
                            append_v_bytes: Some(0),
                            packed_bytes: Some(0),
                            pages_concatenated: Some(0),
                        }
                        .to_json(),
                    )
                    .expect("write admitted flat case");

                group.throughput(Throughput::Elements(work.logical_edges));
                let mut fixture = AttentionFixture::new(tokens, support.sinks, support.window);
                group.bench_function(&case_id, |bencher| {
                    bencher.iter(|| {
                        black_box(replay_flat_workspace_schedule(
                            &mut fixture,
                            &pool,
                            traversal,
                            &schedule.chunks,
                        ))
                    });
                });
            }
        }
    }
    group.finish();
}

fn write_contract_artifacts(
    manifest: &mut Manifest,
    schedules: &std::collections::BTreeMap<&'static str, AppendSchedule>,
    tokens: usize,
) {
    manifest
        .write(&schedules_contract(tokens))
        .expect("write schedule contract");
    if let Some(path) = std::env::var_os("SPARSE_SCHEDULE_JSONL_OUT") {
        write_schedule_jsonl(Path::new(&path), tokens).unwrap_or_else(|error| {
            panic!("failed to write {}: {error}", Path::new(&path).display())
        });
    }
    if let Some(directory) = std::env::var_os("SPARSE_FIXTURE_BUNDLE_DIR") {
        let metadata = write_fixture_bundle(
            Path::new(&directory),
            tokens,
            1,
            LANES,
            SINKS.min(tokens),
            WINDOW.min(tokens),
        )
        .unwrap_or_else(|error| {
            panic!(
                "failed to write {}: {error}",
                Path::new(&directory).display()
            )
        });
        manifest.write(&metadata).expect("write fixture metadata");
    }

    let random = &schedules["random_1_100"];
    let logical_operand_bytes = (tokens * LANES * size_of::<f32>()) as u64;
    let physical_operand_bytes =
        (tokens.div_ceil(DEFAULT_KEY_TILE) * DEFAULT_KEY_TILE * LANES * size_of::<f32>()) as u64;
    let pages = tokens.div_ceil(DEFAULT_KEY_TILE) as u64;
    for phase in [
        "append_q",
        "append_k",
        "append_v",
        "pack",
        "page_concat_or_view",
        "mask_build",
        "compute_only",
        "end_to_end_growth",
    ] {
        let case_id = format!("layout_address_run/{phase}/compile_gated");
        manifest
            .write(
                &CaseContract {
                    case_id: &case_id,
                    phase,
                    backend: "nightroad_layout_address_run",
                    backend_status:
                        "compile_gated_right_associated_operands_direct_allocator_owned_6x16_score_tiles",
                    operand_hierarchy:
                        "StaticPaged<Padded<Nest<Dense_outer,Tiled<Nest<Dense_middle,Tiled<Dense_inner>>>>>>",
                    q_orientation:
                        "outer_Row;middle_[2,2]_Column;inner_[16,6]_Row;compiled_feature_runs",
                    k_orientation:
                        "outer_Row;middle_[2,2]_Row;inner_[16,16]_Column;compiled_token_runs",
                    v_orientation:
                        "outer_Row;middle_[2,2]_Column;inner_[16,16]_Row;compiled_feature_runs",
                    support_kind: "sink_plus_band",
                    schedule: random,
                    tokens,
                    heads: 1,
                    dk: LANES,
                    dv: LANES,
                    query_tile: DEFAULT_QUERY_TILE,
                    key_tile: DEFAULT_KEY_TILE,
                    page_tokens: DEFAULT_KEY_TILE,
                    valid_tokens_last_page: {
                        let tail = tokens % DEFAULT_KEY_TILE;
                        if tail == 0 {
                            DEFAULT_KEY_TILE
                        } else {
                            tail
                        }
                    },
                    tail_policy: "fixed_physical_tile_zero_padding_plus_valid_length",
                    kv_span_policy: "exact_logical_prefix",
                    threads: 0,
                    backend_threading: "not_run",
                    affinity: "not_run",
                    work: layout_schedule_work::<DEFAULT_QUERY_TILE, DEFAULT_KEY_TILE>(
                        TraversalContract::Indexed,
                        random,
                        SINKS.min(tokens),
                        WINDOW.min(tokens),
                    ),
                    append_q_bytes: Some(u64::from(phase == "append_q") * logical_operand_bytes),
                    append_k_bytes: Some(u64::from(phase == "append_k") * logical_operand_bytes),
                    append_v_bytes: Some(u64::from(phase == "append_v") * logical_operand_bytes),
                    packed_bytes: Some(u64::from(phase == "pack") * 3 * physical_operand_bytes),
                    pages_concatenated: Some(u64::from(phase == "page_concat_or_view") * pages),
                }
                .to_json(),
            )
            .expect("write gated layout case");
    }

    manifest
        .write(&serde_json::json!({
            "schema": support::attention_contract::CONTRACT_SCHEMA,
            "kind": "planned_case",
            "backend": "nightroad_layout_address_run",
            "backend_status": "compile_gated_fixed_irregular_support_pending",
            "support_kind": "fixed_irregular",
            "fixture_rule": "one materialized adjacency replayed by indexed, mask_scanned, and dense_masked arms",
        }))
        .expect("write irregular-support plan");
}

fn attention(c: &mut Criterion) {
    let context_tokens = context_tokens();
    let schedules = append_schedules(context_tokens);
    let mut manifest = Manifest::from_env().expect("create benchmark manifest");
    write_contract_artifacts(&mut manifest, &schedules, context_tokens);

    if std::env::var_os("SPARSE_CONTRACT_ONLY").is_some() {
        eprintln!("SPARSE_CONTRACT_ONLY is set; wrote contracts without registering timings");
        return;
    }
    let layout_requested = std::env::var_os("SPARSE_ENABLE_LAYOUT_ADDRESS_RUN").is_some();
    let layout_enabled = layout_requested;
    let skip_admission_gates = std::env::var_os("SPARSE_SKIP_ADMISSION_GATES").is_some();
    let flat_compute_enabled = std::env::var_os("SPARSE_ENABLE_FLAT_COMPUTE_ONLY").is_some();
    let flat_unmatched_enabled =
        std::env::var_os("SPARSE_ENABLE_UNMATCHED_FLAT_BASELINE").is_some();
    if !layout_enabled && !flat_compute_enabled && !flat_unmatched_enabled {
        eprintln!(
            "no timing arm enabled; use SPARSE_ENABLE_LAYOUT_ADDRESS_RUN after admission, \
             SPARSE_ENABLE_FLAT_COMPUTE_ONLY for the admitted flat control, or \
             SPARSE_ENABLE_UNMATCHED_FLAT_BASELINE for diagnostic flat baselines"
        );
        return;
    }
    if layout_enabled && !skip_admission_gates {
        correctness_gate();
        let allocation_calls = layout_allocation_gate();
        manifest
            .write(&serde_json::json!({
                "schema": support::attention_contract::CONTRACT_SCHEMA,
                "kind": "admission_gate",
                "backend": "nightroad_layout_address_run",
                "correctness": "pass",
                "correctness_tokens": 257,
                "supports": ["causal_dense", "causal_band", "sink_plus_band"],
                "schedules": ["all", "one", "random_1_100"],
                "traversals": ["dense", "mask_scanned", "indexed"],
                "absolute_tolerance": 1.0e-4,
                "compute_allocation_calls": allocation_calls,
            }))
            .expect("write admission result");
    } else if layout_enabled {
        manifest
            .write(&serde_json::json!({
                "schema": support::attention_contract::CONTRACT_SCHEMA,
                "kind": "admission_gate",
                "backend": "nightroad_layout_address_run",
                "status": "skipped_by_explicit_environment_for_iterative_measurement",
            }))
            .expect("write skipped admission result");
    }
    if flat_compute_enabled {
        flat_correctness_gate();
        let allocation_calls = flat_allocation_gate();
        manifest
            .write(&serde_json::json!({
                "schema": support::attention_contract::CONTRACT_SCHEMA,
                "kind": "admission_gate",
                "backend": "nightroad_flat_dense_qkv",
                "correctness": "pass",
                "correctness_tokens": 257,
                "supports": ["causal_dense", "causal_band", "sink_plus_band"],
                "schedules": ["all", "one", "random_1_100"],
                "traversals": ["dense", "mask_scanned", "indexed"],
                "absolute_tolerance": 1.0e-4,
                "compute_allocation_calls": allocation_calls,
            }))
            .expect("write flat admission result");
    }

    let long_dense = std::env::var_os("SPARSE_LONG_DENSE").is_some();
    let affinity = std::env::var("SPARSE_CPU_AFFINITY").unwrap_or_else(|_| "unbound".to_owned());
    if layout_enabled {
        register_layout_compute_benchmarks(c, &mut manifest, context_tokens, &affinity);
    }
    if flat_compute_enabled {
        register_flat_compute_benchmarks(c, &mut manifest, context_tokens, &affinity);
    }
    if !flat_unmatched_enabled {
        return;
    }
    let mut group = c.benchmark_group("attention_kernel_including_scratch_alloc");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(6));
    group.sample_size(10);

    for tokens in [1_024, 4_096, 32_768] {
        let all_schedules = append_schedules(tokens);
        let all = &all_schedules["all"];
        for support in support_specs(tokens) {
            group.throughput(Throughput::Elements(
                exact_edges(tokens, support.sinks, support.window) as u64,
            ));

            if tokens <= 4_096 {
                let mut scalar = AttentionFixture::new(tokens, support.sinks, support.window);
                let label = format!("scalar/{}", support.name);
                group.bench_function(BenchmarkId::new(label, tokens), |bencher| {
                    bencher.iter(|| {
                        black_box(scalar_streaming_sink_attention(
                            &scalar.q,
                            &scalar.k,
                            &scalar.v,
                            scalar.tokens,
                            LANES,
                            scalar.sinks,
                            scalar.window,
                            &mut scalar.output,
                        ))
                    });
                });
            }

            for threads in benchmark_threads() {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("benchmark thread pool");
                let traversals: &[OuterTraversal] = if tokens <= 4_096 || long_dense {
                    &[
                        OuterTraversal::Dense,
                        OuterTraversal::MaskScanned,
                        OuterTraversal::Indexed,
                    ]
                } else {
                    &[OuterTraversal::Indexed]
                };
                for &traversal in traversals {
                    let work = flat_schedule_work::<DEFAULT_QUERY_TILE, DEFAULT_KEY_TILE>(
                        traversal_contract(traversal),
                        all,
                        support.sinks,
                        support.window,
                    );
                    let case_id = format!(
                        "flat/{}/{}/{}t/n{}",
                        support.name,
                        traversal_name(traversal),
                        threads,
                        tokens
                    );
                    manifest
                        .write(
                            &CaseContract {
                                case_id: &case_id,
                                phase: "kernel_including_scratch_alloc",
                                backend: "nightroad_flat",
                                backend_status: "diagnostic_unmatched_baseline",
                                operand_hierarchy: "flat_token_major_qkv",
                                q_orientation: "token_rows_feature_contiguous",
                                k_orientation: "token_rows_feature_contiguous",
                                v_orientation: "token_rows_feature_contiguous",
                                support_kind: support.name,
                                schedule: all,
                                tokens,
                                heads: 1,
                                dk: LANES,
                                dv: LANES,
                                query_tile: DEFAULT_QUERY_TILE,
                                key_tile: DEFAULT_KEY_TILE,
                                page_tokens: 0,
                                valid_tokens_last_page: 0,
                                tail_policy: "short_key_tile_exact_extent",
                                kv_span_policy: "exact_logical_prefix",
                                threads,
                                backend_threading: "rayon_pool",
                                affinity: &affinity,
                                work,
                                append_q_bytes: Some(0),
                                append_k_bytes: Some(0),
                                append_v_bytes: Some(0),
                                packed_bytes: Some(0),
                                pages_concatenated: Some(0),
                            }
                            .to_json(),
                        )
                        .expect("write flat case contract");

                    let mut fixture = AttentionFixture::new(tokens, support.sinks, support.window);
                    group.bench_function(BenchmarkId::new(&case_id, tokens), |bencher| {
                        bencher.iter(|| {
                            black_box(
                                tiled_streaming_sink_attention_range_in_pool_with_traversal::<
                                    DEFAULT_QUERY_TILE,
                                    DEFAULT_KEY_TILE,
                                >(
                                    traversal,
                                    &pool,
                                    &fixture.layout,
                                    &fixture.q,
                                    &fixture.k,
                                    &fixture.v,
                                    fixture.tokens,
                                    LANES,
                                    fixture.sinks,
                                    fixture.window,
                                    0,
                                    fixture.tokens,
                                    &mut fixture.output,
                                ),
                            )
                        });
                    });
                }
            }
        }
    }
    group.finish();

    let tokens = context_tokens;
    let mut group = c.benchmark_group("context_extension_compute_including_scratch_alloc");
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(6));
    group.sample_size(10);
    for support in support_specs(tokens) {
        group.throughput(Throughput::Elements(
            exact_edges(tokens, support.sinks, support.window) as u64,
        ));
        for threads in benchmark_threads() {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("benchmark thread pool");
            for schedule in schedules.values() {
                for traversal in [
                    OuterTraversal::Dense,
                    OuterTraversal::MaskScanned,
                    OuterTraversal::Indexed,
                ] {
                    let work = flat_schedule_work::<DEFAULT_QUERY_TILE, DEFAULT_KEY_TILE>(
                        traversal_contract(traversal),
                        schedule,
                        support.sinks,
                        support.window,
                    );
                    let case_id = format!(
                        "flat_growth/{}/{}/{}/{}t",
                        support.name,
                        schedule.name,
                        traversal_name(traversal),
                        threads
                    );
                    manifest
                        .write(
                            &CaseContract {
                                case_id: &case_id,
                                phase: "compute_growing_prefix_including_scratch_alloc",
                                backend: "nightroad_flat",
                                backend_status: "diagnostic_unmatched_baseline",
                                operand_hierarchy: "prebuilt_flat_token_major_qkv",
                                q_orientation: "token_rows_feature_contiguous",
                                k_orientation: "token_rows_feature_contiguous",
                                v_orientation: "token_rows_feature_contiguous",
                                support_kind: support.name,
                                schedule,
                                tokens,
                                heads: 1,
                                dk: LANES,
                                dv: LANES,
                                query_tile: DEFAULT_QUERY_TILE,
                                key_tile: DEFAULT_KEY_TILE,
                                page_tokens: 0,
                                valid_tokens_last_page: 0,
                                tail_policy: "short_key_tile_exact_extent",
                                kv_span_policy: "exact_logical_prefix",
                                threads,
                                backend_threading: "rayon_pool",
                                affinity: &affinity,
                                work,
                                append_q_bytes: Some(0),
                                append_k_bytes: Some(0),
                                append_v_bytes: Some(0),
                                packed_bytes: Some(0),
                                pages_concatenated: Some(0),
                            }
                            .to_json(),
                        )
                        .expect("write growth case contract");

                    let mut fixture = AttentionFixture::new(tokens, support.sinks, support.window);
                    group.bench_function(BenchmarkId::new(&case_id, schedule.name), |bencher| {
                        bencher.iter(|| {
                            black_box(replay_schedule(
                                &mut fixture,
                                &pool,
                                traversal,
                                &schedule.chunks,
                            ))
                        });
                    });
                }
            }
        }
    }
    group.finish();
}

criterion_group!(benches, attention);
criterion_main!(benches);
