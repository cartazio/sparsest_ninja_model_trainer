use numerical_layout::DenseOrder;
use sparsest_ninja_model_trainer::{
    sampling::{domain::TokenAttentionValues, ExperimentSeed},
    static_paged_attention::{
        static_paged_fused_attention_range_with_workspace, StaticPagedAttentionWorkspace,
    },
    static_paged_qkv::{OperandLayout, QkvLayoutConfig, StaticPagedQkv},
    streaming_sink_attention::{
        scalar_streaming_sink_attention, streaming_sink_layout, OuterTraversal,
    },
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const TOKENS: usize = 257;
const LANES: usize = 128;
const QUERY_TILE: usize = 96;
const PAGE: usize = 192;

struct CountingAllocator;
static COUNT: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

unsafe impl std::alloc::GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        if COUNT.load(Relaxed) {
            ALLOCATIONS.fetch_add(1, Relaxed);
        }
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        if COUNT.load(Relaxed) {
            ALLOCATIONS.fetch_add(1, Relaxed);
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
        if COUNT.load(Relaxed) {
            ALLOCATIONS.fetch_add(1, Relaxed);
        }
        unsafe { std::alloc::System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

fn fixture() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let root = ExperimentSeed::from_hex(
        "023796389073278688a16840f35181da6c29a227b59ec50ff420a19e5286c889",
    )
    .unwrap();
    let mut stream = root.stream::<TokenAttentionValues>(0);
    let mut draw = || (0..TOKENS * LANES).map(|_| stream.next_normal()).collect();
    (draw(), draw(), draw())
}

fn layout() -> QkvLayoutConfig {
    QkvLayoutConfig::new(
        PAGE,
        DenseOrder::Row,
        OperandLayout::new([2, 2], DenseOrder::Row, [16, 6], DenseOrder::Column),
        OperandLayout::new([2, 2], DenseOrder::Row, [16, 16], DenseOrder::Column),
        OperandLayout::new([2, 2], DenseOrder::Row, [16, 16], DenseOrder::Row),
    )
}

#[test]
fn tiled_attention_is_correct_for_chunked_growth_and_allocates_nothing_during_compute() {
    let (q, k, v) = fixture();
    let qkv = StaticPagedQkv::<PAGE>::from_token_major_with_config(
        TOKENS,
        1,
        LANES,
        &q,
        &k,
        &v,
        layout(),
    );
    let relation = streaming_sink_layout::<QUERY_TILE, PAGE, 3>(TOKENS, 0, TOKENS);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let mut workspace = StaticPagedAttentionWorkspace::new(QUERY_TILE, PAGE, LANES);
    let mut actual = vec![f32::NAN; TOKENS * LANES];

    let mut first = 0;
    for chunk in [1, 17, 3, 96, 40, 100] {
        let end = first + chunk;
        static_paged_fused_attention_range_with_workspace::<QUERY_TILE, PAGE>(
            OuterTraversal::Indexed,
            &pool,
            &relation,
            &qkv,
            0,
            TOKENS,
            first,
            end,
            &mut actual,
            &mut workspace,
        );
        first = end;
    }
    assert_eq!(first, TOKENS);

    let mut expected = vec![0.0; TOKENS * LANES];
    scalar_streaming_sink_attention(&q, &k, &v, TOKENS, LANES, 0, TOKENS, &mut expected);
    for (index, (&reference, &value)) in expected.iter().zip(&actual).enumerate() {
        assert!(
            (reference - value).abs() < 1.0e-4,
            "index={index} reference={reference} actual={value}"
        );
    }

    ALLOCATIONS.store(0, Relaxed);
    COUNT.store(true, Relaxed);
    static_paged_fused_attention_range_with_workspace::<QUERY_TILE, PAGE>(
        OuterTraversal::Indexed,
        &pool,
        &relation,
        &qkv,
        0,
        TOKENS,
        0,
        TOKENS,
        &mut actual,
        &mut workspace,
    );
    COUNT.store(false, Relaxed);
    assert_eq!(ALLOCATIONS.load(Relaxed), 0);
}
