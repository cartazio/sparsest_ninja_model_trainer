#!/usr/bin/env fish

cd "/mnt/c/Users/carte/Documents/TURBO LAZY SPARSE"
or exit 1

env \
    SPARSE_ENABLE_LAYOUT_ADDRESS_RUN=1 \
    SPARSE_LAYOUT_TOKENS=513 \
    SPARSE_CONTEXT_TOKENS=513 \
    SPARSE_LAYOUT_SUPPORT=sink_plus_band \
    SPARSE_LAYOUT_SCHEDULE=all \
    SPARSE_CPU_AFFINITY=cpu0 \
    SPARSE_SCHEDULE_JSONL_OUT=benches/results/tile_native_qk_n513_manifest.jsonl \
    taskset -c 0 cargo bench --locked --bench streaming_sink_attention -- \
        "layout_address_run_compute_only/layout/sink_plus_band/all/indexed/1t/n513" \
        2>&1 | tee benches/results/tile_native_qk_n513.log

echo $pipestatus[1] > benches/results/tile_native_qk_n513.status
