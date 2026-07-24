#!/usr/bin/env fish

cd "/mnt/c/Users/carte/Documents/TURBO LAZY SPARSE"
or exit 1

set bench target/release/deps/streaming_sink_attention-a60eccd24d920143
set filter "layout_address_run_compute_only/layout/sink_plus_band/all/indexed/1t/n513"

env \
    SPARSE_ENABLE_LAYOUT_ADDRESS_RUN=1 \
    SPARSE_SKIP_ADMISSION_GATES=1 \
    SPARSE_LAYOUT_TOKENS=513 \
    SPARSE_CONTEXT_TOKENS=513 \
    SPARSE_LAYOUT_SUPPORT=sink_plus_band \
    SPARSE_LAYOUT_SCHEDULE=all \
    SPARSE_CPU_AFFINITY=cpu0 \
    perf record \
        --event cpu-clock:u \
        --freq 999 \
        --delay 7000 \
        --output /tmp/tile_native_qk_n513.perf.data \
        -- \
        taskset -c 0 $bench $filter --bench --profile-time 10 \
    2>&1 | tee benches/results/tile_native_qk_n513.perf.log

set profile_status $pipestatus[1]
if test $profile_status -eq 0
    perf report \
        --stdio \
        --no-children \
        --sort symbol \
        --input /tmp/tile_native_qk_n513.perf.data \
        > benches/results/tile_native_qk_n513.perf.report.txt
end

echo $profile_status > benches/results/tile_native_qk_n513.perf.status
