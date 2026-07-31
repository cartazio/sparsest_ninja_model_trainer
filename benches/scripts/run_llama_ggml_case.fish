#!/usr/bin/env fish

if test (count $argv) -lt 6; or test (count $argv) -gt 8
    echo "usage: run_llama_ggml_case.fish FIXTURE_DIR SCHEDULE_JSONL SCHEDULE TOKENS OUTPUT_F32LE RESULT_JSON [WARMUP] [ITERATIONS]" >&2
    exit 2
end
if not set -q SPARSE_CPU_AFFINITY
    echo "SPARSE_CPU_AFFINITY must name an explicit taskset CPU list, for example 0" >&2
    exit 2
end
if not string match -rq '^[0-9]+$' -- $SPARSE_CPU_AFFINITY
    echo "matched threads=1 runs require one logical CPU, not a list or range" >&2
    exit 2
end
if pgrep -x cargo >/dev/null; or pgrep -x rustc >/dev/null; or pgrep -x cmake >/dev/null
    if not set -q SPARSE_ALLOW_BUSY_HOST
        echo "refusing measured run while cargo/rustc/cmake is active; set SPARSE_ALLOW_BUSY_HOST only for diagnostics" >&2
        exit 3
    end
end

set -l runner benches/reference/bin/llama_ggml_attention
set -l build_manifest "$runner.build.json"
if not test -x $runner
    echo "$runner is absent; run benches/scripts/build_llama_ggml_reference.fish" >&2
    exit 2
end
if not test -f $build_manifest
    echo "$build_manifest is absent; rebuild the pinned reference" >&2
    exit 2
end

set -l warmup 1
set -l iterations 10
if test (count $argv) -ge 7
    set warmup $argv[7]
end
if test (count $argv) -eq 8
    set iterations $argv[8]
end

python3 benches/scripts/replay_llama_ggml_schedule.py \
    $argv[1] \
    $argv[2] \
    $argv[3] \
    $argv[4] \
    128 \
    1 \
    $SPARSE_CPU_AFFINITY \
    $argv[5] \
    --result-json $argv[6] \
    --support-kind causal_dense \
    --warmup $warmup \
    --iterations $iterations
