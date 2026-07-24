#!/usr/bin/env fish

if test (count $argv) -lt 8; or test (count $argv) -gt 9
    echo "usage: run_llama_ggml_case.fish FIXTURE_DIR TOKENS QUERY_FIRST QUERY_COUNT KV_END THREADS WARMUP ITERATIONS [OUTPUT_F32LE]" >&2
    exit 2
end
if not set -q SPARSE_CPU_AFFINITY
    echo "SPARSE_CPU_AFFINITY must name an explicit taskset CPU list, for example 0-15" >&2
    exit 2
end
if not string match -rq '^[0-9,-]+$' -- $SPARSE_CPU_AFFINITY
    echo "SPARSE_CPU_AFFINITY contains unsupported taskset syntax" >&2
    exit 2
end
if pgrep -x cargo >/dev/null; or pgrep -x rustc >/dev/null; or pgrep -x cmake >/dev/null
    if not set -q SPARSE_ALLOW_BUSY_HOST
        echo "refusing measured run while cargo/rustc/cmake is active; set SPARSE_ALLOW_BUSY_HOST only for diagnostics" >&2
        exit 3
    end
end

set -l runner benches/reference/bin/llama_ggml_attention
if not test -x $runner
    echo "$runner is absent; run benches/scripts/build_llama_ggml_reference.fish" >&2
    exit 2
end

set -l fixture $argv[1]
set -l tokens $argv[2]
set -l query_first $argv[3]
set -l query_count $argv[4]
set -l kv_end $argv[5]
set -l threads $argv[6]
set -l warmup $argv[7]
set -l iterations $argv[8]
if test (count $argv) -eq 9
    set -gx SPARSE_OUTPUT_F32LE $argv[9]
end

taskset -c $SPARSE_CPU_AFFINITY $runner \
    $fixture $tokens 1 128 $query_first $query_count $kv_end \
    $threads $warmup $iterations
