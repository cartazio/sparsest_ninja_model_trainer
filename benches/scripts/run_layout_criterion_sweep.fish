#!/usr/bin/env fish

if test (count $argv) -ne 4
    echo "usage: run_layout_criterion_sweep.fish TOKENS_CSV FILTER MANIFEST_JSONL STATUS_FILE" >&2
    exit 2
end
if not set -q SPARSE_CPU_AFFINITY
    echo "SPARSE_CPU_AFFINITY must name an explicit taskset CPU list" >&2
    exit 2
end
if not string match -rq '^[0-9,-]+$' -- $SPARSE_CPU_AFFINITY
    echo "SPARSE_CPU_AFFINITY contains unsupported taskset syntax" >&2
    exit 2
end
if pgrep -x cargo >/dev/null; or pgrep -x rustc >/dev/null; or pgrep -x cmake >/dev/null
    echo "refusing Criterion run while cargo/rustc/cmake is active" >&2
    exit 3
end

set -lx SPARSE_ENABLE_LAYOUT_ADDRESS_RUN 1
set -lx SPARSE_LAYOUT_TOKENS $argv[1]
set -lx SPARSE_CONTEXT_TOKENS (string split ',' -- $argv[1])[1]
set -lx SPARSE_BENCH_MANIFEST_JSONL $argv[3]

taskset -c $SPARSE_CPU_AFFINITY cargo bench --locked \
    --bench streaming_sink_attention -- $argv[2] --noplot
set -l exit_status $status
printf '%s\n' $exit_status >$argv[4]
exit $exit_status
