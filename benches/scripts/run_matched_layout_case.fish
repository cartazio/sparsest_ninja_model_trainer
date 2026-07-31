#!/usr/bin/env fish

if test (count $argv) -lt 6; or test (count $argv) -gt 7
    echo "usage: run_matched_layout_case.fish FIXTURE_DIR TOKENS SCHEDULE MANIFEST_JSONL SCHEDULE_JSONL STATUS_FILE [CRITERION_FILTER]" >&2
    exit 2
end
if not set -q SPARSE_CPU_AFFINITY
    echo "SPARSE_CPU_AFFINITY must name one pinned logical CPU" >&2
    exit 2
end
if not string match -rq '^[0-9]+$' -- $SPARSE_CPU_AFFINITY
    echo "matched threads=1 runs require one logical CPU, not a list or range" >&2
    exit 2
end
if not contains -- $argv[3] all one random_1_100
    echo "schedule must be all, one, or random_1_100" >&2
    exit 2
end
if test -e $argv[1]
    echo "fixture output must be a new path; refusing to overwrite $argv[1]" >&2
    exit 2
end
for output in $argv[4] $argv[5] $argv[6]
    if test -e $output
        echo "refusing to overwrite $output" >&2
        exit 2
    end
end
if pgrep -x cargo >/dev/null; or pgrep -x rustc >/dev/null; or pgrep -x cmake >/dev/null
    echo "refusing Criterion run while cargo/rustc/cmake is active" >&2
    exit 3
end
for output in $argv[1] $argv[4] $argv[5] $argv[6]
    mkdir -p (dirname $output)
    or exit $status
end

set -l filter "layout/causal_dense/$argv[3]/indexed/1t/n$argv[2]"
if test (count $argv) -eq 7
    set filter $argv[7]
end

set -lx SPARSE_ENABLE_LAYOUT_ADDRESS_RUN 1
set -lx SPARSE_LAYOUT_TOKENS $argv[2]
set -lx SPARSE_CONTEXT_TOKENS $argv[2]
set -lx SPARSE_LAYOUT_SUPPORT causal_dense
set -lx SPARSE_LAYOUT_SCHEDULE $argv[3]
set -lx SPARSE_FIXTURE_BUNDLE_DIR $argv[1]
set -lx SPARSE_BENCH_MANIFEST_JSONL $argv[4]
set -lx SPARSE_SCHEDULE_JSONL_OUT $argv[5]

taskset -c $SPARSE_CPU_AFFINITY cargo bench --locked \
    --bench streaming_sink_attention -- $filter --noplot
set -l exit_status $status
printf '%s\n' $exit_status >$argv[6]
exit $exit_status
