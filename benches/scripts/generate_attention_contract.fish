#!/usr/bin/env fish

set -l tokens 4096
if test (count $argv) -ge 1
    set tokens $argv[1]
end
set -l output_dir benches/results
if test (count $argv) -ge 2
    set output_dir $argv[2]
end

mkdir -p $output_dir
set -l stamp (date -u +%Y%m%dT%H%M%SZ)
set -l manifest $output_dir/attention_contract_n{$tokens}_$stamp.jsonl
set -l schedules $output_dir/append_schedules_n{$tokens}_$stamp.jsonl
set -l fixture $output_dir/fixture_sink_plus_band_n{$tokens}_$stamp

set -lx SPARSE_CONTRACT_ONLY 1
set -lx SPARSE_CONTEXT_TOKENS $tokens
set -lx SPARSE_BENCH_MANIFEST_JSONL $manifest
set -lx SPARSE_SCHEDULE_JSONL_OUT $schedules
set -lx SPARSE_FIXTURE_BUNDLE_DIR $fixture

cargo bench --locked --bench streaming_sink_attention -- --noplot
or exit $status

sha256sum $manifest $schedules $fixture/q.f32le $fixture/k.f32le \
    $fixture/v.f32le $fixture/mask.u8 $fixture/expected.f32le \
    $fixture/fixture.json
