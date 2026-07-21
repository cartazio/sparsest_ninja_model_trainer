#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

ctx=${CML_CONTEXT:-61}
steps=${CML_STEPS:-5}
out=${CML_OUT:-output/tracy}
data=${CML_DATA:-data/scisci_gutenberg.bin}
port=${TRACY_PORT:-8086}
mkdir -p "$out"

# Profile the machine we are actually measuring. Frame pointers preserve useful
# sampled stacks; target-cpu=native selects apple-m4 on this host.
RUSTFLAGS='-C target-cpu=native -C force-frame-pointers=yes' \
  cargo build --profile profiling --features tracy --locked

tmp_stem="$out/.nightroad_tracy_$$"
tmp_trace="$tmp_stem.tracy"
tmp_log="$tmp_stem.log"
tmp_csv="$tmp_stem.csv"

target/profiling/sparse_cml \
  --transformer 1 --data "$data" \
  --arch mini --d_model 2048 --n_layer 24 \
  --n_head 32 --n_kv_head 32 --d_head 64 --d_ff 4096 \
  --sparse_budget 10000019 --rank 0 \
  --seq_len "$ctx" --batch 1 --steps "$steps" \
  --warmup_steps "$steps" --check_every 0 \
  --arm g8 --perf_events 0 --seed 4085104 \
  --stem "$tmp_stem" >"$tmp_log" 2>&1 &
client_pid=$!
trap 'kill "$client_pid" 2>/dev/null || true' EXIT

# The Tracy client starts before model construction. Give its listener a moment
# to bind, then connect the local headless capture process.
sleep 0.25
tracy-capture -o "$tmp_trace" -a 127.0.0.1 -p "$port"
wait "$client_pid"
trap - EXIT

tracy-csvexport "$tmp_trace" >"$tmp_csv"

timestamp=$(TZ=America/New_York date +%Y%m%dT%H%M%S)
finalize() {
  local source=$1 desc=$2 ext=$3 hash target
  hash=$(openssl dgst -sha3-256 "$source" | awk '{print substr($NF,1,12)}')
  target="$out/${desc}_v1_${timestamp}NYC_${hash}.${ext}"
  mv "$source" "$target"
  printf '%s\n' "$target"
}

trace_path=$(finalize "$tmp_trace" "nightroad_tracy_ctx${ctx}_steps${steps}" tracy)
log_path=$(finalize "$tmp_log" "nightroad_tracy_ctx${ctx}_steps${steps}_run" log)
csv_path=$(finalize "$tmp_csv" "nightroad_tracy_ctx${ctx}_steps${steps}_zones" csv)

printf 'TRACY_TRACE=%s\nTRACY_LOG=%s\nTRACY_ZONES=%s\n' \
  "$trace_path" "$log_path" "$csv_path"
