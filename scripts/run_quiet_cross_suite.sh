#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

bin=${CML_BIN:-target/release/sparse_cml}
data=${CML_DATA:-data/scisci_gutenberg.bin}
steps=${CML_STEPS:-200}
out=${CML_OUT:-output/quiet_cross_200}
mkdir -p "$out"

for seed in 4085104 4085105 4085106; do
  id="seed${seed}_g8_paths_quiet_cross"
  log="$out/${id}.log"
  printf 'SUITE_START id=%s utc=%s\n' "$id" "$(date -u +%FT%TZ)"
  stdbuf -oL -eL "$bin" \
    --transformer 1 --data "$data" \
    --arch mini --d_model 512 --n_layer 20 \
    --n_head 8 --n_kv_head 8 --d_head 64 --d_ff 1024 \
    --sparse_budget 1000000 --rank 0 --seq_len 8 \
    --steps "$steps" --warmup_steps 20 --regularization_ramp 20 \
    --grace 12 --k_evict 4 --reap_rate 0.10 --reap_cap 0.005 \
    --lr 0.0001 --seed "$seed" --perf_events 1 \
    --arm g8 --check_every 5 --g8_tile 64 --g8_paths 128 \
    --g8_solver ac2 --g8_ac_k 2 --g8_conductance_span 1 \
    --g8_resistance_dims 0 --g8_leverage_tiles 0 --g8_bridge_tiles 0 \
    --g8_quiet_tiles 2 --stem "$out/$id" >"$log" 2>&1
  if ! grep -q '^# FINAL density ' "$log"; then
    printf 'SUITE_FAIL id=%s status=missing_final_record\n' "$id"
    exit 65
  fi
  final=$(awk -F '\t' -v steps="$steps" '$1 == steps {line=$0} END {print line}' "$log")
  printf 'SUITE_DONE id=%s trajectory=%s\n' "$id" "$final"
done

printf 'SUITE_COMPLETE utc=%s\n' "$(date -u +%FT%TZ)"
