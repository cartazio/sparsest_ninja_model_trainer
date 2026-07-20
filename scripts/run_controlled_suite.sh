#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

bin=${CML_BIN:-target/release/sparse_cml}
data=${CML_DATA:-data/scisci_gutenberg.bin}
steps=${CML_STEPS:-200}
out=${CML_OUT:-output/controlled_200}
seed=${CML_SEED:-4085104}
mkdir -p "$out"

common=(
  --transformer 1 --data "$data"
  --arch mini --d_model 512 --n_layer 20
  --n_head 8 --n_kv_head 8 --d_head 64 --d_ff 1024
  --sparse_budget 1000000 --rank 0 --seq_len 8
  --steps "$steps" --warmup_steps 20 --regularization_ramp 20
  --grace 12 --k_evict 4
  --reap_rate 0.10 --reap_cap 0.005
  --lr 0.0001 --seed "$seed" --perf_events 0
)

run_arm() {
  local id=$1
  shift
  local log="$out/${id}.log"
  printf 'SUITE_START id=%s utc=%s\n' "$id" "$(date -u +%FT%TZ)"
  {
    printf '# suite_id=%s seed=%s steps=%s warmup=20 grace=12\n' \
      "$id" "$seed" "$steps"
    printf '# suite_args='; printf ' %q' "$@"; printf '\n'
    stdbuf -oL -eL "$bin" "${common[@]}" --stem "$out/$id" "$@"
  } >"$log" 2>&1
  local status=$?
  if (( status != 0 )); then
    printf 'SUITE_FAIL id=%s status=%s\n' "$id" "$status"
    return "$status"
  fi
  local final
  final=$(awk -F '\t' '$1 == steps {line=$0} END {print line}' steps="$steps" "$log")
  if [[ -z "$final" ]] || ! grep -q '^# FINAL density ' "$log"; then
    printf 'SUITE_FAIL id=%s status=missing_final_record\n' "$id"
    return 65
  fi
  printf 'SUITE_DONE id=%s trajectory=%s\n' "$id" "$final"
}

# The static arm retains its initially random support. G1 and G2 are the historical CML
# controls. G6 isolates the temporal/regularization law used by G8 without electrical births.
run_arm static_random --arm g1 --check_every 0
run_arm cml1_g1 --arm g1 --check_every 5
run_arm cml2_g2 --arm g2 --check_every 5
run_arm temporal_g6 --arm g6 --check_every 5

g8=(--arm g8 --g8_tile 64 --g8_paths 128 --g8_solver ac2 --g8_ac_k 2 \
    --g8_conductance_span 1)
run_arm g8_paths "${g8[@]}" \
  --check_every 5 --g8_resistance_dims 0 --g8_leverage_tiles 0 --g8_bridge_tiles 0
run_arm g8_paths_leverage "${g8[@]}" \
  --check_every 5 --g8_resistance_dims 4 --g8_leverage_tiles 2 --g8_bridge_tiles 0
run_arm g8_paths_bridges "${g8[@]}" \
  --check_every 5 --g8_resistance_dims 4 --g8_leverage_tiles 0 --g8_bridge_tiles 2
run_arm g8_paths_bridges_leverage "${g8[@]}" \
  --check_every 5 --g8_resistance_dims 4 --g8_leverage_tiles 2 --g8_bridge_tiles 2
run_arm g8_paths_quiet_cross "${g8[@]}" \
  --check_every 5 --g8_resistance_dims 0 --g8_leverage_tiles 0 --g8_bridge_tiles 0 \
  --g8_quiet_tiles 2

printf 'SUITE_COMPLETE utc=%s\n' "$(date -u +%FT%TZ)"
