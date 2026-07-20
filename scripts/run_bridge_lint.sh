#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p output/g8_bridge_lint

exec "${CML_BIN:-target/release/sparse_cml}" \
  --transformer 1 \
  --data "${CML_DATA:-data/scisci_gutenberg.bin}" \
  --arch mini --arm g8 \
  --d_model 512 --n_layer 20 \
  --n_head 8 --n_kv_head 8 --d_head 64 --d_ff 1024 \
  --sparse_budget 1000000 --rank 0 \
  --seq_len 8 --steps "${CML_STEPS:-10}" \
  --warmup_steps 1 --check_every 2 \
  --g8_tile 64 --g8_paths 128 \
  --g8_resistance_dims 4 --g8_leverage_tiles 2 --g8_bridge_tiles 2 \
  --g8_solver ac2 --g8_ac_k 2 --g8_conductance_span 1 \
  --lr 0.0001 --perf_events 1 \
  --stem output/g8_bridge_lint/run
