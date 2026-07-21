# NightRoad M4 sparse/dense performance lint

Author: Carter Schonwald

Date: 2026-07-21 America/New_York

## Scope

Machine: 48 GB M4 Pro MacBook Pro. The controlled sparse workload is a
17-layer byte transformer with `d_model=768`, `d_ff=1536`, 12 query heads,
12 KV heads, `d_head=64`, prime context 257, 100,270,080 ambient linear
coordinates, and 1,000,003 initially live scalar CSR coordinates. The run seed
is `10668995530976498039`; the corpus is the 2,997,536-byte
`data/scisci_gutenberg.bin`, SHA3-256
`0cf693ffd55781c1ad70fffe54a417ad49f669a23f1cc89be0e55c2bc353f825`.

Raw profiler, timing, trace, and training logs live outside Git under
`/Users/carter/Documents/NightRoadZhuLi-runs/2026-07-21/`.

## Implemented kernel boundaries

- Materialized causal attention uses explicit head-major panels and Apple
  Accelerate SGEMM for QK transpose, probability-value multiplication, and
  their hand-written adjoints.
- Scalar sparse support stays CSR. A projection traverses each CSR coordinate
  once and broadcasts its scalar weight over a 16-token NEON panel.
- `PaddedDense<R>` separates exact logical shape from a larger dense
  allocation. Manifest traversal skips allocation padding. Thus context 257 is
  represented by a 272-token physical edge without inventing 15 logical
  tokens.
- `--projection_impl scalar|panel` is an in-binary A/B control. The full-model
  prime-context oracle compares loss and every embedding adjoint; the
  sparse-matrix oracle additionally compares forward values, input adjoints,
  weight adjoints, and chronological side-energy state.

## Results

Replacing scalar attention loops with Accelerate reduced the earlier
materialized-attention 20-step control from 60.89 seconds real / 58.222 seconds
measured end-to-end to 16.08 seconds real / 13.427 seconds end-to-end. Attention
forward fell from 12.186 to 0.576 seconds and attention backward from 34.023 to
0.644 seconds. The loss printed identically for that controlled run.

The current same-binary scalar-versus-panel projection A/B disabled startup
gradient checking and validation, enabled the same region instrumentation, and
used identical seeds and sampled windows:

| projection | train loss | real seconds | end-to-end seconds | linear forward seconds | max RSS |
|---|---:|---:|---:|---:|---:|
| scalar | 3.4551 | 15.52 | 12.982 | 3.287 | 522,272,768 B |
| 16-token panel | 3.4551 | 14.55 | 12.091 | 2.155 | 541,163,520 B |

The panel is 6.25% faster by process real time and 6.86% faster by measured
end-to-end time (1.074x). Linear forward is 34.43% faster. Backward projection
time currently regresses because each operator independently reformats
token-major rows into feature-major panels and back.

A copy-loop experiment that made panel writes contiguous but read across 257
separately allocated token rows regressed to 16.36 seconds real / 13.763 seconds
end-to-end. It was rejected. The next optimization should extend panel lifetime
across sibling projections: Q/K/V share one normalized-input panel, and G/U
share another. This removes conversions instead of merely reversing a
cache-hostile loop.

Native target flags plus LLVM `no-infs`, `no-nans`, and fast contraction did
not improve the Accelerate-attention control (16.17 versus 16.08 seconds), so
that arm was rejected for now.

## Dense quality control

The dependency-minimal MLX FP32 dense baseline has exactly 100,270,080 linear
weights and 100,493,568 total parameters. It reproduces the Rust legacy
SplitMix64 window stream byte-for-byte. With fresh CSPRNG run seed
`9536248484853240863`, 1,000 steps took 111.172 seconds and used approximately
2.260 GB peak Metal memory. Fixed-validation loss moved from 3.235072 at step
50 to 2.202145 at step 1,000. This is the current dense loss/validation control;
the matched sparse 1,000-step trajectory remains pending after the kernel lint.

## Decision

Keep Accelerate materialized attention, `PaddedDense`, the panel projection
path, and the scalar A/B arm. Keep fast-math rejected. Do not commit raw run
logs. Next, preserve panel representations across sibling operators before
starting the matched sparse 1,000-step experiment.
