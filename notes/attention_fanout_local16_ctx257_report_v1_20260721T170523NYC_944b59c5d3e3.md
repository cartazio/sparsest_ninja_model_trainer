# Interval fanout and exact-local microsegment probe

Author: Carter Schonwald

Date: 2026-07-21 America/New_York

Status: random-initialization representation probe; not a learned merge-attention result.

## Question

At fixed scalar reconstruction budget, does exact-length interval fanout 3 or 4 improve on binary, and does reserving 16 exact causal-local probabilities improve a tree-compressed far field?

This is a numerical precursor to Carter's proposed learned micro-attention at tree merges. Weighted Helmert contrasts give each contiguous f-ary node `f-1` orthogonal detail coordinates. Every length-N tree has one DC and N-1 details for any tested fanout, including prime N=257; there are no padded children or trailers.

The `local16_tree_f*` arm preserves the newest 16 probabilities exactly and spends the remainder of the same total scalar budget on the far-field interval tree. It does not implement a learned dense microsegment or merge cell.

## Fixed setup

The model and row selection match the preceding context-257 sweep: random-init mini 2048, 24 layers, 32 heads, final query, 768 rows, sparse budget 10,000,019, trainer seed 4085104. The random-control root was freshly generated and recorded as `57fb3d94f26d9dc325003a5d0b20c439cd52c8483774d125cdb66ee88454d2e0`.

The run emitted 89,856 reconstruction records. Raw output is stored outside Git under `../NightRoadZhuLi-runs/2026-07-21/`.

## Fanout result

Median V-weighted head-output relative L2:

| budget | f=2 | f=3 | f=4 | row wins f2/f3/f4 |
|---:|---:|---:|---:|---:|
| 2 | 0.05422 | 0.05491 | 0.05661 | 324 / 293 / 151 |
| 4 | 0.04392 | 0.04382 | 0.04573 | 285 / 290 / 193 |
| 8 | 0.03614 | 0.03606 | 0.03665 | 275 / 287 / 206 |
| 16 | 0.02775 | 0.02787 | 0.02802 | 261 / 276 / 231 |
| 32 | 0.02035 | 0.02047 | 0.02047 | 249 / 292 / 227 |
| 64 | 0.01215 | 0.01230 | 0.01244 | 286 / 256 / 226 |
| 128 | 0.00456 | 0.00460 | 0.00460 | 283 / 259 / 226 |

Binary has a small aggregate edge, but the distributions overlap strongly and ternary wins the most individual rows at budgets 4, 7, 8, 16, 31, and 32. This does not select a learned merge-attention fanout: the transform changes interval geometry, while learned micro-attention also changes depth, kernel utilization, parameterization, and routing.

## Exact-local result

Median output error at the same total scalar budget:

| budget | pure f2 | local16+f2 | pure f3 | local16+f3 | pure f4 | local16+f4 |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 0.02721 | 0.06815 | 0.02740 | 0.06815 | 0.02759 | 0.06815 |
| 32 | 0.02035 | 0.02654 | 0.02047 | 0.02644 | 0.02047 | 0.02656 |
| 64 | 0.01215 | 0.01430 | 0.01230 | 0.01450 | 0.01244 | 0.01430 |
| 128 | 0.00456 | 0.00519 | 0.00460 | 0.00513 | 0.00460 | 0.00516 |

The local16 hybrid improved only 5.9-6.9% of rows at budget 32, 17.3-20.1% at budget 64, and 31.4-33.6% at budget 128, depending on fanout. At this random initialization, copying 16 exact local probabilities usually costs more useful far-field coordinates than it saves.

This is not evidence against localized dense attention. Local dense token interaction and learned merge micro-attention have their own compute and state reuse; they should be compared at matched whole-layer FLOPs, not forced to surrender the same tiny post-hoc probability-coordinate budget.

## Consequence for the learned tree experiment

The next model-level topology should not encode binary `left/right` as the public object. Store an exact child range and test fanouts 2, 3, 4 plus a mixed-radix schedule. At each merge, compare:

1. dense self-attention among all child slots;
2. parent-slot cross-attention into child slots;
3. the narrower forced cross-product cell from the current binary probe.

Keep separate switches for dense token microsegments, merge micro-attention, upward summaries, downward revision, shifted phases, anchor spines, and semantic cross-links. Measure total layer FLOPs, memory traffic, loss, exact downstream gradients, routing load, and M4 kernel occupancy.

## Runtime and artifacts

Wall time was 19.15 seconds; maximum resident set size was 1,457,094,656 bytes; swap count was zero.

- Raw external log: `../NightRoadZhuLi-runs/2026-07-21/attention_fanout_local16_ctx257_v1_20260721T170523NYC_432d3227caf2.log`
  - SHA3-256: `432d3227caf21c4602cdec9429c614bed8f7c5761ccc38a1896fe59db125d029`
- External timing log: `../NightRoadZhuLi-runs/2026-07-21/attention_fanout_local16_ctx257_time_v1_20260721T170523NYC_0412fc1f2c13.log`
  - SHA3-256: `0412fc1f2c138104d51692c3136e8d65f8018d13b8a9b05e05f747daae0bca58`
