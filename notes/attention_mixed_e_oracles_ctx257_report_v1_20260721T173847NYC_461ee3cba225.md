# Mixed-arity adaptive attention-tree reconstruction at context 257

Author: Carter Schonwald

Date: 2026-07-21 America/New_York

## Question

Does an exact-length ordered tree with mixed binary/ternary fanout gain useful
representation efficiency when its interval cuts adapt to an attention row?

This experiment compares three mixed-arity trees:

- `tree_e_balanced`: deterministic 2/3 fanout targeting geometric mean `e`,
  with uniformly balanced token-count cuts;
- `tree_e_mass_oracle`: the same fanout rule, with cuts approximately
  equalizing exact attention probability mass;
- `tree_e_value_oracle`: the same fanout rule, with cuts approximately
  equalizing `p_j ||V_j - sum_i p_i V_i||_2`.

Binary, ternary, and quaternary balanced interval trees remain controls. Every
tree is exact at full coefficient budget, uses only real intervals, and has no
padding or cleanup trailers.

## Run

One fixed corpus window was evaluated through all 24 layers and 32 heads of the
current context-257 model: 768 exact attention rows. Fifteen scalar coefficient
budgets produced 124,416 reconstruction records in 20.25 seconds, with 1.48 GB
maximum resident set size.

The reconstruction control seed was freshly sampled from system entropy:
`ce88639adcd071749fbed5cea338d6a8c8f834625a06a96c25ad68600f959a7b`.

## Median relative output error

| Budget | Binary | Ternary | Quaternary | Mixed-e balanced | Mass oracle | Value oracle |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.054215 | 0.054906 | 0.056612 | 0.054990 | 0.053990 | 0.052887 |
| 4 | 0.043922 | 0.043820 | 0.045733 | 0.043704 | 0.043126 | 0.043233 |
| 8 | 0.036135 | 0.036060 | 0.036646 | 0.035586 | 0.034716 | 0.035087 |
| 16 | 0.027748 | 0.027873 | 0.028017 | 0.027800 | 0.027366 | 0.027434 |
| 32 | 0.020350 | 0.020473 | 0.020466 | 0.020546 | 0.019750 | 0.019837 |
| 64 | 0.012154 | 0.012297 | 0.012436 | 0.012169 | 0.011791 | 0.011682 |
| 128 | 0.004562 | 0.004597 | 0.004604 | 0.004558 | 0.004304 | 0.004338 |

At budget 32, mass-adaptive cuts beat balanced mixed-e cuts on 60.7% of rows;
value-adaptive cuts beat them on 59.6%. The per-row median error ratios were
0.963 and 0.960 respectively. Their aggregate medians also beat the binary
baseline by 2.95% and 2.52%.

At budget 128, value-adaptive cuts beat balanced mixed-e cuts on 61.1% of rows,
with a 0.941 median per-row ratio. The gain vanishes near the exact budget of
256, as expected: topology should matter least when nearly every basis
coefficient is retained.

## Depth is heterogeneous

At budget 32, median relative output errors by selected layer were:

| Layer | Binary | Mixed-e balanced | Mass oracle | Value oracle |
|---:|---:|---:|---:|---:|
| 0 | 0.206031 | 0.214902 | 0.188242 | 0.191626 |
| 11 | 0.018817 | 0.019087 | 0.018649 | 0.018133 |
| 23 | 0.015247 | 0.015593 | 0.015978 | 0.015235 |

Adaptive topology has substantial early-layer headroom but is not uniformly
better. A router should therefore be allowed to retain balanced cuts or choose
different priorities by layer and head.

## Interpretation limits

This is a representational oracle experiment, not yet a deployable attention
mechanism.

- All interval methods retain coefficients selected using the exact attention
  row.
- The mass topology additionally reads that exact row before choosing cuts.
- The value topology additionally reads exact values and the exact attention
  output.
- No learned Q-to-interval router, cached merge state, virtual splay traversal,
  or micro-attention merge cell was measured here.

The result is evidence that adaptive ordered cuts have usable headroom. It is
not evidence that probability mass is the final routing signal: the value
oracle is only intermittently better than the simpler mass oracle, and both
lose on many individual rows.

## Next experiment

Train a small routing scorer from query vectors and cached interval summaries
to imitate whichever candidate cut most reduces exact output error. Keep a
stable exact 2/3 substrate and express the selected route as a virtual splay,
then compare additive, parent-query cross-attention, and full micro-attention
merge cells at matched parameters, FLOPs, and memory traffic.
