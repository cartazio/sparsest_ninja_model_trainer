# Exact online-attention oracle A/B

Author: Carter Schonwald
Captured: 2026-07-21 10:12 America/New_York
Machine: MacBook Pro, Apple M4 Pro, 48 GiB unified memory
Code base: `e65445cc28d1d3f95a5f797f48d9bd37cad55a4c` plus the recorded dirty change

## Question

Can the current full causal-attention trainer remove materialized softmax probability
rows without changing model semantics, and what memory-for-compute exchange does that
produce before tiling or architecture changes?

## Arms

- `--attention_impl materialized`: stable softmax rows are retained for backward.
- `--attention_impl online`: forward uses a one-pass running maximum, denominator, and
  value accumulator. It retains Q/K/V/output and one log-normalizer per query/head.
  Backward recomputes each probability from Q/K/LSE. It recomputes scores twice and does
  not allocate a probability or `dP` query row.

Both arms use the same causal support, projections, seeds, corpus, model configuration,
and hand-written adjoint.

## Verification

- Direct two-layer model comparison: loss and tied-embedding adjoint agree within the
  declared `2e-5` tolerance.
- Finite-difference embedding checks pass for both attention implementations.
- Full profiling test suite: 69 active tests passed; 5 benchmark tests ignored.
- Allocation-profile build passed.

## Controlled configuration

Mini transformer: 24 layers, `d_model=2048`, 32 query heads, 32 KV heads,
`d_head=64`, `d_ff=4096`, rank zero, sparse budget `10,000,019`, batch one, one
training step, no validation windows, no gradient check, no checkpoint, G8 arm, seed
`4,085,104`, corpus `data/scisci_gutenberg.bin`.

The allocation-profile binary was measured with `/usr/bin/time -l`. Context arms were
run sequentially. Reported maximum RSS values are bytes from macOS `time`; allocation
bytes are cumulative requested payload, not simultaneous residency.

## Results

| Prime context | Implementation | Loss | Trainer wall | Process wall | Maximum RSS | Forward allocation | Backward allocation |
|---:|---|---:|---:|---:|---:|---:|---:|
| 257 | materialized | 5.9895 | 13.9 s | 17.62 s | 1,448,460,288 | 925,534,732 | 1,115,410,840 |
| 257 | online | 5.9895 | 16.6 s | 20.16 s | 1,346,404,352 | 818,933,260 | 1,013,564,824 |
| 1021 | materialized | 6.0435 | 169.1 s | 172.62 s | 5,182,488,576 | 4,874,922,716 | 5,629,410,104 |
| 1021 | online | 6.0435 | 223.2 s | 226.71 s | 3,457,400,832 | 3,253,327,580 | 4,026,652,472 |

At context 257, online saves 102,055,936 peak-RSS bytes (7.05%) and costs 14.42%
process wall. At context 1021, it saves 1,725,087,744 bytes (33.29%, 1.606613 GiB)
and costs 31.33% process wall.

## Mechanism check

For full causal attention, retained probability payload is

```text
24 layers * 32 heads * T*(T+1)/2 pairs * 4 bytes
```

This predicts 101,846,016 bytes (97.127930 MiB) at 257. The measured RSS saving is
102,055,936 bytes, only 209,920 bytes larger.

At 1021 the probability payload is 1,602,757,632 bytes (1.492684 GiB). Measured RSS
saving is 122,330,112 bytes larger; row allocation metadata, size classes, and allocator
fragmentation contribute to RSS beyond scalar payload. The online backward allocation
reduction is exactly 1,602,757,632 bytes, independently matching the formula.

This establishes that the implementation removed the intended quadratic probability
state. It did not change the quadratic all-pairs arithmetic.

## Interpretation

The online scalar implementation is an oracle/control, not the production kernel. Its
extra Q/K recomputation makes the memory-compute exchange explicit. Tiling, fusion,
NEON, SME, or MLX can improve constants, but exact unrestricted attention remains
quadratic in pair count.

The compute-changing research arm should test a Candès-style structured-plus-sparse
model rather than assume one:

```text
attention = causal local/multiscale background + query-specific sparse innovation
```

Before choosing a recovery basis or routing mechanism, instrument exact attention and
measure top-k mass curves, octave/wavelet coefficient decay, stable rank,
low-rank-plus-sparse residual, sketch recovery error, layer/depth dependence, training
time dependence, distance dependence, and entity-relation dependence.

## Next implementation order

1. Add opt-in exact score/probability observability at selected layers, heads, queries,
   and steps without perturbing default training.
2. Produce compressibility phase diagrams from the materialized oracle.
3. Implement exact tiled online attention and compare scalar, NEON, SME, and MLX paths.
4. Implement causal local plus dyadic/octave summaries as the structured background.
5. Recover or route sparse long-range innovations using measured support, not assumed
   sparsity; keep entity anchors and electrical cross-links as factorial arms.
