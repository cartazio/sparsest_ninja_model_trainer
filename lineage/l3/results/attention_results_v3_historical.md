# Streaming/Sink Attention: Layout Algebra vs ggml flash_attn_ext — v3

v1 compared only against ggml's unfused path (overstated). v2 added the fused
flash_attn_ext baseline and found a 16-32K crossover. v3 optimizes the sparse
kernel (same layout, better inner traversal): the crossover is gone — the
layout-algebra kernel wins at every measured size.

Machine: Intel Xeon @ 2.10GHz, AVX2 kernels, single thread, per-head, f32.
Pattern: 128 sinks + 2048 sliding window, causal, d_head=64.
Statistics: criterion, 20 samples/arm, warmup 2s, mean [95% CI], all CIs
non-overlapping.

## Numbers (criterion)

| ctx | ggml flash_attn_ext | sparse v1 | sparse v2 | v2 vs FA |
|-----|--------------------|-----------|-----------|----------|
| 8K  | 168.0 ms [166.1, 169.7] | 279.1 [277.0, 281.4] | 99.9 [98.9, 100.7] | 1.68x |
| 16K | 532.6 ms [526.5, 540.0] | 614.7 [611.3, 618.2] | 221.1 [217.4, 224.9] | 2.41x |
| 32K | 1783.8 ms [1764.7, 1803.4] | 1291.2 [1278.9, 1303.0] | 454.8 [447.9, 463.9] | 3.92x |

Unfused ggml (mul_mat/softmax/mul_mat) for reference: 762ms @8K, 3008ms @16K,
OOM @32K (12.8 GB allocation).

Correctness: worst abs err vs dense oracle 6-7e-8 across three
(ctx, sink, window) configs, vectorized exp included.

## Scaling per context doubling (criterion means)

FA: 3.17x, 3.35x (ctx^2, softened by masked-block skipping)
sparse v2: 2.21x, 2.06x (linear in live tiles)

The win is flat-out at every size AND grows with context. Extrapolated 64K:
FA ~5.9s vs sparse ~0.94s (~6.3x) — extrapolation, not measured.

## What changed v1 -> v2 kernel (15 -> 42 GF/s inner throughput)

1. K pre-transposed once per head into per-tile [d_head][8] slabs. The score
   tile becomes a GEMM microkernel: 8 ymm accumulators (one per query row),
   inner d-loop does 1 kT vector load + 8 q broadcasts + 8 FMAs. Zero
   horizontal sums (v1 did 64 hsum sequences per tile). Cost: one 5ms
   transpose pass at 32K vs 429ms/attention pass.
   This is a LAYOUT change, not a kernel trick — the thesis in one line.
2. Analytic full/boundary tile classification (3 integer compares). Interior
   tiles run branch-free: no mask, no -inf paths, no p==0 checks. In the
   sink+window band nearly all live tiles are interior.
3. Vectorized exp (Cephes-style AVX2, 8-wide) in the online-softmax fold;
   scalar libm exp survives only on boundary tiles.

## Method

- ggml at commit 0a50d99, -DGGML_NATIVE=ON, FFI-linked into one Rust process
  with both kernels; identical inputs, mask semantics, thread count (1).
- FA mask: F16, GGML_KQ_MASK_PAD-padded, -inf outside sink∪window∩causal.
- Sanity: llama-bench with TinyLlama-1.1B Q4_K_M runs on this box
  (51.4 tok/s prefill @2048, 1 thread).

## Scope and caveats

- Isolated attention op, prefill shape (all queries x all keys), one head,
  synthetic data. Not decode, not end-to-end prefill, no GQA.
- One sparsity pattern at one (sink, window) point; density covaries with
  ctx (23% / 12.4% / 6.4%). Fixed-density sweeps and scattered patterns
  (dilated windows, block-topology from expander attention) unmeasured.
  Sink+window is locality-friendly to the sparse kernel.
- Single thread; multithread scaling unmeasured for both.
- f32 KV inputs both sides (FA converts internally).
- Single shared cloud machine; cross-session drift observed at the ~10% level.
