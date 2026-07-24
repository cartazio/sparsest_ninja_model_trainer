---
title: "Sparse Kernels at Basis-Point Density"
subtitle: "Background, prior art, and measurements for the never-materialised weight regime"
author: "Carter Schonwald"
date: "2026-07-24, NYC"
---

# The regime

The trainer's ledger is exact: **29,286,727,680 ambient scalar coordinates,
budget 10,000,000 live**. That is a density of $3.415 \times 10^{-4}$ —
**3.41 basis points**. The 20M budget is 6.83 bp.

At the Gemma-4-31B feed-forward projection shape ($5376 \times 21504$, 115.6M
ambient coordinates) this works out to 39,467 live coordinates and
**7.34 nonzeros per row**.

That number is the whole story. Nearly every technique in the sparse-kernel
literature is developed and benchmarked at 1–10% density, where a row has
hundreds or thousands of nonzeros. At 7.34 nnz/row:

- there is no register blocking to do — there is nothing to block;
- there is no tile to fill — a $6 \times 16$ tile holding one live scalar
  wastes 95 multiply-adds;
- there is no reuse to exploit — two rows almost never share a column;
- the per-row fixed cost is a fifth of total runtime rather than a rounding
  error.

Techniques tuned an order of magnitude denser are measuring a different
machine.

# What the neighbours do

## BLIS and the packing tradition

The [BLIS decomposition](https://link.springer.com/article/10.1007/s11227-022-05003-3) is the reference structure for dense GEMM. The buffer
$A_c$ is packed into micro-panels of $m_r$ rows and $B_c$ into micro-panels
of $n_r$ columns; the loop nesting and cache parameters are chosen so $B_c$
stays resident in L3 and $A_c$ in L2 while $C$ streams from memory through
the registers. The packing routines exist so that the micro-kernel sees unit
stride.

Two things follow for this regime.

**Spmv has no $B$ panel.** Matrix-times-vector has nothing to pack on the
right, which is why the entire BLIS apparatus contributes nothing to
`forward_add`. The kernel there is a dependency chain, not a blocking
problem. The apparatus applies to `forward_panel_add` — the sparse operator
against a whole token panel — because that is spm**m** and does have a right
operand.

**Packing has a small-operand floor.** [BLASFEO's authors](https://arxiv.org/pdf/1704.02457) note that BLIS's
pack-everything approach "gives particularly poor performance for small
[matrices] ... the performance ramps up much more slowly for matrices up to
about 50." A 7-nonzero row is deep inside that floor: the pack costs more
than it returns.

## [PSpaMM / LIBXSMM](https://arxiv.org/pdf/1903.11521): unroll the sparsity into instructions

The most directly relevant idea. Sparse matrix multiplication is implemented
by *removing* every instruction that multiplies by zero or becomes
unnecessary, with the control structures — row-index and column-pointer
arrays — completely unrolled away. One fused multiply-add is emitted per
nonzero.

The limit is instruction cache, not data cache: the threshold is
approximately the L1i size divided by the size of an FMA instruction. For
this shape, whole-matrix unrolling emits 39,467 FMAs and overruns a 32 KB
L1i by roughly $6\times$.

**Per-row unrolling is a different matter.** Seven FMAs per row fits
trivially, and it deletes the `col_idx` load entirely for any row whose
support is stable between rebuilds. The trainer's support *is* stable between
collection boundaries. This is the most promising unexplored lead.

## [Rosko](https://arxiv.org/pdf/2307.03930): row-skipping outer products

The closest published work to this regime. Rosko derives sparse CPU kernels
analytically from hardware characteristics — no auto-tuning, no search —
and targets 65% to 99.8% sparsity, reporting up to $6.5\times$ runtime
reduction against vendor-optimised libraries on Intel and ARM.

99.8% sparse is 20 basis points: still six times denser than the trainer's
budget, but the same family, and it beats the vendor libraries. Worth reading
in full rather than in summary.

## What exists on GPU, and why it does not transfer

Block-sparse attention on GPU is a solved and crowded problem:
[FlashInfer](https://github.com/flashinfer-ai/flashinfer) (NVIDIA/CMU/UW) is the
default backend in vLLM and SGLang, MIT HAN Lab's
[Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention)
covers token- and block-granular streaming patterns, and MiniMax's
[MSA](https://arxiv.org/abs/2606.13392) reports $28.4\times$ attention-compute reduction at 1M
context in a shipped 109B model.

None of it transfers. Those are attention-pattern kernels at 3–20% density
on tensor cores. The weight-sparsity regime at 3.4 bp on CPU has, as far as a
survey turns up, one prior artifact: a 2024 Graphcore blog post implementing
[SparQ](https://graphcore-research.github.io/2024-09-08-llama-cpp-sparq/) as a hand-written ggml kernel. Not a library — a blog post.

## Layout algebras

[CuTe](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html) (CUTLASS 3.x) is the closest living relative of the layout algebra, with
hierarchical shape/stride tuples and composition, complement, and logical
division. Its layouts map coordinates to *integer offsets*, which means CSR
is not expressible: CSR requires an address carrying `(row, offset)` to
decode in $O(r)$.

[MLIR's SparseTensor dialect](https://fredrikbk.com/publications/mlir-sparse.pdf) and TACO take the other branch — per-axis
`dense`/`compressed` attributes, giving $2^d \cdot d!$ formats for a
$d$-dimensional tensor — but the address exists only inside generated code.
There is no address value to hold, hint with, or seek from.

# Measurements

Machine: Intel Xeon @2.1 GHz, AVX2, **single core** (`nproc` = 1). Support is
synthetic uniform-random, which is a real limitation: trained supports
cluster, and clustering changes the gather pattern.

## Spmv: what the cycles are actually doing

Baseline is `SparseMat::forward_add`, transcribed verbatim.

| probe | refcyc/nnz | share |
|---|---:|---:|
| full kernel | 5.65 | 100% |
| gather stream only | 3.41 | 60% |
| sequential FMA, same op count | 3.42 | — |
| row loop, no inner work | 0.41 | 7% |
| full kernel, `x` folded into L1 | 5.06 | 90% |

The gather and the sequential-access version cost **the same**, and folding
`x` into a 32 KB L1-resident window recovers only 10%. So it is neither
gather latency nor cache misses. What remains is that at 7.34 nnz/row there
is no instruction-level parallelism: a serial `acc +=` chain about seven long,
restarted every row, with a loop-carried FP-add latency nothing hides.

**The bottleneck is the reduction, not the addressing.**

## Spmv: projection versus hand-rolled

Projecting each major-axis line through the layout, then iterating the
contiguous run it returns. Outputs bitwise identical at every density.

| density | hand-rolled /nnz | projected /nnz | delta |
|---|---:|---:|---:|
| 3.41 bp (budget 10M) | 5.45 | 4.36 | **−20.0%** |
| 6.83 bp (budget 20M) | 4.02 | 3.23 | **−19.7%** |
| 10 bp | 3.63 | 2.88 | **−20.8%** |
| 100 bp (1%) | 3.50 | 3.25 | −7.3% |
| 500 bp (5%) | 3.86 | 3.75 | −3.0% |

Roughly 20% flat across the basis-point regime, decaying to noise by 1%.

The mechanism is per-row: the projection hands back a contiguous run and its
base, so the inner loop is two sequential streams with no bounds check per
element and no `row_ptr[r+1]` reload. The hand-rolled version re-derives the
CSR span on every row and chases a running offset through three arrays. The
advantage amortises away as rows lengthen, which is exactly why it is
invisible at the densities most sparse-kernel work benchmarks.

With a tagged-union inner loop — one match per row, straight-line arm, no
per-element `Option` — the same comparison reaches **−26.9% to −30.3%**.

## Spmm: the call training actually makes

`forward_panel_add` applies the operator to a whole token panel. Panels are
feature-major, so each nonzero axpys a contiguous token vector: arithmetic
intensity is `n_tokens` per nonzero rather than 1.

| tokens | panel size | hand /nnz | tagged /nnz | tagged vs hand | flop/cyc |
|---:|---:|---:|---:|---:|---:|
| 1 | 84 KB | 24.20 | 16.07 | −33.6% | 0.12 |
| 16 | 1.3 MB | 27.88 | 27.74 | −0.5% | 1.15 |
| 64 | 5.4 MB | 70.76 | 62.12 | −12.2% | 2.06 |
| 256 | 21.5 MB | 467.85 | 461.15 | −1.4% | 1.11 |

**This is bandwidth-bound, not compute-bound.** At 256 tokens the input panel
is 21 MB — ten times L2 — and every nonzero gathers a random 1 KB feature
vector out of it. Sustained throughput is 1.09 flop/cycle against an AVX2
peak near 32.

A third arm accumulating each row into scratch before a single store —
intended to imitate BLIS's C-in-registers streaming — was **worse at every
panel size ≥ 16** (+11% to +13%). At 7.34 nnz/row, paying a scratch pass over
`n_tokens` floats to avoid touching the output vector seven times is a bad
trade. It wins only at `tokens = 1`, where the scratch is a single float.

# What this implies

**Kernel structure is not the lever for spmm at this density.** The panel
kernel is a gather-bandwidth problem, and no inner-loop arrangement fixes it.
What would change the picture is changing *what gets gathered* — the column
distribution of the support — which is a question about the support-set
policy and the layout, not about the loop.

**Kernel structure is the lever for spmv**, worth a flat 20–30%, because
there the cost is per-row fixed overhead and a short dependency chain, both
of which the projection and the tagged inner loop address directly.

**The unexplored lead is per-row instruction unrolling.** Seven FMAs fits
L1i comfortably, deletes the coordinate load, and the trainer's support is
stable between collection boundaries — exactly the precondition PSpaMM needs.

# References

**Dense kernel structure**

- Micro-kernels for portable and efficient matrix multiplication in deep learning (BLIS packing) — <https://link.springer.com/article/10.1007/s11227-022-05003-3>
- BLASFEO: basic linear algebra subroutines for embedded optimization — <https://arxiv.org/pdf/1704.02457>

**Sparse CPU kernels**

- Rosko: Row Skipping Outer Products for Sparse Matrix Multiplication Kernels — <https://arxiv.org/pdf/2307.03930>
- YATeTo / PSpaMM, sparsity unrolled into instructions — <https://arxiv.org/pdf/1903.11521>
- Speeding up LLM inference using SparQ Attention and llama.cpp — <https://graphcore-research.github.io/2024-09-08-llama-cpp-sparq/>

**Sparse attention on GPU**

- FlashInfer — <https://github.com/flashinfer-ai/flashinfer>
- Block-Sparse-Attention, MIT HAN Lab — <https://github.com/mit-han-lab/Block-Sparse-Attention>
- MiniMax Sparse Attention — <https://arxiv.org/abs/2606.13392>; code <https://github.com/MiniMax-AI/MSA>
- Efficient Streaming Language Models with Attention Sinks — <https://arxiv.org/pdf/2309.17453>

**Layout algebras**

- CuTe layout algebra, CUTLASS — <https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html>
- A note on the algebra of CuTe Layouts, Jay Shah / Colfax — <https://research.colfax-intl.com/wp-content/uploads/2024/01/layout_algebra.pdf>
- Compiler Support for Sparse Tensor Computations in MLIR — <https://fredrikbk.com/publications/mlir-sparse.pdf>
- UniSparse: An Intermediate Language for General Sparse Format Customization — <https://arxiv.org/pdf/2403.05802>

# Caveats

Single core throughout; no threading measured anywhere, and the box cannot
measure it. Synthetic uniform-random support, where trained supports cluster.
One matrix shape. Absolute timings on this shared machine drift by up to
±12% between runs, so ratios within a single invocation are the durable
quantity and absolute cycle counts are indicative only.
