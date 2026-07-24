# Notes

## Headline measurement

At the trainer's density — 3.41 basis points, 7.34 nnz/row on a
5376x21504 projection — the spmv inner loop is bound by the **reduction
chain**, not by addressing or cache misses. Diagnostics: the gather stream
and a sequential-access version of the same op count cost identically
(3.41 vs 3.42 refcyc/nnz), and folding the operand into an L1-resident
window recovers only 10%.

The arm that wins is four independent accumulators breaking that chain:
**-50% to -81% against the trainer's loop, across every support
distribution and density tested.**

## Correction to an earlier claim in this session

The projection/tagged-access win of 20-30% **is an artifact of uniform
synthetic support.** Clustered, banded, and power-law supports cut the
hand-rolled baseline from 25.4 to ~15 refcyc/nnz, and the tagged win goes
to roughly zero. Trained supports cluster. The durable result is the
unrolled arm, not the tagged one.

## spmm is a different problem

`forward_panel_add` against a 256-token panel is **bandwidth-bound**: the
input panel is 21 MB, ten times L2, and each nonzero gathers a random 1 KB
feature vector. Sustained 1.09 flop/cycle against an AVX2 peak near 32.
No inner-loop arrangement fixes this; what would is changing what gets
gathered, which is a support-policy question.

An arm accumulating each row into scratch before a single store — imitating
BLIS's C-in-registers streaming — was **worse at every panel size >= 16**
(+11% to +13%).

## The PSpaMM lead: resolved, negative

Built as a length-dispatch — `match nnz { 1 => one_fma_body, 2 => two, .. }`
so each row runs a body with exactly its own number of FMAs, no loop, no
induction variable. It loses wherever it differs from the four-accumulator
body:

| tokens | dispatch vs hand | four-accumulator vs hand |
|---:|---:|---:|
| 1 | -67 to -80% | -73 to -83% |
| 16 | **+14 to +16%** | -5 to -8% |
| 64 | -1 to +1% | -5 to +5% |
| 256 | -2 to +9% | +1% |

At `tokens == 1` the two are the same code, so the agreement there says
nothing. Everywhere they differ the dispatch is worse: match arms bloat
I-cache, the branch mispredicts on varying row length, and the axpy at panel
width already has token-level ILP the unroll cannot add to.

**The transferable part of PSpaMM at this density is breaking the reduction
dependency chain, not unrolling the control structure.** The ladder is
deleted rather than left as a knob nobody should turn; the finding is
engraved in `zoo.rs` where the code was.

## Final arm ranking, spmv

Four independent accumulators (`Arm::Unrolled`), against the trainer's loop:

| density | vs hand |
|---:|---:|
| 3.4 bp | -80.2% |
| 6.8 bp | -67.4% |
| 10 bp | -65.1% |
| 100 bp | -73.1% |

Holds across every support distribution tested: uniform -79.7%, clustered
-61.9% and -63.8%, banded -64.1%, power-law -62.0%.

## Measurement hygiene

The first configuration measured in a process reads 2-3x slow from page
faults and frequency ramp. `zoo.rs` calls `warm_the_process()` before any
cell. Without it, a spurious 38 refcyc/nnz appeared at the first density
against 13 for every later cell, and it is indistinguishable from a real
result.

Absolute timings on this machine drift up to +/-12% between runs. Ratios
within a single invocation are the durable quantity.

## Not measured

- **Threading.** `nproc` is 1 on the machine used. Every single-thread
  figure is a hardware constraint, not a controlled variable.
- **Trained supports.** All support distributions here are synthetic.
- **One matrix shape.**
- **Trained supports.** All support distributions here are synthetic, and
  the zoo showed support shape moves the baseline 40%.

## Known rough edges in the crate

- `View::at` returns `Option<&T>`, which assumes values are resident,
  addressable, and borrowable. False for computed values (`UV^T`),
  non-resident tiers, and packed representations. The `Access` tag covers
  those as variants; `at` does not.
- `leapfrog_dot` clones both cursor tuples per iteration. Free for
  `Sparse1dAddress`; a real copy for a heavier address type.
- `LayoutArray` is implemented for `Array` and `View` only. `ProjectArray`
  has one instance: `Array<Csr, T, 2>` -> `View<Sparse1d, T, 1>`.
- `Ragged` does not exist. A mutating support with variable fibers — the
  trainer's births and reaping — has no combinator.
- N-way leapfrog was written and removed. The 2-way form is heterogeneous
  (any two layout types); an N-way form over one type is a different and
  less useful thing.
