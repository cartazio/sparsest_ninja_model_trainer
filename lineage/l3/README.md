# numerical-layout — session snapshot

Author: Carter Schonwald
Snapshot: 2026-07-24 NYC

Working snapshot from one session. Not a release. Read `NOTES.md` before
trusting anything here.

## Contents

| path | what |
|---|---|
| `numerical-layout/` | the layout crate — 72 tests + doctest green |
| `bp-bench/` | basis-point sparse kernel experiments, incl. the zoo |
| `tiled-bench/` | attention kernel experiments (earlier arc) |
| `background.md` / `.pdf` | prior art and measurements, with references |
| `results/` | measurement writeups, incl. the attention arc |
| `patches/` | crate deltas against the trainer's in-tree copy |
| `requirements_verbatim.md` | instructions extracted from prior transcripts |

## Two arcs

This snapshot covers two separate pieces of work.

**Attention** (`tiled-bench/`, `results/attention_results.md`) — streaming
sink+window attention against ggml's fused `flash_attn_ext`. Sparse 2.48x at
8K and 3.45x at 16K; causal-dense 1.39x and 1.21x. The composed kernel is
driven entirely by `Nest<Csr, Dense::row([16,6])>` with typed operand fibers,
at zero measurable overhead against the hand-rolled equivalent.

**Basis-point weight sparsity** (`bp-bench/`, `NOTES.md`) — the trainer's own
regime: 3.41 bp, 7.34 nnz/row. Different problem, different answers. The
attention conclusions do not transfer; tile shapes and cache blocking are
meaningless at 7 nonzeros per row.

## Build

```
cd numerical-layout && cargo test
cd ../bp-bench && cargo run --release --bin zoo -- support
```

The benches path-depend on `../numerical-layout`.

## What's new in the crate this session

- `access.rs` — `Access` tagged union for inner loops: one match per
  projection, straight-line arm, no per-element `Option`.
- `leapfrog.rs` — `leapfrog_dot`, format-agnostic sparse dot product.
  Two cursors, `seek_ge_from` (hinted), `compare_index` for ordering,
  `next_addr` to step. Joins any two rank-1 layouts; `Sparse1d` against
  `Dense` needs no special case.
- `sparse1d.rs` — `Sparse1d`, the rank-1 layout a CSR row projects to,
  plus `MajorAxisProject` (the spec's `majorAxisProject`, O(1)).
- `layout_array.rs` — `LayoutArray` / `LayoutArrayMut` / `ProjectArray`,
  and `View`, the borrowed counterpart of `Array`. Projection yields
  another `LayoutArray` over the projected layout.
- `elim.rs` — structural elimination of `RSlice` derivations. The output
  rank is derived from the proof, so there is no rank-mismatch error.
- `array.rs` — `Array`, layout plus buffer.
- `fibered.rs` — `Fibered`: `base` / `fiber_at` / `outer_addresses`.

## Fixes to existing code

- `Csr::next_addr` / `prev_addr` — O(1) amortised using the row carried in
  the address. Was a binary search per step, violating the spec's own
  complexity requirement.
- `Nest::address_pop_count` — closed form. Was an O(n) `next_addr` walk
  that made depth-3 nesting uncomputable.
- `Nest::address_rank` — added; was missing.
- `PagedRow` / `PagedCol` — O(1) chunk lookup when chunks are uniform.
- `address_as_usize` renamed `address_rank`, derived from
  `address_pop_count`, and documented as a count rather than an offset.
