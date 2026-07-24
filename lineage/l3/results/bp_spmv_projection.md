# Basis-point spmv: layout projection beats the hand-rolled loop

Author: Carter Schonwald
Date: 2026-07-24 NYC
Machine: Intel Xeon @2.1GHz, AVX2, single core (`nproc` = 1)

## The regime

The trainer's ledger: 29,286,727,680 ambient scalar coordinates, budget
10,000,000 live. Density 3.415e-4 — **3.41 basis points**. At the Gemma-4
FFW projection shape (5376 x 21504) that is 39,467 live coordinates and
**7.34 nnz/row**.

Every sparse-kernel technique tuned at 1-10% density is measuring a
different machine. At 7 nnz/row there is no register blocking to do, no
tile to fill, and no reuse to exploit — the per-row overhead is a fifth of
the total cost.

## What was measured

Baseline A is `SparseMatrix::forward_add` from `src/sparse.rs:1736`,
transcribed verbatim: reach into `csr.row_ptr` / `csr.col_idx`, index a
parallel `val` array by a running offset.

Arm G projects each major-axis line through the layout
(`Csr::major_axis_project`) and iterates the run it hands back.

Outputs are **bitwise identical** at every density.

| density | hand-rolled /nnz | projected run /nnz | delta |
|---|---:|---:|---:|
| 3.41 bp (budget 10M) | 5.45 | 4.36 | **-20.0%** |
| 6.83 bp (budget 20M) | 4.02 | 3.23 | **-19.7%** |
| 10 bp | 3.63 | 2.88 | **-20.8%** |
| 100 bp (1%) | 3.50 | 3.25 | -7.3% |
| 500 bp (5%) | 3.86 | 3.75 | -3.0% |

~20% flat across the basis-point regime, decaying to noise by 1%.

## Why it wins

`major_axis_project(r)` returns a `Sparse1d` holding the row's coordinate
slice and its base buffer position. The caller gets a contiguous run:

```rust
let vals = &val[base..base + coords.len()];
for (v, &c) in vals.iter().zip(coords) { acc += v * x[c as usize]; }
```

Two sequential streams, no per-element bounds check, no `row_ptr[r+1]`
reload. The hand-rolled version re-derives the CSR span on every row and
indexes three arrays by a running offset.

The abstraction is faster because it knows more. The layout can hand over
the invariant instead of making each call site re-derive it, and that
invariant is what the optimizer needed.

The mechanism is per-row, so the advantage amortizes away as rows get
longer — which is why it is invisible at the densities most sparse-kernel
work benchmarks.

## What landed in the crate

`src/elim.rs` — structural elimination of `RSlice` derivations. An
`RSlice<From, To>` value is a proof that a selection takes rank `From` to
rank `To`; `plan_rectilinear_slice` flattened it to a `Vec<AxisSlice>` and
then re-checked the rank it already proves. `ElimSlice` consumes the
derivation in its own shape — one case per constructor, recursing on
`Rest` — so the output rank is derived from the derivation and the only
failure mode left is a genuinely dynamic bounds violation.

`src/sparse1d.rs` — `Sparse1d`, the rank-1 layout a CSR row projects to.
Addresses are buffer positions; `affine_address_shift` is arithmetic
rather than stepping. Passes `assert_core_laws`.

`MajorAxisProject` — `majorAxisProject` from the spec, O(1), borrowing
`col_idx` in place. Plus `project_line`, which drives it from an `RSlice`
derivation.

56 tests green.

## Design point the laws forced

`assert_core_laws` rejected the first `Sparse1d::address_as_usize`, which
returned the parent buffer position. The law requires the enumeration rank
— the ordinal within *this* layout. Those are different things and both
are needed: the rank is a property of the projected layout, the position
is a property of the parent. They are now separate (`address_as_usize` vs
`buffer_position`), and conflating them is exactly what stops a row
projection from indexing its own elements.

## Caveats

Single core; no threading measured anywhere. Synthetic uniform-random
support, not a trained support set — real supports cluster, and clustering
changes the gather pattern. One shape (5376 x 21504). `forward_panel_add`,
the blocked-activation form that training actually calls, is not measured.
