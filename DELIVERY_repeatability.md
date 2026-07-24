# Repeatability iteration — 2026-07-22 NYC

Author: Carter Schonwald

Focused on making the "add a new cell" pattern **mechanical**. Same three
files, same three tests, same one-line factory registration. No more
20-line-per-row bake-off duplication, no more per-cell `seeded()` helpers,
no more hand-rolled grad-check tests for every new type.

## What changed

### 1. `test_util` — one place for deterministic random helpers

`crates/semantic-cells/src/test_util.rs`. Public functions:

```rust
pub fn seeded_uniform(seed: u64, n: usize) -> Vec<f32>
pub fn seeded_normal(seed: u64, n: usize) -> Vec<f32>
pub fn normalized(v: Vec<f32>) -> Vec<f32>
```

The LCG-based `seeded_uniform` was previously duplicated in 5 files
(`cells_real`, `cells_complex`, `unitary`, `radial_gate`, `phase_attention`,
`mixed_state`) under two different names (`seeded` and `seeded_reals`). All
purged; every call routed to `crate::test_util::seeded_uniform`. Now "seed 10"
means the same values everywhere.

### 2. `assert_cell_contract` — the standard battery

`crates/semantic-cells/src/cell_contract.rs`:

```rust
pub fn assert_cell_contract<C: TrainableCell, F: Fn(u64) -> C>(
    cell_factory: F,
    opts: &CellContractOpts,
)
```

Modeled on `numerical_layout::tests::assert_core_laws` in the kit's own
numerical-layout crate. One call runs the standard battery: multi-seed
sweep, multi-action sweep, multi-probe grad-check per (seed, action). Two
presets:

- `CellContractOpts::default()` — for real / general cells.
- `CellContractOpts::unitary()` — additionally verifies `‖s‖` preservation
  through a depth-128 rollout. Use for the phase family.

Adding a new cell now needs one `#[test]` calling this instead of a
hand-written grad-check. The battery catches per-action-slot bugs a
single-shot test would miss.

### 3. `CellFactory` trait — bake-off rows are 10 lines, not 20

`crates/semantic-cells/src/bake_off.rs`. New trait:

```rust
pub trait CellFactory {
    fn name(&self) -> &str;
    fn one_probe(&self, d: usize, depth: usize, seed: u64) -> f32;
}
```

Per-cell factory structs (`PlainTanhFactory`, `LeakyFactory`,
`ResidualFactory`, `RmsResidualFactory`, `ComplexRotationFactory`,
`UnitaryHouseholderFactory`) plus `default_factories() -> Vec<Box<dyn CellFactory>>`.

`run_bake_off` collapsed from a 130-line body with per-row duplication to:

```rust
pub fn run_bake_off(d, n_seeds, depths) -> Vec<BakeOffRow> {
    run_bake_off_via_factories(&default_factories(), d, n_seeds, depths)
}
```

Adding a new bake-off row is now **one `Box::new(MyCellFactory)` line** in
`default_factories`, plus a ~10-line factory struct.

The `TrainableCell` associated type `Grads` prevents object-safe boxing
directly, so `CellFactory::one_probe` returns the SCALAR outcome (norm
ratio). The cell type stays generic INSIDE each factory impl; the trait
boundary is object-safe. Same pattern usable for future benchmark tables.

Verified: bake-off output is BIT-EXACT identical to the pre-refactor run
(same medians, same p10/p90, same `complex_rotation` and
`unitary_householder` bit-exact 1.0 at every depth).

### 4. `assert_branch_contract` — trainer-side equivalent

`src/layer/branch.rs` appended:

```rust
pub fn assert_branch_contract<B: TrainableBranch, F: Fn(u64) -> B>(
    branch_factory: F,
    opts: &BranchContractOpts,
)
```

Same shape as `assert_cell_contract`. Runs `check_trainable_branch` across
multiple seeds × probes, asserts linearity and adjoint errors are inside
tolerance. `src/autodiff.rs` tests rewritten to use it — three separate
hand-rolled tests (`lowrank_alone_is_linear_and_grad_matches`,
`sparsemat_alone_is_linear_and_grad_matches`,
`layer_merged_is_linear_and_grad_matches`) collapsed to three one-liner
calls of `assert_branch_contract`.

### 5. `HOWTO_add_a_cell.md` — the single-source-of-truth doc

At `crates/semantic-cells/HOWTO_add_a_cell.md`. Three files, three tests,
one factory line — everything a future me needs to add a cell without
improvising. Includes common-mistake table and what the pattern does NOT
cover yet (parameter-gradient grad-check, multi-position operations,
density-matrix cells).

## Test summary

| Suite                                    | Passed | Failed | Ignored |
|:-----------------------------------------|-------:|-------:|--------:|
| trainer (`cargo test --bin sparse_cml`)  |     93 |      0 |       2 |
| semantic-cells (`cargo test`)            |     49 |      0 |       0 |
| **total**                                | **142**|  **0** |   **2** |

Semantic-cells: 43 → 49 (+3 `test_util` tests, +3 `cell_contract` tests).
Trainer: 93 unchanged. Bake-off output bit-exact vs prior turn.

## The pattern's shape (visible from HOWTO)

For a new cell `MyCell`:

**Files:**
- `src/my_cell.rs` (~200 lines: struct, Grads, Cell + TrainableCell impl)
- `src/lib.rs`: one `pub mod` + one `pub use`

**Tests in `src/my_cell.rs`:**
- Contract: `assert_cell_contract(|seed| MyCell{…seeded_uniform(seed,…)…}, &opts)`
- Semantic property: one non-grad-check test that pins the cell's purpose
- (Optional) tape agreement spot-check

**Bake-off:**
- Factory struct in `bake_off.rs` (~10 lines)
- One `Box::new(MyCellFactory)` in `default_factories`

**DELIVERY entry:**
- One row with cell name, purpose, test count, bake-off result

Everything else — grad-check across probes, norm rollout, tabulation, statistics
— is done by the shared machinery.

## What became mechanical this turn

Before this turn, the sequence of Stage-2 primitive additions
(`UnitaryLinear`, `RadialGate`, `PhaseAttention`, `LowRankRho`) each took
different shapes: `UnitaryLinear` had 4 hand-written tests, `RadialGate`
had 4 different ones, `PhaseAttention` had 5, `LowRankRho` had 6. Each
duplicated its own `seeded()` helper. Bake-off rows for `complex_rotation`
and `unitary_householder` were 20-line duplicates.

After this turn: every future cell has a fixed shape, and if it doesn't fit,
the shape changes first (via HOWTO_add_a_cell.md) before the cell lands.

## What's staged next

Not touched this turn (deliberately — repeatability first):

- Rewriting existing cell tests to use `assert_cell_contract` where they
  currently hand-roll. Each rewrite trades ~15 lines of hand code for one
  battery call. Straightforward; skipped for delivery time.
- `assert_attention_contract` for the multi-position operations
  (`PhaseAttention` and any commutator relation channel that lands next).
- Wire cell path into `crate::transformer::Block` (Stage 2 remaining) —
  needs vocab bumped to 258, per-position semantic-state buffer, future-byte
  decoder heads.
- `SemanticState::Mixed(LowRankRho)` state variant + `MixedUnitary` /
  `MixedAttention` cells (Stage 3, ready to enter).
