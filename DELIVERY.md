# Refactor + Stage-2 delivery — 2026-07-22 NYC

Author: Carter Schonwald

## What landed

### 1. `src/layer.rs` → `src/layer/` module refactor to your taste

Refactor synthesized from reading `wellposed/numerical` (Layout family + Backwards
applicative), `numerical_rust`, `hopper` CoreTT, `mech` AgenT polarity type, and
the in-tree `crates/numerical-layout/`. File-per-concern split:

```
src/layer/
├── mod.rs              — algebra doc + re-exports
├── branch.rs           — LinearBranch + TrainableBranch traits
├── fanout.rs           — LinearFanout / LinearFanoutAdjoint (generic over L)
├── additive.rs         — Layer as concrete { lr: LowRank, s: SparseMat }
├── sequence_kernel.rs  — Scalar / Panel dispatch, orthogonal concern
└── elementwise.rs      — relu / relu_bwd / embed_gather
```

**Extension pyramid** matching numerical-layout's `Layout` → `RectilinearLayout`:

- `LinearBranch` — minimal contract: `rows()`, `cols()`, `forward_add`,
  `forward_panel_add`. Enough for inference / rollout.
- `TrainableBranch: LinearBranch` — adds `backward_add`, `backward_panel_add`,
  `zero_grad`, `mb_snapshot`/`mb_accum`/`mb_finalize`, `adam`, `save`,
  `load_into`. Training-only.

**Closure under the algebra** — `Layer` itself implements `LinearBranch` +
`TrainableBranch`, so a Layer is a linear branch made of linear branches.
Trait impls on `LowRank`, `SparseMat`, and `Layer` all at file tails (matches
your numerical-layout style: trait impl next to the type).

**Regularized naming** — `SparseMat::forward_panel → forward_panel_add`,
`::backward → backward_add`, `::backward_panel → backward_panel_add` (same
for LowRank). Every method now says what it does: `_add` means it accumulates
into a caller-owned merge target rather than overwriting.

### 2. Trait-generic `check_trainable_branch`

New in `src/layer/branch.rs`:

```rust
pub fn check_trainable_branch<B: TrainableBranch>(
    branch: &mut B, x: &[f32], dy: &[f32],
) -> BranchCheck { ... }
```

Closes the loop on the abstraction. The trait's contract *says* the operator
is linear; this checker probes it:

1. **Linearity**: `forward(a·x1 + b·x2) − a·forward(x1) − b·forward(x2)` should
   be ≈ 0. Any structural non-linearity shows up here.
2. **Column materialization**: `W_col_j = forward_add(e_j)` — assemble `W`
   exactly by probes (no finite-difference step-size error, since the operator
   is claimed linear).
3. **Adjoint match**: `dx_ref = Wᵀ dy`, compare to `backward_add`'s output.

Zero coupling to internal parameter shape. Every new `TrainableBranch` impl
gets grad-check coverage for free.

New tests in `src/autodiff.rs`:

- `lowrank_alone_is_linear_and_grad_matches`
- `sparsemat_alone_is_linear_and_grad_matches`
- `layer_merged_is_linear_and_grad_matches`
- `many_seeds_all_check` (exercises `check_layer` across 8 seeds)
- `check_layer_tape_matches_hand_vjp` (moved from the standalone `check_layer` call)

### 3. Mirror the extension pyramid into `semantic-cells`

`SemanticCell` split into `Cell` + `TrainableCell`, same shape as `LinearBranch`
+ `TrainableBranch`:

```rust
pub trait Cell {
    fn state_kind(&self) -> StateKind;
    fn semantic_dim(&self) -> usize;
    fn n_actions(&self) -> usize;
    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState);
}

pub trait TrainableCell: Cell {
    type Grads;
    fn new_grads(&self) -> Self::Grads;
    fn backward(&self, prev, action, d_next, d_prev, grads);
    fn forward_on_tape(&self, tape, prev_nodes, action) -> Vec<usize>;
}
```

- `rollout<C: Cell>` — inference/serving path, doesn't require gradient plumbing.
- `probe_gradient<C: TrainableCell>` — femto Exp 1 gradient-transport probe.
- `check_trainable_cell` — tape-oracle grad-check, uniform across all cells.

Every existing cell (`PlainTanh`, `Leaky`, `Residual`, `RmsResidual`,
`Additive`, `LearnedGain`, `Gru`, `ComplexRotation`, `UnitaryLinear`) now
impls both traits. Serving code can be generic over `Cell` alone.

### 4. Stage-2 phase-proposal primitive: `UnitaryLinear`

New file `crates/semantic-cells/src/unitary.rs`. Full unitary linear layer
via a product of `k` complex Householder reflectors, per action:

```
U = H(v_1) H(v_2) … H(v_k)      where H(v) = I − 2 v v† / v† v
```

Chose Householder over Cayley to avoid the per-forward matrix inverse. Full
`U(d)` at `k = d`; rank-restricted family for `k < d`. Backward via tape
mirror through `reflect_on_tape`, so gradients flow through both state and
Householder vectors cleanly.

Diagonal `ComplexRotation` is the abelian special case (each `H(v)` reduces
to a per-slot phase). This full form adds cross-slot mixing while still
preserving `‖s‖` exactly (up to float roundoff).

Tests:

- `single_reflector_preserves_norm` — one `H(v)` is exactly norm-preserving
- `full_householder_product_preserves_norm` — 6 reflectors, 2 actions, still
  norm-preserving after the product
- `grad_matches_tape_oracle` — hand VJP matches tape backward (< 1e-3 worst
  relative error at k=3, d=4)
- `norm_preserved_through_depth_128` — 128-step trace of full `U(d=8)`
  applications keeps `‖s‖` within relative 5e-3 of initial

## Test summary

| Suite                                    | Passed | Failed | Ignored |
|:-----------------------------------------|-------:|-------:|--------:|
| trainer (`cargo test --bin sparse_cml`)  |     93 |      0 |       2 |
| semantic-cells (`cargo test`)            |     28 |      0 |       0 |
| **total**                                | **121**|  **0** |   **2** |

Trainer went from 88 → 93 (added 5 branch-checker tests). Semantic-cells went
from 24 → 28 (added 4 UnitaryLinear tests). All grad-checks pass at < 1e-3
worst relative error, most at < 1e-4.

## Rust toolchain

Trainer requires stable Rust 1.85+ (deps use edition-2024). Verified on stable
1.97 (2026-07-14 build) via `rustup toolchain install stable`.

The femto bake-off still reproduces GPT's Python numbers exactly:

```
variant                    T=1     T=4     T=16    T=64    T=256
plain                      .664    .384    .197    .091    .050
leaky g=0.1                .902    .682    .356    .193    .080
leaky g=0.01               .990    .961    .855    .565    .297
residual α=0.1             1.00    1.03    1.37    4.04    16.9
rms_residual α=0.1         .966    .958    .942    1.04    .992
complex_rotation           1.00    1.00    1.00    1.00    1.00
```

`complex_rotation`: p10 = p90 = median = 1.0 exactly, zero seed variance, at
every depth. Theorem still holds in Rust f32.

## What's staged next

Stage 2 remaining:

- Radial gate `f(z_k) = g(|z_k|) · z_k` (modReLU family) — phase-preserving
  nonlinearity for the complex path. Composes with `UnitaryLinear`.
- Gauge-covariant attention transport `T_{ij} = c̄_{ij} / |c_{ij}|` with
  epsilon-guarded gradient path (the 1/|c| hazard).
- Commutator relation channel `s_R(a, b) = 2 Im(α · b†H_R a)` — directional
  relations, distinct from scope compatibility.
- Wire the cell path into `crate::transformer::Block` behind an opt-in `Cfg`
  flag (needs vocab bumped to 258 for `More`+`Done`).

Stage 3 (density-matrix):

- `SemanticState::Mixed(ρ)` with low-rank factored `ρ = U D U†` storage.
- `ρ → W ρ W†` cell update (unitary conjugation — natural via
  `UnitaryLinear`).
- `tr(ρ_i ρ_j)` attention overlap — phase-invariant compatibility that
  dissolves the transport problem entirely.
- Rank-management primitives (truncation, projection to rank-k manifold).

## Files touched

New:

- `src/layer/{mod,branch,fanout,additive,sequence_kernel,elementwise}.rs`
- `crates/semantic-cells/src/unitary.rs`
- `crates/semantic-cells/DELIVERY.md` (from previous turn — untouched here)
- `DELIVERY.md` (this file)

Modified:

- `src/lowrank.rs` — renamed backward → backward_add, backward_panel →
  backward_panel_add; `?Sized` on save/load_into; appended
  LinearBranch/TrainableBranch impls
- `src/sparse.rs` — same renames + trait impls
- `src/main.rs`, `src/transformer.rs`, `src/autodiff.rs` — added
  `TrainableBranch` to their `use crate::layer::{…}` lines
- `src/ckpt.rs` — added `?Sized` bound to all Read/Write helpers so they
  compose with the trait-object save/load
- `crates/semantic-cells/src/cell.rs` — rewrote as Cell + TrainableCell
  extension pyramid; added `check_trainable_cell`
- `crates/semantic-cells/src/{cells_real,cells_complex,detach,bake_off,lib}.rs`
  — updated for `Cell`/`TrainableCell` split

Deleted:

- `src/layer.rs` (replaced by `src/layer/`)

Untouched (baseline preserved):

- `Cargo.toml`, `vendor/approx-chol/Cargo.toml` — original deps intact
- Everything else in the trainer

## Semantics preserved

`Layer::forward`, `Layer::backward` return signatures match the original.
`Layer::forward_sequence*`, `forward_panel*`, `backward_sequence*`,
`backward_panel*`, `mb_*`, `zero_grad`, `adam`, `save`, `load_into`,
`stagger_young` — all preserved and callable via trait scope. Public field
access `.lr`, `.s` preserved (`electrical_*` on the sparse arm still reaches
in directly, as before). Every existing kit test passes.
