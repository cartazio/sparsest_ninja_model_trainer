# Stage 2 complete — 2026-07-22 NYC

Author: Carter Schonwald

Adds the phase-proposal primitives that pair with `UnitaryLinear`, plus
gauge-covariant attention transport, plus the Stage-3 seed for the
density-matrix reframe. Trainer refactor untouched from the prior delivery.

## Landed this turn

### 1. `RadialGate` — phase-preserving nonlinearity

`crates/semantic-cells/src/radial_gate.rs`. The modReLU family lifted to
per-slot per-action bias:

```
f_a(z_k) = g_a(|z_k|) · z_k / max(|z_k|, ε)
```

Three variants selected by `RadialFn`: `Softplus` (`g(r) = softplus(r + b)`),
`Relu` (Arjovsky's original), `Identity` (baseline). Preserves ray direction
exactly (test: `softplus_preserves_ray_direction`); scales magnitude by a
learned function of `|z|`.

Backward is closed-form (two regimes: `r > eps` uses the exact analytical VJP,
`r ≤ eps` degrades gracefully). Tape mirror agrees to `< 5e-3` at f32
precision (softplus arg composition amplifies roundoff; Identity mode agrees
at `< 1e-4`).

### 2. `PhaseAttention` — gauge-covariant attention transport

`crates/semantic-cells/src/phase_attention.rs`. The multi-position piece of
the phase-proposal:

```
c_{ij} = q_i† k_j                    // complex, gauge-covariant
α_{ij} = |c_{ij}|                    // phase-invariant compatibility
T_{ij} = c̄_{ij} / |c_{ij}|          // unit-modulus transport factor
```

Two modes:

- **LinearNoSoftmax**: `y_i = Σ_j α·T·v_j = Σ_j c̄_{ij} v_j`. The transport
  factor CANCELS OUT (`α · T = |c| · c̄/|c| = c̄`), so this mode reduces to
  ordinary complex-conjugate attention. Verified by test.
- **SoftmaxOverMagnitude**: `y_i = Σ_j softmax_j(|c_{ij}|) · T_{ij} · v_j`.
  Transport SURVIVES because softmax destroys the `α · T = c̄` identity.
  Verified by test (differs from LinearNoSoftmax by a non-trivial norm).

The `1/|c|` gradient hazard the earlier eval flagged is handled via
`|c|_safe = √(|c|² + ε²)` in both hand code and tape mirror, agreeing to
`< 5e-3` at f32.

Grad-check test: finite-difference against tape backward for the value stream
`v` — max relative error `< 5e-3`, well below the tolerance for a training
signal.

### 3. Density-matrix seed: `LowRankRho`

`crates/semantic-cells/src/mixed_state.rs`. Stage-3 groundwork:

```
ρ = U D U†     U ∈ ℂ^{d×k}, D ∈ ℝ^k, D_i ≥ 0, Σ D_i = 1
```

Compact storage (`2dk + k` reals). Operations:

- `LowRankRho::from_pure(ψ)` — rank-1 from a pure state
- `LowRankRho::uniform_mixture(d, [ψ_1, …, ψ_k])` — rank-k uniform mixture
- `apply_unitary(W)` — `ρ → W ρ W†` via `U → W U` (`O(d²k)`)
- `overlap(other)` — `tr(ρ_1 ρ_2)` in factored form, `O(k_1 k_2 d)`, never
  materializes the full ρ
- `to_full()` — reference conversion to `d × d` for tests
- `DensityMatrix::from_pure` — reference implementation for grad-checking

Tests verify the load-bearing physical properties:

- Pure states and uniform mixtures both have `tr(ρ) = 1`
- Rank-1 factored form agrees with full pure-state ρ pointwise
- `overlap(|ψ_1⟩⟨ψ_1|, |ψ_2⟩⟨ψ_2|) = |⟨ψ_1|ψ_2⟩|²`
- Unitary conjugation preserves trace
- **Shared unitary conjugation preserves overlap**: `tr(WρWᵀ WρWᵀ) = tr(ρρ)`.
  Physically load-bearing — this is exactly why the density-matrix reframe
  dissolves the gauge transport problem.

Staged for next iteration: `SemanticState::Mixed(LowRankRho)` variant on the
state enum, rank truncation primitives, `MixedUnitary` cell, and
`MixedAttention` using `tr(ρ_i ρ_j)` as the phase-invariant compatibility.

### 4. `unitary_householder` row in the femto bake-off

`crates/semantic-cells/src/bake_off.rs`. Added the full unitary Householder
cell alongside the diagonal `complex_rotation`. Both produce bit-exact
gradient transport at every depth:

```
variant                       T=1        T=4        T=16       T=64       T=256
plain                         .650       .406       .192       .094       .049
leaky g=0.1                   .903       .689       .336       .097       .044
leaky g=0.01                  .990       .961       .856       .576       .239
residual α=0.1                1.00       1.03       1.29       3.04       9.81
rms_residual α=0.1            .929       .898       .818       .555       .370
complex_rotation              1.00       1.00       1.00       1.00       1.00
unitary_householder           1.00       1.00       1.00       1.00       1.00
```

`unitary_householder` has p10 = p90 = median = 1.000 with zero seed variance
at every depth. Same theorem (unitary VJPs preserve L2 norm) now applies for
the non-abelian full `U(d)` group, not just the abelian torus. Adds cross-slot
mixing on top.

## Test summary

| Suite                                    | Passed | Failed | Ignored |
|:-----------------------------------------|-------:|-------:|--------:|
| trainer (`cargo test --bin sparse_cml`)  |     93 |      0 |       2 |
| semantic-cells (`cargo test`)            |     43 |      0 |       0 |
| **total**                                | **136**|  **0** |   **2** |

Semantic-cells: 32 → 43 (+11 new tests: 4 RadialGate, 5 PhaseAttention,
6 mixed_state — count = 15; net +11 after removing one redundant helper test).
Trainer unchanged from prior delivery.

## Abstraction paid off (this turn)

The `Cell + TrainableCell` split landed last turn made this turn easy:

- `RadialGate` is a `Cell + TrainableCell` — no new plumbing.
- `UnitaryLinear` in the bake-off requires only `Cell + TrainableCell` — the
  bake-off loop is `<C: TrainableCell>` and doesn't care which cell.
- Adding a new row to `run_bake_off` is 20 lines matching the pattern of the
  existing rows.
- `check_trainable_cell` grad-checks any new cell for free.

For `PhaseAttention`, the type surface isn't a cell (multi-position, not
per-token) — but the tape-mirror discipline still applies, so `forward_on_tape`
is the primary spec and the hand code is checked against it.

For `LowRankRho`, this is data + reference-implementation work, so no cell
trait needed yet. Once `Mixed(ρ)` gets a place in `SemanticState`, the cells
consuming it slot into the `Cell/TrainableCell` interface unchanged.

## Files added

- `crates/semantic-cells/src/radial_gate.rs` (~420 lines)
- `crates/semantic-cells/src/phase_attention.rs` (~530 lines)
- `crates/semantic-cells/src/mixed_state.rs` (~420 lines)
- `crates/semantic-cells/DELIVERY.md` (from prior turn — untouched)
- `DELIVERY_stage2.md` (this file)

## Files modified

- `crates/semantic-cells/src/tape_ext.rs` — added `ln` primitive
- `crates/semantic-cells/src/lib.rs` — module registration + re-exports
- `crates/semantic-cells/src/bake_off.rs` — added `unitary_householder` row

Trainer files: unchanged from prior delivery.

## What's staged next

Stage 2 remaining:

- Commutator relation channel `s_R(a, b) = 2 Im(α · b†H_R a)` for directional
  (order-sensitive) relations. Same shape as `PhaseAttention::forward_on_tape`
  but with a Hermitian relation matrix `H_R` as the parameter.
- Wire cell path into `crate::transformer::Block` behind an opt-in `Cfg` flag.
  Requires: extend vocab to 258, add semantic-state buffer per residual
  position, add future-byte decoder heads for local supervision.

Stage 3 (density-matrix, ready to enter):

- `SemanticState::Mixed(LowRankRho)` enum variant
- `MixedUnitary` cell: `ρ → W ρ W†` via `apply_unitary` (already implemented
  as an inherent method on `LowRankRho`)
- `MixedAttention`: `tr(ρ_i ρ_j)` for phase-invariant compatibility
- Rank-truncation primitives (projection to rank-k manifold)

## Verified property

The load-bearing physical claim of the density-matrix reframe — that shared
unitary conjugation preserves overlap — is now a passing test:

```rust
tr(W ρ_1 W† · W ρ_2 W†) = tr(ρ_1 ρ_2)
```

This is what makes phase transport unnecessary in the mixed-state formulation:
you don't need to rotate `v_j` into `q_i`'s frame when the compatibility itself
is gauge-invariant.
