# crates/semantic-cells — delivery note

Author: Carter Schonwald (via collaboration session 2026-07-22)
Location: `crates/semantic-cells/` under the trainer tree
Total: ~2800 lines Rust, 24 tests passing, one runnable binary reproducing Exp 1

## What was landed (Stage 1)

A new crate that factors the femto (paired-slot) recurrence architecture out into a
testable module. Every cell has hand-written forward/backward matching the kit's
`Layer::backward` idiom, checked against a Wengert-list tape oracle (same pattern
as `src/autodiff.rs::check_layer`).

### The abstraction (`src/cell.rs`)

```rust
pub trait SemanticCell {
    type Grads;
    fn state_kind(&self) -> StateKind;              // Real or Complex
    fn semantic_dim(&self) -> usize;
    fn n_actions(&self) -> usize;
    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState);
    fn backward(&self, prev: &SemanticState, action: ActionId,
                d_next: &[f32], d_prev: &mut [f32], grads: &mut Self::Grads);
    fn forward_on_tape(&self, tape: &mut Tape, prev_nodes: &[usize],
                       action: ActionId) -> Vec<usize>;
    fn new_grads(&self) -> Self::Grads;
}
```

This is the abstraction Q2 flagged as needing improvement in the kit. Every cell —
real, complex, later mixed-state ρ — implements this. Parameter and gradient shapes
are carried by each impl's `Grads` type, so complex/mixed-state cells can hold
appropriately-shaped accumulators without leaking through the trait.

Two rollout modes over the trait: `FullBpttRollout` (adjoint flows through the whole
trace) and `DetachedRollout` (stop-grad at each boundary, per femto Exp 3). Both
accept per-slot `LocalSupervisor` grads, matching femto's Exp 2 finding that local
supervision is what makes the cells learn.

### Cells implemented

Real (`src/cells_real.rs`):

- `PlainTanh`: `s := tanh(W_a s)`
- `Leaky`: `s := (1-g) s + g tanh(W_a s)`
- `Residual`: `s := s + α tanh(W_a · rms(s))` — explodes with depth (Exp 1 confirms)
- `RmsResidual`: `s := rms(s + α tanh(W_a · rms(s)))` — bounded but seed-variant
- `Additive`: `s := s + c[a]` — fits training, fails extrapolation (Exp 4)
- `LearnedGain`: `s := s + σ(g_a) · tanh(W_a s)` — same Exp 4 result
- `Gru`: standard gated recurrent unit (Exp 2 baseline)

Complex (`src/cells_complex.rs`):

- `ComplexRotation`: per-slot unit rotation `s'_k = s_k · exp(i θ_{a,k})`. The femto
  phase cell. Bit-exact norm preservation through depth (test verifies at T=256).

### Paired-slot machine (`src/alphabet.rs`)

- `Action::Byte(0..255) | More | Done` with vocab size 258
- `femto_trace(x, k1, y, k2, K)` producing the mod-K target trace
- `LocalSupervisor` trait + `TerminalOnly` and `PerSlotDense` supervisors
- Ready to drive Exp 2 training runs (loop and optimizer not in this delivery)

### Bake-off (`src/bake_off.rs`, `src/bin/femto_grad.rs`)

Reproduces GPT's Experiment 1 gradient-norm table. Run:

```
cargo run -p semantic-cells --release --bin femto_grad -- 32 32
```

Output (d=32, 32 seeds, depths 1/4/16/64/256):

```
variant                    T=1         T=4         T=16        T=64        T=256
plain               6.64e-1     3.84e-1     1.97e-1     9.11e-2     5.00e-2
leaky g=0.1         9.02e-1     6.82e-1     3.56e-1     1.93e-1     8.01e-2
leaky g=0.01        9.90e-1     9.61e-1     8.55e-1     5.65e-1     2.97e-1
residual a=0.1       1.00e0      1.03e0      1.37e0      4.04e0      1.69e1
rms_residual a=0.1  9.66e-1     9.58e-1     9.42e-1      1.04e0     9.92e-1
complex_rotation     1.00e0      1.00e0      1.00e0      1.00e0      1.00e0
```

Complex-rotation column: p10 = p90 = median = 1.0 exactly, zero seed variance,
at every depth. The theorem shows up numerically.

### Grad checks

Every cell has a `_grad_matches_tape` test that runs the hand-written backward and
the Wengert-tape backward on the same random state/action and compares. All 24 tests
pass, worst error bounded below 1e-3 (typically ≪ 1e-4).

## What's staged (Stage 2, TODO markers in-tree)

Phase-proposal architecture — the pieces from `phase_projective_semantic_embeddings.pdf`
that aren't yet in the femto experiments GPT ran:

- Full unitary linear layer via Cayley or Householder parameterization — the
  "bias-free complex linear" primitive. `ComplexRotation` is the diagonal special
  case; the full version buys you cross-slot mixing.
- Radial gate `f(z_k) = g(|z_k|) · z_k` (modReLU family) — phase-preserving
  nonlinearity to replace tanh in the complex path.
- **Gauge-covariant attention transport** `T_{ij} = c̄_{ij} / |c_{ij}|` — the piece
  of the phase-proposal that wasn't tested in the femto grad experiment. The eval
  flagged the `1/|c|` gradient hazard here; Stage-2 impl should include the
  epsilon-guarded backward path and its own bake-off variant.
- Commutator relation channel `s_R(a,b) = 2 Im(α · b†H_R a)` for directional
  (order-sensitive) relations.
- Wire the cell path into `crate::transformer::Block` behind an opt-in `Cfg` flag.
  Requires extending `vocab` to 258 in the trainer, adding a semantic-state buffer
  per residual position, and future-byte decoder heads for local supervision.

## What's staged (Stage 3, needs abstractions)

Density-matrix reframe from the last-turn conversation:

- `SemanticState::Mixed(ρ)` with low-rank factored ρ = U D U† storage
- Cell update `ρ → W ρ W†` for unitary W
- Attention overlap `tr(ρ_i ρ_j)` — the phase-invariant compatibility that
  dissolves the transport problem
- Separable rollout (never materialize joint ρ across positions)
- Rank-management primitives (truncation, projection to rank-k manifold)

The Stage-1 `SemanticCell` trait is deliberately state-generic (via `SemanticState`
enum) so adding `Mixed` doesn't require changing the trait signature — just adding
an enum variant and impls that handle it.

## Concrete integration path (for a future session)

To wire into the transformer:

1. Extend `Cfg::vocab` to 258 (add `More` + `Done` to byte alphabet). Small.
2. Add `Cfg::d_semantic: usize` and `Cfg::semantic_cell: SemanticCellKind`.
3. In `Model`, hold `Box<dyn SemanticCell>` alongside the transformer blocks.
4. Insert a semantic update between attention and MLP (or in the residual path).
5. Add future-byte decoder heads for local supervision (§3 of femto report's
   "What appears useful").

Stage-2 wiring should NOT jump straight to complex/unitary transport — femto Exp 2
showed unitary primitives learn nothing without local supervision. Land the
future-byte heads first, verify plain and phase cells both learn on real byte
prediction, then layer unitary transport on.

## Repo files added

```
crates/semantic-cells/
├── Cargo.toml
├── src/
│   ├── alphabet.rs        — Byte/More/Done alphabet, trace, supervision hooks
│   ├── bake_off.rs        — Exp 1 gradient bake-off reproduction
│   ├── bin/
│   │   └── femto_grad.rs  — runnable bake-off binary
│   ├── cell.rs            — SemanticCell trait + rollout + probe_gradient
│   ├── cells_complex.rs   — ComplexRotation (femto phase cell)
│   ├── cells_real.rs      — PlainTanh/Leaky/Residual/RmsResidual/Additive/Gain/GRU
│   ├── detach.rs          — DetachedRollout + FullBpttRollout with local supervision
│   ├── lib.rs             — crate root, re-exports, staged-scope docs
│   ├── state.rs           — SemanticState (Real, Complex; Mixed stub)
│   └── tape_ext.rs        — Wengert tape with tanh/sin/cos/sigmoid + complex helpers
```

The top-level `Cargo.toml` is UNCHANGED. This crate builds standalone via
`cargo build --manifest-path crates/semantic-cells/Cargo.toml`. Turning the tree
into a workspace + wiring the trainer to depend on it is a Stage-2 task.

## Test summary

```
$ cargo test --offline
running 24 tests
test alphabet::tests::action_id_roundtrip ... ok
test alphabet::tests::femto_trace_shape ... ok
test bake_off::tests::complex_rotation_bake_off_row_is_flat_at_one ... ok
test bake_off::tests::plain_tanh_bake_off_row_decays ... ok
test bake_off::tests::seeded_orthogonal_is_orthogonal ... ok
test cells_complex::tests::complex_rotation_grad_matches_tape ... ok
test cells_complex::tests::norm_preserved_through_depth_256 ... ok
test cells_complex::tests::unitary_preserves_norm ... ok
test cells_real::tests::additive_grad_matches_tape ... ok
test cells_real::tests::gru_grad_matches_tape ... ok
test cells_real::tests::leaky_grad_matches_tape ... ok
test cells_real::tests::learned_gain_grad_matches_tape ... ok
test cells_real::tests::plain_tanh_grad_matches_tape ... ok
test cells_real::tests::residual_grad_matches_tape ... ok
test cells_real::tests::rms_residual_grad_matches_tape ... ok
test cells_real::tests::rollout_shape_ok ... ok
test detach::tests::detached_backward_ignores_downstream_adjoints ... ok
test detach::tests::full_bptt_accumulates_downstream ... ok
test state::tests::dimension_bookkeeping ... ok
test state::tests::norm_matches_between_kinds ... ok
test tape_ext::tests::complex_mul_reduces_to_real_mul_on_real_axis ... ok
test tape_ext::tests::rotation_by_pi_over_2_is_i_times ... ok
test tape_ext::tests::rotation_preserves_magnitude ... ok
test tape_ext::tests::tanh_gradient_matches_analytical ... ok

test result: ok. 24 passed; 0 failed
```
