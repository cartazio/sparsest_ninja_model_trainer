# How to add a new `TrainableCell`

The extension-pyramid split (`Cell` for inference, `TrainableCell` for
training) plus the standard test battery mean adding a new cell is
**mechanical**: same three files, same three tests, same one line in the
bake-off factory list. No improvisation.

If you find yourself doing something the pattern doesn't cover, the pattern
is what should change — not this file. Update this file first, then the code.

---

## The three files

### 1. `src/my_cell.rs` — the cell itself

```rust
use crate::cell::{ActionId, Cell, TrainableCell};
use crate::state::{SemanticState, StateKind};
use crate::tape_ext::Tape;

pub struct MyCell {
    pub d: usize,
    pub n_actions: usize,
    // ...per-action parameters, whatever shape you need
}

pub struct MyCellGrads {
    // ...accumulators matching the parameter shape
}

impl Cell for MyCell {
    fn state_kind(&self) -> StateKind { /* Real or Complex */ }
    fn semantic_dim(&self) -> usize { self.d }
    fn n_actions(&self) -> usize { self.n_actions }
    fn forward(&self, prev: &SemanticState, action: ActionId, next: &mut SemanticState) {
        // Overwrite `next` in place. `next` and `prev` have the same layout.
    }
}

impl TrainableCell for MyCell {
    type Grads = MyCellGrads;
    fn new_grads(&self) -> Self::Grads { /* zeros */ }
    fn backward(
        &self,
        prev: &SemanticState,
        action: ActionId,
        d_next: &[f32],
        d_prev: &mut [f32],
        grads: &mut Self::Grads,
    ) {
        // ADD to d_prev (accumulating), ADD to grads.
        // Never overwrite either — both are caller-owned merge targets.
    }
    fn forward_on_tape(
        &self,
        tape: &mut Tape,
        prev_nodes: &[usize],
        action: ActionId,
    ) -> Vec<usize> {
        // Same math as forward, on the Wengert tape. This is the ORACLE for
        // grad-check. When in doubt, express forward here first and read the
        // hand VJP off of it.
    }
}
```

**Rules of thumb:**

- `forward` and `forward_on_tape` MUST compute the same function value at
  every input, up to float roundoff.
- `backward` MUST accumulate into `d_prev` and `grads`, never overwrite.
- For norm-preserving cells (unitary / phase family), pick your VJP so `‖s‖`
  is preserved by construction, then check.
- For nonlinearities with singularities (`1/|z|`, log, sqrt at 0),
  eps-guard on the forward side AND on the tape mirror, using the same eps
  form, so grad-check agrees.

### 2. Register in `src/lib.rs`

Add the module and re-export:

```rust
pub mod my_cell;
pub use my_cell::{MyCell, MyCellGrads};
```

### 3. Add a bake-off factory in `src/bake_off.rs`

```rust
pub struct MyCellFactory;
impl CellFactory for MyCellFactory {
    fn name(&self) -> &str { "my_cell" }
    fn one_probe(&self, d: usize, depth: usize, seed: u64) -> f32 {
        let cell = MyCell {
            d,
            n_actions: 1,
            // ...seed parameters via `seeded_uniform` or `randn` for consistency
        };
        run_one_probe(&cell, SemanticState::real_zeros(d), depth, seed)
        // (or `complex_zeros(d)` for complex-state cells)
    }
}
```

And add ONE line to `default_factories`:

```rust
Box::new(MyCellFactory),
```

---

## The three tests

Every cell test module ends with these three. Nothing more is usually needed —
the shared `assert_cell_contract` battery already covers grad-check across
multiple seeds and probes.

### 1. Contract test

```rust
#[test]
fn contract() {
    use crate::cell_contract::{assert_cell_contract, CellContractOpts};
    use crate::test_util::seeded_uniform;
    assert_cell_contract(
        |seed| MyCell {
            d: 6,
            n_actions: 2,
            // ...seeded via seeded_uniform
        },
        &CellContractOpts {
            actions: Some(2),
            state_grad_tol: 5e-3,
            ..CellContractOpts::default()  // or `.unitary()` for norm-preserving
        },
    );
}
```

### 2. Semantic property test

One shape-specific property that isn't grad-check. Examples from existing
cells:

- `Additive`: adding `c_a` to `s` — verify `next = prev + c` numerically.
- `ComplexRotation`: `norm(forward(s)) == norm(s)`.
- `UnitaryLinear`: `norm(forward(s)) == norm(s)`, plus multi-step norm
  preservation through depth 128.
- `RadialGate`: `arg(forward(z_k)) == arg(z_k)` for every slot.
- `PhaseAttention`: transport cancels in LinearNoSoftmax mode → equals plain
  complex-conjugate attention.

If your cell has NO such property, that's a smell — it means the cell's
purpose isn't distinguishable from other cells at the input/output level.

### 3. Optional: tape agreement

For cells where hand `forward` and `forward_on_tape` compute the same function
via visibly different code paths, spot-check they agree numerically at one
random input. `check_trainable_cell` already exercises this indirectly (the
tape backward is meaningless if the tape forward diverges), but a direct
value check documents intent.

---

## The one DELIVERY line

When the cell lands, add ONE row to the delivery notes with:

```
- MyCell (crates/semantic-cells/src/my_cell.rs): <one-sentence purpose>.
  <Tests count>. Bake-off row: `my_cell` reaches <ratio> at T=256.
```

That's it. No hand-crafted prose per cell. If the bake-off row does something
interesting (bit-exact 1.0, or diverges spectacularly), note it in the
opening paragraph of the delivery, not in this line.

---

## Common mistakes

1. **Forgetting to accumulate in `backward`.** Overwriting `d_prev` breaks
   composition — a caller passing an already-accumulated view sees their
   accumulation vanish. Check via a two-step rollout test where `d_prev`
   from step `t+1` was already non-zero.

2. **Different eps between hand code and tape mirror.** Grad-check will
   pass at fixed inputs but drift at boundaries. Prefer `|z|_safe =
   √(|z|² + ε²)` for both — smooth everywhere, agrees with `max(|z|, ε)` for
   `|z| ≫ ε` AND for `|z| ≪ ε`.

3. **Choosing `n_actions = 1` in the contract test.** The battery only
   sweeps action `0` unless you set `actions: Some(k)`. A per-action-slot
   VJP bug hides until inference.

4. **Local `seeded()` helper.** Don't — use `crate::test_util::seeded_uniform`
   (or `_normal`). The whole point of the shared helper is that seed 10 in
   your test IS the same values as seed 10 in every other test.

5. **Growing the bake-off row inline.** New rows go through a `CellFactory`
   struct, always. If you find yourself pushing a `BakeOffRow` directly,
   stop and add a factory.

---

## What this pattern does NOT cover yet

- **Parameter-gradient grad-check.** `check_trainable_cell` only verifies
  ∂L/∂prev matches the tape. Parameter gradients are impl-specific and
  currently self-checked inside each cell's tests. A future
  `check_cell_param_grads` could uniformize this by requiring cells to expose
  `param_slice() -> &[f32]` and `grads_slice() -> &[f32]`.

- **Multi-position operations (attention).** These aren't cells; `PhaseAttention`
  currently has its own test discipline. If a second attention primitive
  lands, factor out `assert_attention_contract` on the same shape as
  `assert_cell_contract`.

- **Density-matrix cells.** `SemanticState::Mixed(LowRankRho)` doesn't exist
  yet; when it does, `Cell::forward` will need a dispatch on state kind or
  a separate `MixedCell` trait. This file gets a Stage-3 section then.

---

## The pattern in one paragraph

Every new cell is **three files, three tests, one factory line**. The cell
lives in its own file, is `Cell + TrainableCell`, uses shared
`test_util::seeded_uniform` for deterministic init, has one contract call
plus one property call in its test module, gets a `CellFactory` struct and
one line in `default_factories`. Everything else — grad-check, norm rollout,
bake-off tabulation — is done for you by the shared machinery. If your cell
needs anything else, the pattern should absorb it. Update this file first.
