# ANF framework for mechanical reverse-mode AD

Author: Carter Schonwald
Date: 2026-07-23 NYC

Applies the AD-as-duality framework from `snake_skin_bytecode` (Carter's
`writings/AD_AS_DUALITY.md` and `writings/JOIN_POINTS.md`) to the
semantic-cells crate.

## Core idea (Carter's, applied here)

Reverse-mode AD is the **dagger (†) functor on the program's linear
structure**. There is no "tape" — the program itself is the tape, once you
put it in a form where the structural rules are explicit:

- `dup_n` — a variable used `n` times, syntactically explicit
- `dup_0 = drop` — a variable used zero times, also explicit
- codata `Join` records for control flow (one field per predecessor)

Then reverse-mode is a mechanical walk of the same AST backward, applying
the primitive dagger of each construct:

| Primal | Dual |
|--------|------|
| `Const{val}` | (no adjoint effect — no upstream var) |
| `Prim{op, args, out}` | `adj[args[i]] = op.vjp(vals[args], adj[out])[i]` |
| `Dup{ins, outs[n]}` | `adj[ins] = Σ_i adj[outs[i]]` (n-ary sum) |
| `Drop{ins}` | `adj[ins] = 0` (the n=0 case above) |
| `Join{fields}` + `Invoke{field: f}` | only field f's dual runs; its params' adjoints route to invoker's arg adjoints; other fields contribute zero (⊕ dispatch) |

## Design invariants

1. **Every `Var` is bound exactly once and used exactly once.** Linearity
   by construction. Optimization is shifting/coalescing `Dup`s; never
   implicit.
2. **Weakening is `Dup` with `n = 0`, spelled `Drop`.** Never omitted.
   The reverse rule falls out of the general n-ary rule.
3. **Control flow is codata `Join`, not phi.** One field per predecessor
   path. Additive & — all fields close over the same enclosing bindings.
   Reverse dispatches ⊕: only the invoked field runs, others contribute
   zero.
4. **Reverse pass has zero cleverness.** Walk bindings in reverse; each
   adjoint is SET (not accumulated) because linearity guarantees exactly
   one producer per var.
5. **Primitives are D-finite (holonomic).** Each `PrimOp` satisfies a
   linear ODE; derivatives are algebraically closed in the same set.
   That's why `vjp` for each primitive is expressible in the same
   primitive family — future step is to make this explicit via ODE
   descriptors on `PrimOp`.

## What landed this turn

`crates/semantic-cells/src/anf.rs`:

- `Var(usize)` and `JoinVar(usize)` — bound-once, used-once by discipline
- `PrimOp` — `Add`, `Sub`, `Mul`, `Neg`, `Recip`, `Sqrt`, `Sin`, `Cos`,
  `Exp`, `Ln`, `MulConst(f32)`. All D-finite. Each has `arity()`,
  `apply(&args)`, `vjp(&args, d_out)`.
- `Binding` = `Const | Prim | Dup | Drop | Join`
- `Terminator` = `Return | Invoke`
- `Body { bindings, terminator }`, `JoinField { label, params, body }`
- `ValEnv` (values), `AdjEnv` (adjoints), `JoinTrace` (which field was
  invoked at each Join call site)
- `eval_forward(body, env, traces) -> f32`
- `eval_reverse(body, env, seed, adj, traces, trace_pos)`

## Tests (all pass, all in `anf::tests`)

- `add_forward_and_reverse` — trivial primop end-to-end
- `diff_of_squares_needs_explicit_dup` — `(x+y)(x-y) = x² − y²`; verifies
  the n=2 contraction dual by getting `df/dx = 2x` and `df/dy = -2y`
- `drop_is_dup_zero_and_zeros_adjoint` — explicit `Drop{ins}` on unused
  var → adjoint stays zero
- `three_way_dup_sums_three_adjoints` — `dup_3` gives `df/dx = 3` for
  `f(x) = 3x` via three adjoint contributions summed
- `nonlinear_composite_matches_calculus` — `sin(x)·cos(x)`; requires
  `dup_2(x)`; verifies `d/dx = cos²(x) − sin²(x) = cos(2x)`
- `primop_vjp_matches_finite_diff_on_all_unaries` — every unary
  `PrimOp` FD-checked
- `join_field_dispatch_forward_and_reverse` — 2-field `Join`, field 0
  invoked; only field 0's dual runs; unused tag `Drop`ed → zero adjoint

## What this replaces

Every existing cell has THREE parallel implementations of the same
computation:

1. `forward` — hand-written cartesian arithmetic
2. `backward` — hand-written VJP mirror
3. `forward_on_tape` — hand-written tape mirror (only used for grad-check)

With the ANF framework, cells become ONE description:

```rust
fn build_anf(...) -> Body { ... }
```

and get forward + reverse + tape-check FOR FREE from the framework.
`UnitaryLinear::backward` becomes a 5-line delegator to `eval_reverse`.
`forward_on_tape` disappears entirely — the ANF IS the tape.

## What's still ahead (staged for next iteration)

1. **BodyBuilder API** — a small Rust EDSL that lets a cell author write
   forward LOGIC using `Var` variables freely, and auto-inserts explicit
   `Dup` nodes based on tracked uses. The author writes `let x = b.input();
   let a = b.sin(x); let c = b.cos(x); b.mul(a, c)` and the builder emits
   `Dup{ins: x, outs: [x1, x2]}` automatically because `x` was used twice.
   Preserves the syntactically-explicit-dup principle at the AST level
   while making the surface API writable.

2. **Port KuramotoGate to ANF.** Write `kuramoto_gate::build_anf(d, params)`
   → `Body`. Verify forward matches the existing hand code bit-exactly.
   Verify `eval_reverse` matches the existing tape-based `backward` to
   float roundoff. Delete the hand-written `forward_on_tape`.

3. **Same treatment for UnitaryLinear, RadialGate, PhaseAttention,
   MixedUnitary, CommutatorRelation.** Every hand-written `backward` +
   `forward_on_tape` becomes ~3-line delegations to `eval_reverse` +
   the ANF constructor.

4. **ODE descriptors on `PrimOp`.** As pure documentation initially — a
   `pub fn ode(&self) -> LinearOde` returning the linear ODE the
   primitive satisfies. `Sin::ode() = f'' + f = 0`. Then a future pass
   can *derive* `vjp` from the ODE rather than hand-writing it.

5. **Symbolic invariant checking.** Given a `Body`, prove properties like
   "`∀ inputs, output.norm() = input.norm()`" by composing the primitives'
   ODEs symbolically. This is the "wacky idea" from the last conversation
   about holonomic closure — realized as a compile-time pass.

6. **Multi-output ANF.** Current `Terminator::Return { val }` produces one
   scalar. Cells produce vectors. Generalize to `Return { vals: Vec<Var> }`
   with per-output seed adjoints. Straightforward but touches the
   evaluator signatures.

Steps 1 and 2 pay off immediately (kill the hand-written tape mirror).
Steps 3 through 6 unlock progressively — 4 and 5 are the symbolic
research territory.

## Grep / verify

```
$ cargo test --package semantic-cells anf::
running 7 tests
test anf::tests::add_forward_and_reverse ... ok
test anf::tests::diff_of_squares_needs_explicit_dup ... ok
test anf::tests::drop_is_dup_zero_and_zeros_adjoint ... ok
test anf::tests::join_field_dispatch_forward_and_reverse ... ok
test anf::tests::nonlinear_composite_matches_calculus ... ok
test anf::tests::primop_vjp_matches_finite_diff_on_all_unaries ... ok
test anf::tests::three_way_dup_sums_three_adjoints ... ok

test result: ok. 7 passed; 0 failed
```

Full semantic-cells: 75 tests, 0 failing.
Trainer: 96 tests, 0 failing, 2 ignored.
**Total: 171 tests, 0 failing.**
