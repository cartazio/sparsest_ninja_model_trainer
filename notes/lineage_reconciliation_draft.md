# Lineage reconciliation — working draft

**Author:** Claude (session with Carter Schonwald)
**Created:** 2026-07-24
**Status:** DRAFT. Not final evidence. Verification status marked per claim.

**Naming note:** `GOLF` = `layout_golf_rs` (2026-05-21). Deliberately NOT "G0" —
that would collide with the G1--G8 sparse-mutation arm families, which are
unrelated. `C0` = the 6-module `crates/numerical-layout` on main. `L1`--`L4`
are the four lineages.

## Changelog
- 2026-07-24: Initial. Four lineage audits, ancestry resolved, two retractions recorded.

## How to read this

Every claim is tagged:
- **[V]** verified by reading the code/running the command named
- **[D]** doc-sourced, not verified against code
- **[U]** underdetermined — evidence does not resolve it

Doc genre matters more than doc authorship. In this codebase the *design* notes
label themselves honestly (`Status: speculative`, `Design sketch`, `Draft`,
`lab note`) and are reliable as intent. The *delivery/status* docs claim
completion and are systematically stale. Trust accordingly.

---

## 1. Ancestry (resolved)

```
wellposed/numerical (Haskell)          design authority, 3792 LOC layout/array core
   ├── branch layout-fixups @ b9281e2  2 commits ahead of main, clean fast-forward
   │      └── C0 = crates/numerical-layout (6 modules, on trainer main)
   │             ├── L2 = carter/wip/spilling_rng_seeds @ dc2bc0c
   │             └── L3 = the numerical_layout_snapgit zips (v2/v3)
   ├── wellposed/numerical_rust @ 2558ecc   DEAD END
   └── GOLF = layout_golf_rs (2026-05-21, 443 LOC)  ← C0's stated parent

L4 = sparsest_ninja_wirtinger_axes_20260723T1259NYC_5b864d6e81e5
     (semantic-cells / ANF / Wirtinger + src/layer/ split; NOT a layout lineage)
```

**[V] C0 was ported from `layout-fixups`, not from `numerical` main.** The branch
renames `nextAddress`→`nextAddr` and `nextIndex`→`seek` and adds `RSlice`; C0 has
`next_addr`, `seek_ge_from`/`seek_le_from`, and `pub mod slice` exposing `RSlice`.

**[V] L1 (trainer main) `crates/numerical-layout` is byte-identical to L4's.**
`diff -r` clean. So L2 and L3 are two independent forks of the same base = C0.

**[V] All four pkg3 patches apply cleanly to L4** — `-p2`, `-p2`, `-p2`, `-p4`, zero fuzz.

**[U] Whether L2/L3's `paged.rs` descend from GOLF or independently re-derived it.**
No textual trace of GOLF in either tree (`grep golf|layout_golf|PageAddr` → nothing).

---

## 2. What each lineage is

### GOLF — layout_golf_rs, 443 LOC, one file
**[V] Has all four combinators from the locality sketch**: `Nest` (:245), `Tile`
(:225), `Page` + `PageAddr{chunk,inner}` (:291,:298), `EntryCache` + `EcAddr`
(:360,:366). Plus `Array<L,T,R>` + `Stream` (:50,:73) and `copy_layout` (:378),
which its README calls "the single explicit data-movement primitive".
**[V] `Page` is homogeneous** (`chunks: Vec<L>`) and the README discloses it.
**[V] `addr_as_usize` is TOTAL** (:32) and every composite implements it.

### C0 — crates/numerical-layout on main, 6 modules, 1670 LOC
**[V] Dropped `Page`, `EntryCache`, `Tile`, `Array`, `Stream`, `copy_layout`.**
Four combinators → one. Six trait methods → thirteen.
**[V] Made `addr_as_usize` partial** (`-> Option<usize>`, default `None`, lib.rs:109)
then required `Some(ordinal)` in its own law harness (lib.rs:162) and never
overrode it on `Nest` → **the harness is inapplicable to every composite layout.**
**[V] Monotonicity law untested.** `assert_core_laws` only checks `compare_index`
against the enumeration it was derived from (lib.rs:177) — circular.

### L2 — carter/wip/spilling_rng_seeds, 6 commits, +11,996/−938 across 65 files
**[V] "Spilling" appears nowhere.** One grep hit repo-wide, unrelated (register
spills comment, `tiled.rs:162`). Branch name is aspirational.
**[V] 26 `next_u64() % bound` sites, all 26 fixed, zero survivors.** (Earlier
counts of 15/18 were low.) Also removed a hand-rolled duplicate rejection loop
that was inlined in `TrainingSampler`.
**[V] 0 of 8 XOR-magic seed derivations fixed.** Survivors at `main.rs:263,264`,
`transformer.rs:2486,3089,3090,3091,3805`, `rng/mod.rs:277` (last is defensible —
SplitMix64 golden gamma). **Net: 26/34 known violations fixed.**
**[V] `paged.rs` is the layout combinator, not PagedAttention.**
`StaticPagedAddress{page, inner}` mirrors GOLF's `PageAddr{chunk, inner}`. Adds a
heterogeneous variant `Paged<R>` over `ErasedPage<R>(Arc<dyn DynamicPage<R>>)` —
existential on the *layout*; the address still dodges via a manifest ordinal.
**[V] The kernel uses it as a combinator**:
`StreamingSinkLayout = StaticPaged<Nest<Csr, Tiled<Dense<2>,2>,2>, 2>`
= `Page(Nest(csr, tile))`. KV mechanism lives in the trainer crate, using it.
**[V] Fixed C0 gaps (f) and (g)**: deleted `address_as_usize` from the trait
entirely, replaced with per-layout `DeriveAllocationRequirements::storage_plan()`
(9 impls); removed the redundant `Nest.tile` field so `Nest<Outer, Tiled<Inner,R>, R>`
makes tiling type-enforced. Score: 2 fixed, 1 partial, 5 left, 0 worse.

### L3 — the zips (pkg2 = v0.2.0, pkg3 = v0.3.0 = pkg2 + patches/ + results/)
**[V] `numerical-layout/src` is byte-identical between pkg2 and pkg3.**
**[V] `paged.rs` is a strict superset of GOLF's `Page`** on every axis except
heterogeneity, where both punt identically to `Vec<L>`.
**[V] Repaired the `addr_as_usize` regression**: renamed `address_rank`,
redocumented as a *count* not a buffer offset, gave it a default derived from
`address_pop_count`, and made every composite override it. `assert_core_laws` now
actually runs on composites. Score: 1 fixed, 1 partial, 5 left, 1 worse (h).
**[V] `elim.rs` is a real type-level port** of the Haskell slice GADT.
**[V] Two genuine inventions**: `access.rs` and `leapfrog.rs` — no ancestor in
numerical, numerical_rust, or GOLF.
**[V] The patches do NOT reproduce the shipped tree.** `leapfrog.rs` is absent
from all four patches, and the shipped `layout_array.rs` carries a `View::project_from`
bugfix the patches lack — before it, `ProjectArray::project` handed `View` the whole
CSR value array while `at()` indexed by rank, so **every row but row 0 read wrong
values**. Rebuilding from `patches/` yields a silently broken `View`.

### L4 — wirtinger axes snapshot
**[V] Contains ZERO attention-kernel work.** `paged`/`ggml`/`flash` → 0 hits.
`streaming`/`sink` hit the same files with the same counts as L1 and are unrelated
(ARM SME streaming mode, online softmax, electrical sink routing).
**[V] The `layer.rs` → `layer/` split is NOT movement-only.** Six hot-path shape
asserts deleted, and `assert_eq!(inputs.tokens(), output_adjoints.tokens())` dropped
from `backward_sequence*` — mismatched token counts now silently truncate via `zip`.
Neither is mentioned in any doc.
**[V] `semantic-cells` is an unwired sibling.** Only `ComplexRotation` reaches the
trainer, via `semantic_probe`, gated on `Cfg::semantic_probe` which is hardcoded
`None` at all 8 construction sites and read nowhere.

---

## 3. Retractions (claims made and then falsified this session)

**R1 — orange's `Random` is a SPLITTING monad, not a sequential one.**
An audit reported it as sequential from the instance *header*. The body:
```haskell
instance Monad Random where                      -- Internal.hs:122
  (>>=) = \(Random# ma) f -> Random# $ \s ->
    let (# splitSeed , nextSeed #) = splitGeneratorSplitMix# s
        (# a, _boringSeed #) = ma splitSeed
        in unRandom# (f a) nextSeed
```
`ma`'s residual seed is **discarded**; the continuation runs on `nextSeed`. `<*>`
(:114-120) splits likewise. **Consequence:** L2's `Action`/`SplitState` algebra is a
faithful port of orange's Functor/Applicative/Monad triple (`Map` no split, `ZipSplit`,
`AndThenSplit`), NOT an invention with a false attribution. It is the mechanism that
would make hygiene rule 4 hold structurally. **It should be wired up, not deleted.**

**R2 — `ANF_FRAMEWORK.md` is not a reliable inventory.** Initially assessed as the
honest doc in the collection. Its design content *is* a faithful port of the owner's
`AD_AS_DUALITY.md`/`JOIN_POINTS.md`, but its inventory and evidence are stale: it
describes `eval_forward -> f32` where the code returns `Tensor`, omits `MatVec`/`SumAll`/
`Broadcast`, and pastes a `cargo test` transcript listing 7 tests where the file has 21,
**none bearing those names**.

---

## 4. Open decisions (yours, not code questions)

**D1 — which split contract for `L64X128Mix`.** `action.rs:5-6` deliberately omits a
blanket impl: "advancing, hashing, and algebraic jumping are different scientific
contracts." **[V]** The engine has exactly the state a split needs — `{addend, lcg, x0,
x1}` with `from_words` already forcing the odd addend and rescuing the all-zero
xoroshiro state. Canonical advancing-split is ~4 lines.
Recommendation (mine, contested): keep hash-derivation for roots/domains, add
advancing-based `SplitState` for `Stream<D>` only, so splits live inside a named
domain. Jumping deprioritized — it preserves the addend, losing LXM's different-orbit
independence argument.
Blocker to check first: `spare_state`/`restore_spare` persist ONE Box–Muller spare per
`Rng`; a split tree implies N.

**D2 — merge order for the two crate forks.** They are complements. L2's `Nest`/
`allocation` redesign is the better base (type-enforced tiling, per-layout storage
plans); L3's `elim`/`array`/`layout_array`/`view` layer sits on top.

**D3 — `Ragged`.** L3's NOTES.md lists "Ragged does not exist" as rough edge #5, but
the CML lab note's thesis box makes "completed tiles + one final ragged visible tile"
the *core sequence geometry*. This is higher priority than `EntryCache` or `copy_layout`.

---

## 5. Known-missing everywhere

- **`fromSomeAddress` / heterogeneous-address recovery.** **[V]** Declared in the Haskell
  (`Base.hs`, with a `fromDynamic` default) but has **zero call sites in the entire
  Haskell repo**, and its only would-be consumer `Het.hs` is a 27-line stub with no
  `Layout` instance. Unbuilt in every language.
- **The layout laws.** **[V]** `tests/PropLayout.hs` is `layoutProperties = undefined`;
  `tests/Main.hs` runs only `unitTestShape` (`unitTestLayout` commented out). The laws
  exist as prose in three places and are mechanized nowhere. A law suite is greenfield.
- **`copy_layout`.** Present in GOLF, absent from C0, L2, and L3.
- **The falsification apparatus for the phase-projective design.** Its §12/§13 specify
  gauge-randomization invariance, a same-parameter real baseline, and phase ablation.
  **[V]** None implemented. 110 tests verify the arithmetic; none test whether the
  complex inductive bias matters.

## 6. Explicitly unverified

- Nothing was built or run. No `cargo build`, `check`, `test`, or `bench` this session.
- **Every performance number in every document.** Not one reproduced.
- **[V]** No harness in `bp-bench` or `tiled-bench` writes results to disk
  (`File::create`/`fs::write`/`BufWriter` → 0 hits), so all `results/*.md` tables were
  hand-transcribed from stdout. `zoo_raw.csv` is the exception — its header is
  string-identical to the `println!` at `zoo.rs:428`, so it is a genuine capture — but it
  covers one density (3.41 bp) and cannot reproduce the prose density tables.
- The attention arc (2.48×/3.45× sparse, 1.39×/1.21× causal-dense vs ggml
  `flash_attn_ext`): **[V]** no ggml anywhere in the tree, no CSV, prose only.

---

## 7. Code defects, ranked (engineering, not comments)

Ordered by how much they undermine something the project relies on.

1. **The grad-check oracle certifies a different function than the one that runs.**
   `radial_gate.rs:124` uses `r.max(eps)`; its tape mirror at `:296-298` uses
   `sqrt(r^2+eps^2)`. Same pattern in `unitary.rs:140-142` (`vv+eps` vs
   `max(vv,eps)`). `DELIVERY_stage2.md:26-28` attributes the loose 5e-3
   tolerance to roundoff; part of it is a real model mismatch. Worst item,
   because the crate's entire verification story is hand-VJP-vs-tape-oracle.
2. **General interface over a special-case impl.** `fibered.rs:124`
   `fiber_at(&self, _outer)` ignores its position argument for `Nest`. Plus
   `ChunkAxis::of(count) -> &'static ChunkAxis` leaking a `'static`.
3. **`dense_kernels.rs` compiled into both crate roots** (`lib.rs:7` +
   `main.rs:26`). Types not interchangeable across the copies; 7 tests run
   twice; `src/bin/token_attention_microbench.rs` links the lib copy while
   `transformer.rs` uses the bin copy. `clanker_hygiene.md:319` names this
   footgun; it is live.
4. **A total function made partial for no benefit.** GOLF `addr_as_usize ->
   usize` (mandatory, every composite implements) became C0
   `address_as_usize -> Option<usize>` defaulting `None`, with a law harness
   requiring `Some(ordinal)` and no `Nest` override. Composites fell out of
   law coverage. FIXED differently in both forks.
5. **Redundant state that can drift.** `Nest.tile` must equal
   `inner.block_extent()`, is never read by `decompose()`, fields are `pub`,
   and `logical_form()` (`nest.rs:68`) bypasses the constructor. FIXED in L2
   by deleting the field (`Nest<Outer, Tiled<Inner,R>, R>`).
6. **Silent wrong answers.** `Nest::address_pop_count` returns `0` for both an
   empty range and an unreachable one (`nest.rs:193`). L3 made it faster and
   added more `saturating_*` clamps over the same conflation.
7. **One method, two meanings.** `SemanticState::norm()` (`state.rs:101`) is
   Euclidean norm for Real/Complex and trace for Mixed.
8. **Copy-paste over existing helpers.** `U <- WU` twice
   (`mixed_state.rs:193-218` and inline `:477-495`, neither calling the other);
   complex multiply open-coded in 6 places despite `tape_ext::complex_mul`;
   five Adam implementations (`sparse.rs:1994`, `lowrank.rs:227`,
   `transformer.rs:221`, `transformer.rs:1998`, `main.rs:406`) while
   `lowrank.rs` already factored a local `fn adam()`.
9. **Global mutable state in a zero-dep crate.** `allocation.rs:8`
   `static NEXT_PLAN_ID: AtomicU64`.
10. **A kernel wearing an algebra's clothes.** `leapfrog.rs` hardcoded to `f32`
    (`:74-77`).
11. **Linearity enforced one-directionally.** `anf.rs` `set_once` catches
    double-set during reverse only; forward-only double use runs clean. No
    validator. `anf.rs:33` calls it "by construction".
12. **`unreachable!()` behind string-keyed dispatch.** `experiments.rs:215-315`
    dispatches on variant names, terminal `unreachable!()` at `:313`, zero
    tests in the file.

Dead code (pre-existing, not from the SIMD commit -- verified at both `dc2bc0c`
and `d84e7f3`): `static_paged_attention.rs:15,30,45` `axpy`, `axpy_avx2_fma`,
`axpy_line`. Also L2 `Cargo.toml:30-31` `openblas = []` / `blis = []`,
referenced nowhere.

## 8. Reading comments in this codebase

Doc comments are largely not the owner's and are frequently *performative*:
they assert a property nothing establishes, rather than telling you a why, a
constraint, or a hazard. Examples: `anf.rs:33` "linearity by construction"
(runtime assert, reverse only); L3 `paged.rs:10-12` "No existential, no
erasure, no dynamic dispatch" (a boast where GOLF's README honestly says
"homogeneous"); `integers.rs:1` "shared bounded-word policy" (the other
sampler does not route through it); C0 `lib.rs:107-108` calls
`address_as_usize` an escape hatch while `:162` makes it a law.

**But the filter is "comments are not evidence", not "comments are lies."**
The Orange topology comments at `integers.rs:59,65` and `action.rs:66,95` are
ACCURATE and were wrongly called fabricated in this session. Check both
directions.

Live case: `action.rs:5-6` says the missing `SplitState` impl for the LXM
engine is deliberate ("advancing, hashing, and algebraic jumping are different
scientific contracts"). That reads equally well as unfinished work with a
rationalisation attached -- the impl is ~4 lines and `from_words` is already
shaped as the split constructor. Test it rather than believing or deleting it.
