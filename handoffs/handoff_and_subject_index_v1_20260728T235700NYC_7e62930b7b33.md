# Handoff and subject index

Author: Carter Schonwald  
Stamped: 2026-07-28 23:57 America/New_York

## Purpose and authority

This document routes a future session to the relevant artifact. It is not a
replacement for code inspection, execution, or primary specifications.

Status vocabulary:

- **Current pointer**: names the current ref or artifact, but its claims still
  require verification.
- **Historical snapshot**: accurate only for its stamp time.
- **Design record**: records intended semantics; it does not establish that the
  design is implemented.
- **Review aid**: mechanical comparison material; never apply wholesale.
- **Archive**: preserves bytes; embedded prose remains mixed-provenance.

## Current repository pointer

- Active branch: `carter/wip/trainer-clean`
- Local HEAD: `8a9867d69f8801afb34145445c3a9e10beadd641`
- Upstream HEAD: `4ae606b82b2c68ab32c88c815ada0f7da0ba0d2d`
- Local-only commit:
  `8a9867d share numerical buffers through Arc references`
- Recovered sampling branch, local and remote:
  `carter/recovered/sampling-refactor` at
  `3a2d73c53adfc9c15359b54a10492a70025a749d`
- The v2 full-repository ZIP predates `8a9867d`; it is not the current Arc state.

Current code verification:

- `numerical-layout`: 45 tests passed after the `BufferRef` change.
- `cargo check --benches --offline` passed after the `BufferRef` change.
- Whole-buffer `Arc` ownership is implemented for flat allocated numerical
  formats. Shared mutable decomposition and independently owned interior
  slices remain separate work.

## Route by subject

| Subject | Start here | Then consult | Current caveat |
|---|---|---|---|
| Current continuation state | This index | `reconciliation_checkpoint_…md` | The checkpoint predates commits, branch rename, GC, sampling recovery, and `BufferRef`. |
| Array/backing/decomposition semantics | `array_backing_and_decomposition_design_…md` | `rust_aliasing_arc_and_owned_slices_…md` | Both predate the implemented whole-buffer `BufferRef`; their interior-aliasing limitation still applies. |
| Rust `Arc`, owned slices, CSR row views | `rust_aliasing_arc_and_owned_slices_…md` | `array_backing_and_decomposition_design_…md` | Do not generalize the interior-slice blocker into an objection to whole-buffer `Arc`. |
| Lean layout semantics | `layout_lean_rewrite_handoff_…md` | current `models/lean_north_star.lean` and Rust layout code | Inclusive-range wording and current code still require a Lean run. |
| CUDA-native static attention | `cuda_native_static_attention_handoff_…md` | current CUDA/WSL installation state and source anchors | Environment and driver/toolkit claims are historical and must be rechecked. |
| Attention algebra, sparse tiling, phase coordinates, ANF | `research_threads_handoff_…md` | current experiments and primary papers | Mostly hypotheses and design intent; ANF/phase implementation is deferred. |
| Semantic-cells import and provenance | `code_integration_handoff_…md` | `crates/semantic-cells/` and its tests | Import is now committed; mathematical correctness and provenance remain unaudited. |
| Branch/lineage reconciliation | `branch_census_…md` | `branch_rename_…md`, live Git refs, transformer patches | Census uses the former active-branch name and predates the recovered sampling branch. |
| Transformer L4 factoring | the two `transformer_…patch` files | `code_integration_handoff_…md` | Review aids only; current-to-L4 patch would clobber newer work if applied wholesale. |
| Portable continuation bytes | `turbo_lazy_sparse_source_and_git_v2_…zip` | GitHub branches | Exact for HEAD `4ae606b`, not local HEAD `8a9867d`. |
| Earlier combined continuation bundle | `code_and_research_continuation_bundle_…zip` | its two embedded handoffs and patches | Historical subset, not a full repository archive. |

## Artifact registry

### `layout_lean_rewrite_handoff_v1_20260727T121500NYC_82724f718e63.md`

- **Kind:** historical snapshot and design record.
- **Subjects:** Lean north-star model; layout laws; rank-aware slicing;
  locality/stride; projection versus allocation; Rust abstraction cleanup.
- **Use:** recover settled terminology and unresolved Lean/layout questions.
- **Do not assume:** that cited line numbers or implementation state still
  match current code.

### `cuda_native_static_attention_handoff_v1_20260728T082339NYC_0b69778e3815.md`

- **Kind:** historical environment and implementation snapshot.
- **Subjects:** RTX 3060 target; WSL GPU visibility; CUDA-native Q/K/V tiles;
  source/sink work descriptors; dense CUDA comparison; admission tests.
- **Use:** resume the CUDA probe from its intended kernel boundary.
- **Do not assume:** current driver, toolkit, `nvcc`, or dense-library state.

### `code_integration_handoff_v1_20260728T153800NYC_f1232b6df35c.md`

- **Kind:** historical integration snapshot with provenance warning.
- **Subjects:** 28-file semantic-cells import; 110-test result; unitary and
  radial-gate oracle mismatches; transformer patch provenance.
- **Use:** audit imported code and reconstruct why it was kept separate.
- **Superseded state:** semantic-cells and review artifacts are now committed.

### `research_threads_handoff_v1_20260728T153800NYC_de4be2e42b95.md`

- **Kind:** research/design record.
- **Subjects:** sparse attention; nested/ragged tiling; Q/K/V algebra;
  recurrent transducers; complex semantic cells; phase-bearing coordinates;
  order/scatter/gather; masks; noisy decoding; non-lexical coordinates;
  SnakeSkin/ANF.
- **Use:** preserve parallel research threads without pretending they are one
  implemented architecture.
- **Status:** mathematical and empirical claims require independent checks.

### `code_and_research_continuation_bundle_v1_20260728T153800NYC_d36bbb39915d.zip`

- **Kind:** historical archive.
- **Contains:** the semantic-cells source snapshot, the code and research
  handoffs, and the two transformer draft patches as they existed then.
- **Use:** byte recovery for that subset.
- **Status:** superseded for whole-repository continuation.

### `array_backing_and_decomposition_design_v1_20260728T163700NYC_eca2bb0cc4ad.md`

- **Kind:** design record.
- **Subjects:** `Array backing layout element`; visible backing flavors;
  recursive decomposition; chunk-level ownership; aliasing/clobbering; CSR row
  surface; performance provenance.
- **Use:** governing semantics for buffer/layout work.
- **Updated consequence:** whole-buffer `BufferRef<FlatBuffer<T>>` now exists
  at local commit `8a9867d`; shared mutation and CSR row slicing do not.

### `rust_aliasing_arc_and_owned_slices_v1_20260728T165700NYC_46fa847aa186.md`

- **Kind:** narrow language-mechanism design record.
- **Subjects:** absence of a standard Rust equivalent to C++ aliasing
  `shared_ptr`; differences among `Arc<&[T]>`, `Arc<[T]>`, and retaining an
  owning parent.
- **Use:** understand the unresolved independently owned interior-view case.
- **Correction:** it does not block using `Arc` as a reference to the complete
  backing buffer.

### `reconciliation_checkpoint_v1_20260728T170100NYC_b6e702e9daa1.md`

- **Kind:** historical operational checkpoint.
- **Subjects:** then-current worktree; attention provenance; Lean range
  wording; semantic-cells audit; selective branch reconciliation.
- **Use:** task provenance and the original ordered queue.
- **Superseded by:** later commits, `branch_rename_…md`, this index, and live
  Git state.

### `branch_census_v1_20260728T231100NYC_49a3b10c04c3.md`

- **Kind:** historical ref inventory.
- **Subjects:** main/current base; Carter-labelled L3/L4/attention/GOLF refs;
  Claude-labelled lineage refs; extracted material.
- **Use:** map branch labels to full commit IDs.
- **Superseded state:** active branch was renamed; sampling commit `3a2d73c`
  was recovered afterward.

### `branch_rename_v1_20260728T231600NYC_886a8eb6f385.md`

- **Kind:** historical transition record.
- **Subjects:** rename from `carter/wip/spilling_rng_seeds` to
  `carter/wip/trainer-clean`.
- **Use:** resolve old branch names in earlier handoffs.
- **Superseded tip:** it records `c06494e`; current local tip is `8a9867d`.

### `transformer_l4_intent_from_common_base_v1_20260728T231100NYC_f88187343435.patch`

- **Kind:** review aid.
- **Subjects:** common-base-to-L4 transformer intent; layer factoring;
  semantic-probe integration.
- **Use:** review L4 changes in semantic cells.
- **Never:** apply without reconstructing current-context assertions and
  invariants.

### `transformer_current_vs_l4_collision_map_v1_20260728T231100NYC_7dfc3b8fde77.patch`

- **Kind:** collision-map review aid.
- **Subjects:** current-at-generation versus L4 transformer differences.
- **Use:** locate overlapping edits.
- **Never:** apply wholesale; it would revert newer sampling/RNG work and is
  now older than additional current commits.

### `turbo_lazy_sparse_source_and_git_v2_20260728T232900NYC_744a47d5ca09.zip`

- **Kind:** complete source-plus-`.git` archive.
- **Captured branch:** `carter/wip/trainer-clean`.
- **Captured HEAD/upstream:** `4ae606b82b2c68ab32c88c815ada0f7da0ba0d2d`.
- **Includes:** 186 tracked source files and the post-GC `.git` directory.
- **Status:** integrity-verified at creation, but stale by local commit
  `8a9867d`.

## Active work index

### Publication

1. Push local Arc commit `8a9867d` if explicitly authorized.
2. Replace the stale v2 full-repository ZIP with a post-Arc archive.

### Buffer and layout

1. Extend `BufferRef` consistently where additional buffer realizations need
   shared ownership.
2. Design explicit disjoint shared mutation without locks or copy-on-write.
3. Add affine-address-shift state for owned views.
4. Implement CSR row-to-sparse-column-vector view over the same backing.
5. Add ragged final-tile geometry.
6. Reconcile L3 projection/access/fiber/leapfrog and GOLF
   entry-cache/`copy_layout` concepts selectively.
7. Mechanize layout laws across Lean/Haskell/Rust presentations.

### Defects requiring current-code verification

1. Radial-gate and unitary implementation/oracle epsilon mismatches.
2. Duplicate compilation of `dense_kernels.rs`.
3. Fiber position handling and leaked static chunk-axis state.
4. Empty versus unreachable `address_pop_count`.
5. Inconsistent `SemanticState::norm`.
6. Duplicated complex/mixed-state/Adam implementations.
7. Global `NEXT_PLAN_ID`.
8. Missing forward ANF linearity validator.
9. String dispatch ending in `unreachable!()`.

### Sampling

1. Review recovered branch `carter/recovered/sampling-refactor`.
2. Decide the `SplitState` contract for `L64X128Mix`.
3. Account for Box–Muller spare state across split streams.
4. Recheck surviving XOR-derived seed sites.

### Attention and CUDA

1. Finish CPU ISA, microarchitecture/cache, and actual-dispatch provenance.
2. Rename ambiguous percentage metrics.
3. Reverify CUDA/WSL/toolkit state and run a device-launch smoke test.
4. Implement CUDA-native tiled Q/K/V plus compact work descriptors.
5. Differential-test, tune, and compare against the fastest measured dense
   CUDA attention implementation.

### Semantic cells, Lean, Haskell, and repository structure

1. Audit semantic-cell mathematics and provenance before workspace wiring.
2. Verify inclusive-range Lean changes with Lean.
3. Coordinate the deferred top-level `rust/` and `hs/` split with the other
   Numerical Haskell session.
4. Create the root `cabal.project` only when that coordination is safe.

