# Lean layout rewrite handoff

Author: Carter Schonwald

Status: operational snapshot, not canonical API documentation.

## Authority and provenance

- The API reference is Carter Schonwald’s real Haskell source:
  `Numerical.Array.Layout.Base.Layout` in the `wellposed/numerical` repository.
- A local clone was inspected at
  `C:\tmp\wellposed-numerical\src\Numerical\Array\Layout\Base.hs`.
- The Haskell `Dense.hs` instances were used to verify rowed/columned transpose
  and logical-form behavior.
- Carter’s direct statements in the conversation override generated notes.
- The five-tuple material in older notes is explicitly AI slop.
- This handoff is an operational navigation artifact. Recheck every factual
  claim against code or Carter-supervised source before relying on it.

## Current artifact

Root directory:

```text
lean_layout/
```

Current semantic file:

```text
lean_layout/lean_north_star.lean
```

The Lean file compiles with Lean 4.32.1 under WSL Ubuntu 26.04:

```text
$HOME/.elan/bin/lean lean_layout/lean_north_star.lean
```

The directory also contains `haskell_flavor.hs` and `rust_mishmash.rs`.
Those are earlier generated comparison sketches, are explicitly
non-authoritative, and contain superseded design sludge.

## Verified implementation state

`lean_north_star.lean` currently contains:

- `Shape rank` and `Index rank`, with `Index` intentionally represented as the
  Haskell `Shape rank Int` analogue;
- `AddressRange`;
- a one-parameter dependent record `Layout Form`;
- associated `Rank`, `Address`, `LogicalForm`, and `Transposed`;
- the Haskell-core operations, with `basic` prefixes removed:
  `logicalShape`, `logicalForm`, `transpose`, `compareIndex`, `addressRange`,
  `toAddress`, `toIndex`, `nextAddress`, `nextIndex`, `addressPopCount`,
  `addressAsNat?`, and `affineAddressShift`;
- an explicit omission note for Haskell’s `fromSomeAddress`, pending a chosen
  Lean representation for erased/existential layouts;
- `Rowed rank`, `Columned rank`, and `Permuted rank`;
- explicit coordinate-priority witnesses:
  rowed priority zero is axis zero, while columned priority zero is the
  rightmost axis;
- `Layout (Rowed rank)` and `Layout (Columned rank)` instances;
- executable instance checks for XYZ traversal;
- non-strided, rank-aware `RSlice sourceRank resultRank`;
- `RectilinearLayout Form`, whose projected result type depends on the actual
  `RSlice`, not only the result rank.

The current `Layout` dependency graph is:

```text
       ┌─> Rank
Form ──┼─> Address
       ├─> LogicalForm
       └─> Transposed
```

This replaced the earlier two-parameter Lean class using `outParam`. The
one-parameter record more directly matches the Haskell functional dependency
and associated type families.

## Settled semantics

- Index is a logical coordinate.
- Address is representation-owned evidence that a coordinate is manifest.
- `toAddress` is partial.
- `toIndex` is total for valid addresses.
- `nextAddress` is the preferred manifest traversal.
- Rowed means the leftmost coordinate is innermost.
- Columned means the rightmost coordinate is innermost.
- Coordinate permutations generalize those two orders.
- Nesting is associative up to reassociation and noncommutative.
- Nested shapes multiply pointwise.
- Nested addresses are products of component addresses.
- For structured formats, nonaddressable logical coordinates can be
  definitionally zero.
- Code receives no presumption of necessity merely because it exists.

## Active unresolved design threads

### Next instances

Carter proposed considering:

- `Nest`;
- CSR;
- a tile/block representation;
- a sparse vector.

No Lean instances for those exist yet. Do not pretend otherwise.

### Rank-one rowed versus columned

Rowed and columned are extensionally the same traversal at rank one, while the
historical Haskell implementation used substantial type-family machinery to
handle rank-one direct/row/column relationships.

Open question: retain nominal rowed/columned types uniformly across ranks,
normalize rank one to a direct layout, or provide an explicit equivalence.
Do not reproduce the old type-family machinery without identifying the law it
enforces.

### Locality and stride classification

Carter found the historical separation by locality useful:

```text
Contiguous
InnerContiguous
Strided
```

Open possibility: locality is an optional answer/capability rather than a
separate family of layout species:

```text
Option Locality
```

This is not decided. Preserve the useful distinction without automatically
rebuilding the old class/type-family surface.

### Rectilinear view versus allocative slicing

The current `RectilinearLayout.applyProjection` is intended for non-strided
structural projection.

Likely split still under discussion:

- zero-copy/view projection that preserves representation and locality;
- allocative slicing/reformatting that may cut tiles or change layout.

This distinction may dissolve several awkward historical rectilinear
operations. Do not merge these semantics merely because both are called
“slice.”

### Rectilinear shape

`rectilinearShape` is real information.

For a nested layout it is the outer tile-grid/block extent, not the total
logical shape. For a leaf it may equal logical shape. The redundant operation
in the Rust crate is `Layout::block_extent`, not rectilinear shape itself.

### Padding, Morton, and Hilbert

Padding remains unresolved and appears higher-kinded.

There is no statically known true extent in the intended general story; there
are runtime decomposition pieces. Morton and Hilbert layouts are awkward or
broken on non-square/non-admissible domains, so a logical domain may need a
crop/mask over an admissible carrier decomposition.

The first generated Lean `Padded` declaration was deleted because it merely
wrapped a rank-indexed family at one rank and added a componentwise shape proof;
it did not explain this higher-kinded role.

### Factorization

The ideas of `FactoredLayout`, a blocked-layout refinement, and possible
analogies to SVD remain exploratory.

The first generated `Factored`, `BlockedLayout`, and `BlockPiece` declarations
were deleted because they named bags of fields without stating laws. SVD-like
factorization may be a representation rather than a layout because one logical
entry need not correspond to one manifest scalar address.

## Kernel-facing design state

The desired boundary is still:

- kernels receive typed tile handles/views, not exploded raw-pointer bundles;
- mutable output handles permit both reads and writes for accumulating kernels;
- raw pointers are acceptable inside the final SIMD intrinsic leaf, not across
  the layout/kernel interface.

No valid Lean tile-memory capability is currently defined. The first attempt
was deleted because:

- `get : Index -> Element` was total over unbounded coordinates;
- `set : Index -> Element -> Unit` could not mutate state in pure Lean;
- the types did not relate tiles to layout addresses or storage.

Do not restore that placeholder.

## Confirmed Rust abstraction sludge

Read-only inspection found these high-confidence targets:

- `Dense`/`DenseOrder` encode coordinate order under a misleading occupancy
  noun; intended leaves are rowed, columned, and coordinate permutations.
- `PaddedDense` duplicates general padding/projection composition.
- `Tiled<L, R>` stores only `L` and delegates every `Layout` method; its
  semantic contribution is suspect.
- `Array<Format>` literally documents itself as adding a name rather than a
  semantic layer.
- `AllocationPolicy` has one implementation and one caller.
- `AddressStoragePlan` materializes a second vector of addresses and locators
  derived from layout traversal.
- `CompiledAffineRun` detaches derived offsets from the array, then invents a
  global plan ID to reconnect them.
- `CompiledTilePage` caches tile offsets, lengths, grid, and shape already
  derivable from layout plus tile coordinate; length duplicates shape product.
- `ScoreWeightWorkspace.tile_runs` caches fixed 6x16 tile runs.
- `ResolvedTilePlan` is four null-filled raw-pointer scratch vectors overwritten
  on every call; it is not a plan.
- QK/PV kernels accept pointer arrays or pointer-to-pointer arguments even
  though callers already possess checked tile views.
- Raw pointer use inside AVX/NEON leaf bodies and `FlatBuffer`’s aligned
  allocation is not itself sludge; the problem is pointer plumbing escaping
  typed boundaries.

The production Rust file `src/static_paged_attention.rs` already had a staged
change before this Lean work. Its provenance is underdetermined: it may be
Carter’s edit, an earlier agent edit, or accidental. Do not overwrite or infer
authority from it.

## Recommended next work

1. Re-read the Haskell `Layout` and relevant concrete instances before each
   Lean port.
2. State laws for the existing Rowed/Columned instances, not only examples:
   address/index round trip, traversal order, transpose involution, and range
   cardinality.
3. Design and implement `Nest` from pointwise shape multiplication and product
   addresses.
4. Decide whether a tile is an independent constructor or simply the inner
   factor of `Nest`; do not preserve Rust’s `Tiled` wrapper by inertia.
5. Port CSR and then examine the rank-one sparse-vector specialization.
6. Split or precisely relate view projection and allocative slicing before
   implementing rectilinear instances.
7. Revisit locality classification as an optional capability/value.
8. Only after the Lean semantics stabilize, produce humane Haskell and Rust
   renderings.

## Verification and workspace cautions

- Lean compiler used: 4.32.1.
- Production Rust was not migrated during this phase.
- Existing experimental artifacts remain at repository root from earlier
  model experiments (`SpMV.lean`, `SpMM.lean`, and related files); they are not
  canonical.
- Git reports dubious ownership under native Windows; WSL with a per-command
  safe-directory setting was used for read-only status inspection.
