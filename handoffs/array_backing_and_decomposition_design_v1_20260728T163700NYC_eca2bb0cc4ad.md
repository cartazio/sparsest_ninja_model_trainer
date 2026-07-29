# Array Backing and Decomposition Design

- Author: Carter Schonwald
- Stamped: 2026-07-28 16:37 America/New_York
- Status: agreed design direction; Arc-backed array refactor not yet implemented

## Governing design style

Make easy operations trivial and difficult operations humanely possible.

The common path should be obvious, inferable, and structurally safe because the
library already knows the relevant decomposition:

```rust
let row = csr.row(row_index)?;
let tile = array.tile(tile_index)?;
```

Do not require callers to restate addresses, memory details, rank proofs, or
backing machinery that the structure already determines.

The abstraction must also retain honest, inspectable paths for irregular work:

- custom GPU, MPI, RPC, or nonresident execution;
- overlapping projections;
- scatter and reduction;
- explicit synchronization or atomics;
- backend-specific scheduling;
- deliberately unsafe operations when the caller accepts the obligation.

Safe decomposition helpers encode reusable structural proofs once. They do not
hide transfers, silently copy, introduce locks, or make unusual work
inexpressible merely to keep the easy API aesthetically uniform.

## One semantic

Lean, Haskell, Rust, and HPC notation describe one array semantic. They are
presentations and implementations of the same object, not separate array
ontologies.

Haskell-flavored notation:

```haskell
data Array backing layout element
```

The roles are:

- `layout`: logical coordinates, structural decomposition, and
  representation-owned addressing;
- `backing`: operational access environment;
- `element`: payload semantics.

## Backing flavor is deliberately visible

Backing flavor is part of the public type because it changes performance and
execution semantics even when extensional array contents are identical.

Representative flavors include:

```haskell
Array HostMemory layout element
Array MemoryMap  layout element
Array Rpc        layout element
Array Mpi        layout element
Array Gpu        layout element
```

`Mpi` above means some distributed/MPI backing; the exact MPI mechanism is
still underdetermined.

Backing flavor can expose:

- residency and transfer requirements;
- latency and batching;
- page-fault behavior;
- distribution and communication;
- synchronization and kernel-launch constraints.

Concrete allocation machinery need not be exposed merely because the backing
flavor is visible.

## Recursive decomposition

Decomposition preserves backing flavor:

```haskell
fiber
  :: Array backing (Nest outer inner) element
  -> Address outer
  -> Array backing inner element
```

Repeated decomposition remains closed over `Array`:

```text
Array Gpu (Nest A (Nest B C)) T
  -> Array Gpu (Nest B C) T
  -> Array Gpu C T
```

Internal projection/decomposition machinery must not accumulate in the public
type. The backing flavor remains stable while the layout changes.

## Arc ownership

Every independently owned array or decomposed view may retain shared ownership
of its backing through one `Arc` clone.

```text
construct owned array/view -> one Arc increment
read or write its elements -> no Arc counting operation
destroy owned array/view   -> one Arc decrement
```

Arc controls backing lifetime only. It does not imply:

- copy-on-write;
- automatic locks;
- alias detection;
- write exclusivity;
- conflict repair.

Do not perform Arc operations per element. Creating tiny independently owned
tiles may also be a poor trade. Large tiles, panels, pages, row groups, chunks,
and GPU work regions can amortize the count cheaply.

The threshold between sensible and silly ownership granularity is workload
policy and taste. The core array API should not legislate it without benchmark
evidence. Do not add separate owned-versus-scoped decomposition APIs merely to
avoid hypothetical Arc traffic.

## Aliasing and clobbering

Arrays and decomposed views may alias the same backing. If overlapping writes
are scheduled without valid ordering, the program clobbered itself.

Arc reference-count uniqueness must not govern writeability: recursive
decomposition intentionally creates aliases.

Good decomposition helpers can make the ordinary case safe by establishing
structural laws:

```text
coverage:     union children = parent
disjointness: child_i intersect child_j = empty, i /= j
```

Examples likely to admit useful disjoint decompositions include:

- CSR rows in native CSR value storage;
- CSC columns in native CSC value storage;
- independent pages;
- nested tiles;
- destination-owned attention output tiles.

Arbitrary projection is distinct from disjoint decomposition. Scatter,
overlapping windows, shared reductions, and multi-writer destinations still
require ordering, staged reduction, atomics, or destination ownership.

## CSR row surface

A CSR row is semantically a sparse vector:

```haskell
row :: Csr -> RowIndex -> Maybe SparseVector
```

The sparse-vector surface contains logical extent and manifest coordinates.
It does not expose:

- parent `CsrAddress`;
- parent storage offsets;
- memory slices;
- a claim that generic rank-changing `ApplySlice` already works.

The Rust `csr.row(i)` method is a format-native interim operation. Generic
applied rectilinear projection remains future work.

Ranges are inclusive:

```haskell
KeepRange row row  -- unit-height rank-2 range
Pick row           -- rank 2 -> rank 1
```

Those operations are not interchangeable.

## Performance provenance

Performance transparency also requires benchmark artifacts to record:

- complete relevant runtime ISA feature booleans;
- CPU vendor, brand, family, model, and stepping;
- known topology/cache parameters;
- explicit microarchitecture label and its provenance when known;
- effective build identity;
- the kernel path actually dispatched.

CPU capability detection is not evidence that a particular kernel executed.

Use unambiguous comparison quantities:

```text
speedup_ratio        = baseline_time / measured_time
latency_reduction_pct =
  (baseline_time - measured_time) / baseline_time * 100
```

## Rejected interpretations

The following were proposed during discussion and rejected:

- separate array semantics for Lean, Haskell, Rust, or HPC;
- parent addresses in the public sparse-vector type;
- conflating buffer abstraction with resident memory;
- existential/dynamic buffer objects and resolver-closure chains as the
  default explanation of decomposition;
- `Arc::get_mut` or reference-count uniqueness as the write rule;
- hidden copy-on-write or locking;
- a new scoped-subview API solely to optimize unmeasured Arc overhead;
- pretending a unit-height range is a rank-reducing projection.

## Current implementation state

At this stamp:

- `csr.row(i)` and `SparseVector` are edited locally;
- Lean north-star range wording is edited to inclusive bounds;
- attention benchmark provenance is edited locally but still under review;
- no Arc-backed buffer refactor has been implemented;
- the latest sparse-vector edits still require a fresh test run.
