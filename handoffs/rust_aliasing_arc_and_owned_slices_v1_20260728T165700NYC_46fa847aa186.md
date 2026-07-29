# Rust Aliasing Arc and Owned Slice Limitation

- Author: Carter Schonwald
- Stamped: 2026-07-28 16:57 America/New_York
- Status: design issue tabled for later

## The actual missing operation

The desired object shares the source allocation's ownership while exposing an
interior field or slice as its target.

Conceptually:

```text
visible pointer -> interior row/slice
ownership       -> original source allocation's control block
```

C++ `std::shared_ptr` provides this shape through its aliasing constructor: a
new `shared_ptr<U>` can share an existing `shared_ptr<T>` control block while
its exposed pointer addresses a `U` subobject.

Ordinary Rust `Arc` does not provide the corresponding general safe aliasing
operation.

## What the tempting Rust types actually mean

```rust
Arc<&[T]>
```

reference-counts a slot containing a borrowed reference. It does not acquire
ownership of the allocation referenced by that slice, and the borrowed
lifetime remains.

```rust
Arc<[T]>
```

can own an entire slice allocation. Borrowing a segment produces `&[T]`, not an
independently owned sub-`Arc<[T]>` sharing the original control block.

Constructing a new `Arc<[T]>` from an ordinary slice is not the desired
aliasing operation; it generally creates a new owned allocation/copy.

## Why it matters here

A CSR-backed array has distinct sources:

- coordinate metadata such as `row_ptr` and `col_idx`;
- the array's element payload backing.

A row view wants corresponding interior segments while retaining the actual
sources. The same problem recurs through nested tiles, pages, ragged segments,
and recursive decomposition.

The ideal row or tile segment would:

- present the same buffer interface as its full source;
- retain the source allocation automatically;
- expose only its interior range or affine/strided view;
- avoid copying;
- avoid a borrowed lifetime tied to the parent array value;
- avoid leaking an owner or parent type through recursive decomposition.

Rust's standard `Arc` plus standard slice types do not directly express that
combination.

## Possible later design directions

These are candidates, not decisions:

1. Store an owner `Arc` plus range/stride metadata in a custom view.
2. Build a carefully audited unsafe aliasing-Arc/owned-slice abstraction.
3. Use an existing crate that provides an appropriate owning-reference or
   aliasing-pointer abstraction, after auditing its exact guarantees.
4. Keep some row/tile operations borrowed and lifetime-scoped.
5. Represent non-host backings with their native view handles rather than
   forcing them through Rust slice semantics.

Any solution must preserve one array semantic, recursive decomposition,
visible backing flavor for performance transparency, and direct liveness of
the actual source.

## Explicitly rejected confusions

- The issue is not per-element Arc counting overhead.
- The issue is not whether mutexes block.
- The issue is not solved by `Arc::get_mut`.
- `col_idx` coordinate metadata is not the array payload.
- A parent-address type should not leak into a sparse-vector surface merely to
  keep the source alive.
- A chain of parent view objects is not automatically equivalent to an
  aliasing pointer into the actual source.

## Current repository consequence

Do not treat the provisional `SparseVector`/CSR-row view work as a settled
owned-view representation. The representation choice is tabled until this
aliasing-owner problem is deliberately resolved.

