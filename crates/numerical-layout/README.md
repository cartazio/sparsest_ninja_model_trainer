# layout-golf

Tiny Rust crate sketch of Carter-style layout algebra with materialized buffers.

It keeps the core invariant explicit:

```text
Layout = shape + partial index->address + total address->index + next
Array  = layout witness + Vec<T>
```

This is intentionally small, but not addr-only:

- `Array<L, T, R>` stores a real `Vec<T>`.
- `Dense<R>` supports Carter-convention `LeftInner` and `RightInner` orders.
- `Csr` uses `CsrAddr { row, off }`, so `to_ix` is O(1) after address validity.
- `Nest<O, I, R>` is the non-commutative product: address pairs, shape pointwise product, inner enumerates before outer.
- `Tile<L, R>` fixes extent/domain while delegating addressing.
- `Page<L, R>` is homogeneous zero-copy-ish concatenation along the outermost major axis.
- `EntryCache<L>` wraps addresses with a cache key.
- `copy_layout` is the single explicit data-movement primitive.

Run locally:

```sh
cargo test
```

The package is deliberately conservative Rust: no macros, no `unsafe`, no indexing syntax games. Use `.at([x, y])`.
