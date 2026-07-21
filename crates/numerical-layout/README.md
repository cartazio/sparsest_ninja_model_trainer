# numerical-layout

Author: Carter Schonwald

Zero-dependency Rust substrate for Carter's address-centric layout algebra and
the NightRoad sparse/tiled ML experiments.

The package separates:

- logical XYZ coordinates;
- blocking shape at the current structural layer;
- representation-owned addresses and traversal;
- rectilinear axis structure;
- storage buffers and residency.

Implemented now:

- `Layout<R>` with logical shape, blocking shape, fresh-allocation logical
  form, layout order, lookup/decode, next/previous address, directional GE/LE
  seek with vital address hints, population count, and signed enumeration
  displacement;
- XYZ Dense Row and Column leaves;
- ordinary row-compressed CSR with empty rows and run-compressed empty-row lint;
- `Nest outer tile inner`, using inner logical shape for coordinate decomposition
  and inner blocking shape for the tile invariant;
- `RectilinearLayout`, whose structural shape is the base layout's blocking
  extent;
- a zero-dependency, type-level Rust analogue of `RSlice from to`;
- typed validation of `RSlice` against the current rectilinear/blocking shape.

Still deliberately open:

- exact directional-hint preconditions beyond result-preserving fallback;
- blocking-aware `ApplySlice` result layouts for Dense, CSR, and Nest;
- CSC, Page, EntryCache, and nonresident storage interpretations;
- transpose and richer fresh-allocation logical forms for views.

Run the package laws independently:

```console
cargo test --manifest-path crates/numerical-layout/Cargo.toml
```
