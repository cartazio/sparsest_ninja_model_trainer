# Lean layout sketch

This directory is a design scratchpad. It does not modify the production
`numerical-layout` crate.

`lean_north_star.lean` is the only current semantic interface. The Haskell and
Rust files are earlier comparison sketches and are not authoritative.

The API checklist comes from Carter Schonwald's real
`Numerical.Array.Layout.Base.Layout` class in `wellposed/numerical`. Generated
Rust and generated notes are not API authorities.

Current decisions:

- There is no `Dense` layout.
- `Rowed r` means the leftmost coordinate is innermost.
- `Columned r` means the rightmost coordinate is innermost.
- `Permuted p r` generalizes coordinate order.
- `RSlice from to` describes non-strided rank-changing projection.
- `applyProjection` is the defining operation of `RectilinearLayout`.
- The projected representation may depend on the actual `RSlice`, not merely
  its result rank.
- Unsettled factorization, padding, and kernel-memory interfaces are omitted
  instead of being represented by placeholder abstractions.

Open design questions:

- The actual law and associated representation of structural factorization.
- The higher-kinded role of padding when only runtime decomposition pieces,
  rather than a statically known true extent, are available.
- The memory model for kernel tile handles, including mutable accumulating
  output parameters.
