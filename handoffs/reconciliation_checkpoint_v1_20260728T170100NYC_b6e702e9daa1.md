# Reconciliation checkpoint

Author: Carter Schonwald  
Stamped: 2026-07-28 17:01 America/New_York

## Repository state

- Branch: `carter/wip/spilling_rng_seeds`
- HEAD: `65a3571`
- No commit or push was made during this reconciliation.
- Tracked changes:
  - `benches/support/attention_contract.rs`: 122 lines changed.
  - `models/lean_north_star.lean`: 6 lines changed.
- Untracked work:
  - `crates/semantic-cells/`: 28 files.
  - Two design notes, the earlier continuation bundle and its two source handoffs, and two transformer comparison patches under `handoffs/`.

## Current decisions

- One cross-language semantic: `Array backing layout element`; Lean, Haskell, and Rust notation are presentations of it.
- Backing flavor stays visible for performance semantics: host memory, memory map, RPC, distributed/MPI, and GPU.
- Recursive decomposition preserves backing flavor while layout changes.
- Shared ownership belongs at meaningful chunks or tiles, not individual elements.
- Aliasing and clobber avoidance remain caller/scheduler responsibilities; decomposition helpers should make ordinary disjoint work trivial.
- The attempted CSR-row/sparse-vector API was removed. Rust lacks the desired general safe aliasing-`Arc` mechanism: one ownership control block retaining the source while an exposed pointer targets an opaque interior field or slice. Representation work is tabled.

## Verified artifacts

- `crates/semantic-cells/` contains 28 imported files. Its standalone tests previously passed 110/110, but it is not wired into the root workspace.
- The imported unitary and radial-gate formulas still require an independent semantic audit; the current implementations and oracles share potentially material epsilon conventions.
- `handoffs/array_backing_and_decomposition_design_v1_20260728T163700NYC_eca2bb0cc4ad.md`
- `handoffs/rust_aliasing_arc_and_owned_slices_v1_20260728T165700NYC_46fa847aa186.md`
- The two transformer patch files are comparison/review aids, not approved integration patches.

## Remaining work, in order

1. Finish attention benchmark provenance:
   - Record full CPU ISA feature yes/no state.
   - Record known microarchitecture and cache parameters.
   - Separate machine capability from the kernel actually dispatched.
   - Keep `speedup_ratio = baseline_time / measured_time`.
   - Replace ambiguous `speedup_pct` with `latency_reduction_pct`.
   - Compile the affected benchmarks and run proportionate tests.
2. Decide whether to retain the Lean inclusive-range terminology and verify it with a Lean toolchain, likely through WSL.
3. Independently audit semantic-cells math and provenance before workspace wiring or adoption.
4. Reconcile remaining branch work only by mutually approved semantic cells:
   - projection/fiber/leapfrog ideas, while generic applied projection remains tabled;
   - transformer layer factoring;
   - attention provenance;
   - useful GOLF concepts.
   Do not wholesale-merge a candidate branch.
5. Refresh the broader continuation bundle only after accepted integrations make its older sources materially stale.

## Resume point

Begin with `benches/support/attention_contract.rs`. Inspect the current JSON schema and runtime feature detection, then complete provenance without conflating supported ISA features, selected implementation, and observed performance.
