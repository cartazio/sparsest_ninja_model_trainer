# Cross-path bridge admission

Author: Carter Schonwald

## Definition

A sampled current path is a complete causal input-to-output route. Its edges form the
backbone support. For every functional-graph node, G8 records the set of sampled path IDs
that visit it.

Two nodes are a **cross-path pair** exactly when both are path-covered and their path-ID
sets are disjoint. A **bridge candidate** is a causally legal existing-unsampled edge or
absent projection tile whose endpoints are a cross-path pair. Oppositely ranked complete
paths are therefore alternate routes, not bridges.

Bridge candidates are ranked by the same electrical quantity used for spectral novelty,

```text
score(u,v) = c_candidate * R_eff(u,v),
```

using the collection's Johnson--Lindenstrauss resistance sketch. Each projection admits at
most `--g8_bridge_tiles` bridge tiles in addition to the path backbone and the general
`--g8_leverage_tiles` quota. Exact `(row_tile,col_tile)` identities are deduplicated before
installation.

The general leverage pool contains every unsampled live projection edge plus absent-tile
candidates. This matters at high scalar occupancy: an absent scalar can lie in a tile already
selected by a path, whereas an unsampled live edge still identifies a tile whose remaining
absent coordinates can be admitted. Electrical sampling and resistance-sketch signs use a
derived RNG substream, so optional sketch work cannot perturb downstream collector draws when
it produces no admission.

## Mechanical invariants

- Neural orientation remains causal; the Laplacian's undirected shadow cannot invent a
  backward dataflow edge.
- Both bridge endpoints must occur in sampled complete paths.
- No sampled path may contain both endpoints.
- Selection is deterministic under equal scores: tile coordinates break ties.
- Bridge and general leverage quotas are per projection, not global.
- Admission masks exist only at collection boundaries and never enter forward/backward.
- The `electrical_bridge_rank` profiling region measures membership construction, scoring,
  sorting, and quota selection separately from factorization and solves.

## Mini lint arm

The reproducible lint configuration in `scripts/run_bridge_lint.sh` has 52,428,800 ambient
linear coordinates and exactly 1,000,000 active coordinates: 20 layers, hidden width 512,
feed-forward width 1,024, eight query and key/value heads, and rank zero. It is a mechanical
validation arm, not evidence for Gemma-scale language-model quality.

The real-corpus input is a one-million-byte Git-hosted slice of *The Time Machine*, *The War
of the Worlds*, and *Twenty Thousand Leagues under the Sea*. Its source ledger records Git
commits and content hashes; the corpus SHA-256 is
`a42c422259d400454aef303d56d435d248b840bf5202e8ba0a2cf87294b0dbe0`.

In the first ten-step debug run, all four electrical collections converged below the
`1e-6` physical residual threshold with zero reverse-current mass. Every collection admitted
280 bridges, exactly two for each of 140 projections. General leverage admitted zero extra
tiles because the high-occupancy mini geometry's absent proposal set was already consumed
by the bridge quota. This is an explicit lint-arm geometry observation, not a claim that the
Gemma-scale arm has the same overlap.
