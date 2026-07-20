# Nightroad science and source review

Date: 2026-07-19 America/New_York
Author: Carter Schonwald

## State labels

- **Implemented:** present in this tree.
- **Verified:** checked by a named executable test or external source.
- **Measured:** run on this workspace host; not a portability claim.
- **Partial:** executable evidence exists, but the requested trajectory or guarantee is not complete.
- **Proposed:** mechanism is specified but not implemented.

## Outcome

This is substantive research code, not simulated telemetry. The supplied Rust tree now has
an executable official Gemma 4 31B-shaped decoder body, exact 10M/20M mutable sparse budgets,
a real Git-hosted science/science-fiction/fantasy corpus, G1-G6 turnover laws, and a wired G8
whole-model electrical admission arm. Forward and reverse mode are handwritten; sparse
operators never materialize their ambient matrices.

The full test command passes: **63 passed, 0 failed, 2 ignored science benchmarks**, including
doctests. The two ignores are intentionally expensive benchmark probes.

## Definitions

**Ambient coordinate.** One scalar position in a dense projection matrix, whether represented
or not.

**Live coordinate.** One ambient coordinate represented in mutable CSR support, including its
value, Adam state, contribution ring, gradient state, generation, age, cold counter, and
condemnation state.

**Contribution event.** The data-only minibatch mean of per-example squared coordinate
gradients, `mean_b(g_b^2)`. The penalty gradient is written only after the ring event and
therefore cannot falsely vote for itself.

**Keep score.** `|w| (sqrt(v_hat) + epsilon)`, used relationally within a projection. L2 alone
spreads variance; it does not identify a donor. Condemnation plus boosted L1 creates the
selective viscous drain that transfers function before eviction.

**Functional graph.** A tiled directed graph crossing every hidden, attention, residual, and
MLP stage. A tile edge carries one projection identity and `(row_tile,col_tile)`.

**Electrical shadow.** The same graph with positive conductances and symmetric Laplacian for
solving `L(c) phi = b`. Directed identity is retained separately.

**Current path.** A complete source-to-sink route sampled only along stored neural orientation
and positive current `c_e(phi_u-phi_v)`. Backward electrical current is diagnosed, not silently
turned into a neural edge.

**Resistance novelty.** For an absent candidate tile `(u,v)` with proposed conductance `c`,
`c R_eff(u,v)`. G8 estimates resistance distance using a Johnson-Lindenstrauss embedding built
from random edge signs and Laplacian solves. This is distinct from current-path exploitation.

## Executable Gemma 4 shape

The official text-body shape encoded here has hidden width 5,376, feed-forward width 21,504,
60 layers, and 32 query heads. Layers repeat a 5 sliding : 1 full schedule.

| Property | Sliding (50 layers) | Full (10 layers) |
|---|---:|---:|
| head width | 256 | 512 |
| KV heads | 16 | 4 |
| window | 1,024 | global |
| RoPE | full 256 dims, theta 10,000 | first 128/512 dims, proportional theta 1,000,000 |
| raw K/V projection | separate | shared, with distinct K/V normalization semantics |
| sparse maps/layer | 7 | 6 |

The exact decoder linear ledger is **410 matrices** and **29,286,727,680 ambient coordinates**.

| Live budget | Body density | Ambient/live |
|---:|---:|---:|
| 10,000,000 | 0.034145% | 2,928.67x |
| 20,000,000 | 0.068290% | 1,464.34x |

Embeddings, dense normalization vectors, and any vision tower are outside this sparse-body
ledger. The experiment uses a declared byte-tokenizer ablation (`vocab=256`); it does not
claim production Gemma tokenizer equivalence.

## G8 mechanism

At a collection boundary:

1. Aggregate each live coordinate's ring conductance into a projection tile.
2. Pack the 60-layer functional graph, including real residual routes.
3. Inject uniformly at layer-0 hidden tiles and sink uniformly at layer-60 hidden tiles.
4. Optionally bound each block's conductances around its median in log space, then solve
   the grounded symmetric normalized Laplacian and verify the physical KCL residual.
5. Sample complete causal current paths; retain exact projection tile identities.
6. Propose absent tiles from separable input/output data energy.
7. Build a resistance sketch and rank absent candidates by `c_candidate * R_eff`.
8. Hard-constrain births to current-path tiles union leverage tiles.
9. Run the G6 temporal law: overlap, settle, condemn lowest old or new, L1 donor drain,
   receiver L2 spread, pardon recovered donors, reap evacuated coordinates after grace.

The admission mask is ephemeral and never enters forward/backward or checkpoint layout.
Structural mutation occurs only in the collector. Thus the hooks do not create PyTorch graph
breaks because this executable is Rust, and the analogous PyTorch instrumentation boundary is
explicitly outside compiled model execution.

## Measured evidence

### Real corpus

Seven Git-hosted GITenberg sources produced 2,997,536 bytes. SHA-256:
`1e4533ace474b7ea6487fa1e871bdb7ba680ad5df8396001a936dd4b5b3baf71`.
The builder records URLs, Git commits, byte ranges, and content hashes and deliberately applies
no rights/license filter.

### Loss trajectories

These short runs establish executable behavior, not scaling quality.

| Arm / active / schedule | Train loss | Validation loss | Wall | Interpretation |
|---|---:|---:|---:|---|
| G6 / 10M / 20 steps, LR 3e-3 | 17.1338 | 19.3984 | 86.0 s | negative control: learning rate diverged |
| G6 / 1M / 50 steps, LR 1e-4, warmup 20, ramp 20 | 12.7073 | 12.9716 | 142.1 s | stable decline; reaping begins after grace |
| G8 / 1M / 50 steps, span 1 decade, paths + 4D resistance | 12.8754 | 12.7070 | 147.3 s | six verified electrical collections; reaping begins at step 45 |
| G8 / 1M / 25 steps, raw span, AC2(2) | 12.8179 | 12.5848 | 70.5 s | raw electrical blocker removed; one verified collection, not a trajectory |
| legacy G8 / 10M / one step | 13.6563 | 13.2325 | 25.4 s | plumbing smoke; recursive residual was not a valid KCL certificate |

The 1M G6 support grew from 1,000,000 to 1,015,084 over 50 steps because overlap precedes
equilibrium: by step 45, 109 coordinates were reaped and 101 pardoned; by step 50, 124 were
reaped, 3 nursery coordinates deleted, and 286 pardoned. A longer run is required to measure
the density servo's steady state.

### Electrical scale and profiling

At 1M active, tile 128, 128 paths, a four-dimensional resistance sketch, and a one-decade
median-centered conductance span, the 50-step run executed six electrical collections:

- 19,642 nodes; 770,229--773,209 packed edges;
- terminal solves: 281--282 iterations, verified physical residual `4.588e-7`--`8.094e-7`;
- reverse-current fraction `3.802e-7`--`7.030e-7`;
- 28,260--28,523 path tiles plus exactly 820 absent leverage tiles per collection;
- 388,853--397,387 edges were viscosity-clipped per collection.

The earlier raw-conductance 1M/10M smokes used a recursively accumulated CG residual that
became numerically optimistic. Reliable recomputation exposed nonconvergence as ring dynamic
range developed. They remain useful plumbing evidence, but are not electrical certificates.
The raw arm remains an ablation, but is no longer blocked: AC2(2) factored the 19,642-node,
771,116-edge graph in 585.1 ms, reached recomputed physical residual `9.934e-7` in 15
terminal PCG iterations, and used 40 iterations total for four sketch right-hand sides.
Its reverse-current fraction was `3.715e-2`, however, versus roughly `1e-7` for the clipped
arm. Thus viscosity appears to control directional alignment as well as conditioning.

Hardware PMU events were requested directly with `perf_event_open`. This container returned
`ENOENT` for cycles, instructions, cache, and branch events. Software events (task clock,
faults, context switches, migrations) worked. The logs preserve hardware fields as `NA`;
they are not relabeled wall clocks.

### Low-stretch tree result

The 100k-node/400k-edge packed benchmark used 22.9 MiB. The earlier Jacobi-PCG probe converged in 32 iterations
and 129.9 ms. A four-trial conductance-biased spanning-tree heuristic took 1.332 s to build,
had measured total stretch `4.640e7`, and failed to converge within 500 iterations (residual
0.366). The sampled tree is rejected. It is also no longer a prerequisite: G8 now defaults
to AC2 approximate elimination, following Kyng--Sachdeva and Gao--Kyng--Spielman, which
avoids low-stretch-tree construction. `--g8_solver cg` keeps normalized CG as a control and
`--g8_solver ac` selects the lighter AC factor. See `docs/electrical_solver_lineage.md`.

## Easy rolls from the older fuzzy notes

| Idea | Rollability | Concrete next form |
|---|---|---|
| warmup -> overlap -> settle -> transfer -> reap | already rolled | longer equal-token G6/G8 trajectories |
| sample functional paths, not independent weights | already rolled | path overlap/coverage histograms and path-budget sweeps |
| conductance/current sampler | already rolled | data-dependent terminal demand instead of uniform terminals |
| leverage births / spectral sparsifier view | first working roll | increase sketch dimensions; compare exact resistance on sampled candidates |
| resistance metric -> Haar hierarchy | easy next | cluster tile nodes by resistance sketches, then multiscale admission budgets |
| low-stretch trees / ultrasparsifiers | optional comparison | AC/AC2 removes the prerequisite; retain only as a solver-family benchmark |
| tiles | partially rolled | collector remains scalar CSR; promote mutable state to tile-native sparse storage |
| no-graph-break instrumentation | already rolled in Rust | PyTorch observer buffers plus collection-boundary host mutation only |
| real pulp/science corpus | already rolled | HF streaming recipes, document boundaries, byte/tokenizer matched controls |
| Numerical Haskell science layer | easy architecture split | pure laws/reference solvers in a Cabal package; Rust FFI kernels remain execution backend |

For a de novo Haskell layer, prefer a sibling package pinned in `cabal.project` via
`source-repository-package` while APIs churn. A Git submodule also works, but creates a second
checkout/update state machine and is easier to leave detached or stale. Once Numerical Haskell
and this experiment co-evolve tightly, a monorepo multi-package `cabal.project` is simpler.
Keep sparse kernels in Rust until a Haskell implementation proves competitive; Haskell is a
good home for laws, reference models, experiment descriptions, and property tests.

## Remaining scientific delta

1. Long equal-token 10M and 20M trajectories for static, G2, G6, paths-only G8, and
   paths-plus-leverage G8.
2. Data-dependent hot input/output terminal demand; current runs use uniform hidden terminals.
3. Path gates/pilot phase. Current births are small nonzero coordinates, then settle under G6;
   there are no separate zero gates yet.
4. Tile-native mutable training kernels. The working collector is scalar CSR; the AVX2 tile
   kernel is a separate fixed-layout implementation.
5. Higher-dimensional resistance sketches with error bars against exact resistance queries.
6. Replicated AC versus AC2(k) versus normalized-CG solver arms, raw and clipped.
7. Hardware PMU profiling on a host that exposes performance counters.

Primary references: official Gemma 4 configuration and Transformers implementation;
Spielman-Srivastava effective-resistance sampling (`arXiv:0803.0929`); KOSZ
(`arXiv:1301.6628`); Kyng--Sachdeva (`arXiv:1605.02353`); Gao--Kyng--Spielman
(`arXiv:2303.00709`).
