# Mixed-arity, virtually splayed attention-tree ideas

Author: Carter Schonwald

Date: 2026-07-21 America/New_York

## Operator sketch

Use one exact observed token sequence with several interacting resolutions:

1. ordinary dense attention inside token microsegments;
2. micro-attention among child summary slots at each tree merge;
3. compressed interval interaction across distant microsegments;
4. anchor-centered global spines over a shared interval substrate;
5. sparse semantic cross-links for important non-geometric relationships;
6. selective downward messages that revise earlier latent interpretations.

This is an exact-near/compressed-far hierarchy, not literally the Fast Multipole Method. FMM is only a useful structural analogy.

## Fanout is part of the merge-cell design

Binary is a baseline, not an invariant. Let a merge have fanout `f`, `r` slots per child, and width `d`.

- Full self-attention among all `f r` child slots has pair work proportional to `f^2 r^2 d` per node. Its path-cost relaxation behaves like `f^2 / log(f)` and favors integer fanout 2.
- `r` parent queries cross-attending into `f r` child slots has work proportional to `f r^2 d`. Its path-cost relaxation behaves like `f / log(f)` and has continuous optimum `f=e`; integer fanout 3 is very close.
- Hardware costs are tiled and discontinuous. M4 utilization may move the empirical optimum away from the arithmetic model.

For an exact 2/3 tree targeting arithmetic mean `e`, the fraction of ternary nodes is

```text
P(f=3) = e - 2 = 0.7182818284590451.
```

Tree depth is multiplicative, so a geometric-mean target is more structural:

```text
E[log f] = 1
P(f=3) = (1 - log 2) / (log 3 - log 2)
       = 0.7567921710249768.
```

Use this as a prior or regularizer, not dogma. Compare fanouts 2, 3, 4, and mixed-radix schedules at matched whole-layer FLOPs and parameters.

The public topology should store an exact child range rather than binary `left/right`. Boundary nodes have only real children; no virtual padding or scalar cleanup trailers.

## Dynamic splaying without destroying cached state

Destructively rotating the shared tree for every query would invalidate stable interval identities, cached upward summaries, anchor references, and downward revisions. Prefer two layers:

- a stable canonical exact-length 2/3 interval substrate;
- a query-specific virtual splay or anchor traversal that brings selected intervals close to the root without mutating storage.

Slow topology refresh remains possible at epoch/checkpoint scale using accumulated layer/head statistics. Query-specific traversals should be transient DAG views over shared interval states.

## Attention mass is not sufficient importance

The context-257 reconstruction sweep found that probability top-k could have worse V-weighted output error than uniform random support. High probability may multiply redundant values, while a low-probability position can carry distinctive value or gradient information.

Candidate interval priorities include:

- probability mass;
- interval detail energy;
- `mass x value variation`;
- predicted reduction in V-weighted output error;
- downstream score-gradient sensitivity;
- contradiction, ambiguity, or entity-relation revision signals.

An exact-oracle experiment may use the already-computed full attention row and V vectors to measure representational headroom. A deployable router may not: it must predict openings from Q and cached interval summaries without first paying dense attention cost.

## Experiment ladder

At equal topology/detail budgets compare:

1. balanced binary;
2. balanced ternary;
3. deterministic 2/3 tree targeting geometric mean `e`;
4. exact-row-mass-adaptive ordered tree;
5. V-residual-adaptive ordered tree;
6. virtual splay/anchor traversal;
7. learned routing from Q and interval summaries.

For merge cells compare:

1. additive pooling;
2. the forced narrow sibling-product cell;
3. parent-slot cross-attention into child slots;
4. full micro-self-attention among child slots.

Keep dense token microsegments, merge attention, upward facts, downward revision, shifted phases, anchor views, and semantic cross-links as independent ablation switches. Report loss, exact downstream adjoint error, memory traffic, routing work, tree-update work, and M4 kernel occupancy in addition to representation error.
