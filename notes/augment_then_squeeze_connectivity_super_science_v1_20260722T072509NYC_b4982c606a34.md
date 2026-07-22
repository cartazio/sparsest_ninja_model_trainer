# Augment-Then-Squeeze Connectivity: a Super-Science Read of NightRoad

Author: Carter Schonwald

Date: 2026-07-22 America/New_York

Status: critical design note grounded in the live Rust tree and named July sources. This is not an implementation report, a trained-model result, or a claim that the current mechanisms compose successfully.

## The answer in one sentence

NightRoad already contains the temporal half of augment-then-squeeze in G6/G8: admit extra coordinates, let task gradients redistribute required function under contribution-aware L1 pressure plus temporary L2 sharing pressure, then condemn and remove low-contribution coordinates. The missing half is a typed connectivity experiment: preserve candidate origin and proposal-group identity, compete within a declared structural domain, and squeeze with the domain's invariants rather than pruning independent coordinates.

The same meta-operation can govern projection support, token support, and tree/view routing, but those are three different state spaces. They must share an experimental protocol, not a representation.

## Super-science lens

Treat every added connection as a hypothesis and every squeeze as model selection under a conservation law.

The useful loop is:

```text
incumbent support
    -> construct an explicit candidate superset
    -> expose incumbent and candidates to the same data and optimizer history
    -> measure contribution, complementarity, and structural effect
    -> select a budgeted feasible support
    -> verify behavior and topology after the intervention
```

This is stronger than ordinary dynamic sparse training when the feasible set carries real semantics: complete feature routes, colored token path covers, exact interval identities, or anchor-specific transient views. A coordinate-level score alone cannot certify those objects.

The central conservation laws are separate:

1. **Projection support:** exact scalar budget after squeeze, causal model-wide reachability, declared per-projection minima, and reproducible coordinate identities.
2. **Token support:** exact row/column degree for the strict-cover arm, complete colored strands, and an explicitly declared causal or bidirectional objective.
3. **Tree/view routing:** stable shared interval identities, cached query-independent upward facts, transient anchor-conditioned traversals, and budgeted specialized downward revisions.

Do not spend one law to buy another. Spectral expansion is not language quality. A complete tile path is not a complete scalar feature strand. A post-hoc attention reconstruction is not a trained routing mechanism. A sparse final support is not evidence that its search procedure was efficient.

## What is executable now

### Projection parameters

Every linear operator is `W = U V^T + S`; the headline arms normally set the optional low-rank branch to rank zero. `S` is mutable scalar CSR. The exact global initial budget is apportioned across projections, while later G3--G8 collection happens per matrix.

G6 supplies a real competition window:

- fresh coordinates enter as Nursery with zero optimizer and contribution history;
- a grace period lets old and new coordinates train together;
- surplus coordinates are ranked by `keep = |w| (sqrt(v_hat) + eps)`;
- the lowest eligible coordinates are condemned;
- condemned coordinates receive boosted contribution-aware L1 pressure and a geometric glide toward the dead threshold;
- while any coordinates are condemned, non-condemned coordinates receive a temporary L2 term proportional to the condemned fraction;
- at the eviction hearing, contribution energy without the glide-induced `|w|` factor decides eviction versus pardon.

At the current defaults, collection occurs every 25 optimizer steps, grace is 12 collections (300 steps), and the condemnation window is four collections (up to another 100 steps). This is already an augment--compete--squeeze schedule, not instantaneous magnitude pruning.

The precise interpretation of the L2 term matters. It does not directly transport weight mass. Under task gradients, L1 pressure removes reliance on condemned donors while L2 makes a correlated receiver population prefer shared realization over a single large replacement coordinate. Whether that redistribution actually happens is an empirical mechanism claim and needs direct telemetry.

### G8 proposal geometry

G8 builds a tiled whole-model functional graph from currently occupied projection tiles. Edge conductance is data-only contribution energy with a small magnitude bootstrap. It then:

1. solves a terminal electrical flow from model input hidden tiles to output hidden tiles;
2. samples complete causal current paths;
3. ranks general absent or unsampled edges using sketched `conductance * effective_resistance`;
4. separately identifies bridges whose endpoints have disjoint sampled-path memberships;
5. optionally ranks quiet cross-path candidates by small resolved voltage drop;
6. installs the union of selected tiles as the next collection's hard admission domain.

The ordinary G6 collector then births scalar coordinates inside those tiles. Structural mutation still occurs only at collection boundaries.

### Token connectivity

The expander attention arm constructs each layer as an edge-disjoint union of colored perfect matchings. Random endpoint switches preserve exact simple regular degree and complete-strand identity. The support is generated once in `Model::new`; it does not evolve from training evidence.

Adding `local_radius` unions a dense local window with the expander support and deduplicates the result. That arm is useful, but it no longer has exact regular degree. Local, expander, tree, and semantic-link budgets therefore need separate ledgers.

The current expander and dense-bidirectional arms train only the final-next-byte objective over a fully observed context. They are not interchangeable with causal all-next-byte attention.

### Tree and attention evidence

The interval-Haar and mixed-arity studies establish representational headroom at random initialization. They do not establish a learned sparse router:

- exact interval coordinates reconstruct value-weighted attention outputs much better than equally budgeted top-k, local, or random supports in the recorded context-257 probe;
- exact-row mass- and value-adaptive cuts modestly outperform balanced trees on aggregate but lose on many rows;
- exact local-16 probabilities usually cost more useful far-field coordinates than they save at equal tiny scalar reconstruction budgets;
- binary, ternary, quaternary, and mixed-radix geometry remain live hypotheses;
- the live `bidi_tree` module is a scalar mechanism probe, not the multi-centered trainer.

The July multi-centered architecture is richer: shared phase-shifted interval substrates, anchor-centered virtual traversals, explicit upward sibling interaction, and sparse specialized downward reinterpretation. Its load-bearing rule is: **share upward facts; specialize downward reinterpretations**.

## Critical gaps in the current implementation

### 1. Candidate provenance is erased before competition

G8 separately computes path, leverage, bridge, and quiet candidates, then unions their tile coordinates into one `BTreeSet`. `SparseMat` receives only `(tile_size, Vec<(row_tile, col_tile)>)`. Newborn coordinates record Nursery/Young/Tenured state, but not:

- candidate origin;
- proposal score;
- sampled path IDs;
- bridge or quiet membership;
- proposal-group identity;
- incumbent versus challenger role;
- the collection that proposed the coordinate.

Consequently, the trainer cannot answer which proposal family survives, whether a bridge displaced a path edge, or whether L2 sharing occurred within a meaningful cohort. This should be repaired before changing the search law.

### 2. Tile paths and scalar strands are not the same entity

A selected G8 tile is an admission region containing up to `tile_size^2` scalar coordinates. A scalar born somewhere inside each selected tile does not automatically form a consistent end-to-end feature route. Current G8 proves tile-level route selection and hard admission containment, not scalar strand continuity.

Two legitimate arms follow:

- **Tile-path arm:** retain the present coarse search and state the invariant at tile resolution.
- **Scalar-strand arm:** generate linked scalar coordinates with a persistent strand identity through compatible projection namespaces.

Neither should borrow the other's name or evidence.

### 3. The proposal graph is mostly closed over currently represented intermediate nodes

Candidate projection edges are mapped through attention and feed-forward tile maps constructed from currently occupied tiles. A candidate whose intermediate output tile is absent from those maps can be dropped before ranking. This is computationally convenient but creates an exploration blind spot: G8 explores new edges largely among already represented latent tile states.

Measure the rejection count by cause and add an explicit new-node proposal control before claiming ambient connectivity exploration.

### 4. Complete G8 routes can use residual bypasses

Residual edges are real functional routes and belong in the graph. But a complete input-to-output sampled path can bypass projection families. Global route completeness therefore does not imply useful coverage of Q, K, V, O, gate, up, or down operators. Log per-family path incidence and maintain explicit minimum support laws where needed.

### 5. L2 sharing pressure is matrix-global

When any coordinate in a matrix is condemned, every non-condemned coordinate in that matrix receives the temporary L2 term. That may be exactly the broad sharing behavior desired, but it cannot distinguish:

- incumbent receivers from newborn receivers;
- coordinates correlated with the donor from unrelated coordinates;
- members of the same switch, path, or bridge proposal from the rest of the matrix.

The first experiment should compare global receiver L2 against cohort-scoped and proposal-group-scoped L2. Do not assume narrower is better; measure where displaced function goes.

### 6. The current keep score is local while useful connectivity is complementary

`|w| sqrt(v_hat)` is a good load-bearing-coordinate signal, but an edge may matter only as part of a route, alternating cycle, sibling interaction, or bridge. Conversely, several individually active edges may be redundant. The squeeze needs both coordinate evidence and group feasibility.

### 7. G6/G8 only returns to the target gradually

The deficit controller intentionally permits temporary population surplus. That is useful augmentation slack. It also means "ten million budget" can refer to the target rather than the instantaneous live count during competition. Report target, pre-augmentation live, augmented peak, and post-squeeze live separately.

### 8. Current performance work is a separate dirty changeset

The live tree contains an uncommitted tensor-workspace allocator, panel lifetime changes, and a blocked sparse adjoint representation, plus staged strict CLI parsing. These may substantially improve the feasibility of larger competition pools, but they are not connectivity evidence. Science runs need a named code snapshot after the performance changes pass their exact semantic oracles.

At this read's snapshot, `cargo test --all-targets` passed: 132 active tests passed and five benchmark tests were ignored. That establishes the current unit/oracle surface, not a valid trained connectivity run or a clean commit boundary.

## A typed augment-then-squeeze protocol

Introduce experiment metadata, not a universal graph type.

```text
CandidateOrigin =
    Random | SideEnergy | CurrentPath | Leverage | Bridge | Quiet
  | MatchingSwitch | TreeRoute | AnchorView | SemanticLink

CandidateRecord = {
    coordinate_or_edge,
    origin,
    proposal_group,
    birth_collection,
    proposer_score,
    incumbent_or_challenger,
    structural_labels,
}

CompetitionRecord = {
    contribution_history,
    weight_history,
    task_gradient_history,
    counterfactual_delta,
    survival_decision,
    decision_reason,
}
```

The six phases are:

1. **Snapshot.** Record model/checkpoint identity, corpus/sample stream, all RNG roots, support identity, and topology metrics.
2. **Propose.** Generate candidates through named independent proposal families. Keep random and separable-side-energy controls at matched counts.
3. **Augment.** Add a declared slack fraction or a fixed number of proposal groups. Preserve origin and grouping.
4. **Compete.** Train incumbent and challenger support together for a fixed evidence horizon. Use the current L1/L2 law as one arm.
5. **Squeeze.** Select a feasible support at the exact post-squeeze budget. Coordinate score informs the objective; structural laws define feasibility.
6. **Audit.** Recompute loss, held-out loss, exact gradients on a probe, topology invariants, runtime, and memory. Continue training long enough to separate immediate intervention shock from durable gain.

Every phase emits a replayable record. A failed proposal is data, not a disappeared coordinate.

## Projection-support realization

### Minimal-change arm: labeled G8 cohorts

Keep G8's existing candidate construction and G6's competition law, but preserve a multi-label candidate ledger through scalar birth and collection. A tile may be selected by several families; keep the full set rather than one winning label.

At squeeze time, compare:

1. current unconstrained per-coordinate G6 hearing;
2. per-matrix exact-budget selection;
3. selection constrained to retain at least one declared complete tile route;
4. selection with per-projection-family minimums;
5. random feasible selection at the same group counts.

This arm asks whether G8's proposal geometry adds value before implementing scalar strands.

### Strong arm: route bundles

Treat a sampled model-wide path as a proposal bundle. Birth compatible coordinates or gates along the route and carry a path ID. Compete route bundles against incumbents, then squeeze using a path-aware objective.

Useful bundle scores include:

- minimum or lower-quantile coordinate contribution along the path;
- total counterfactual loss increase when the bundle is gated off;
- unique terminal/source coverage;
- marginal cut or reachability contribution;
- complementarity with existing paths;
- contribution per byte and per measured FLOP.

A sum alone is unsafe: one hot edge can disguise a broken route.

The current residual bypass requires either explicit projection-family constraints or separate route classes. Preserve residual-only routes as a control; do not silently exclude them.

## Token-support realization: union, compete, resolve an alternating cycle

The colored perfect-matching representation already supplies the cleanest exact experiment.

For one cover and one boundary, choose two targets with old assignments

```text
t0 <- s0
t1 <- s1
```

and propose the crossed assignments

```text
t0 <- s1
t1 <- s0.
```

The union is one alternating four-cycle. During augmentation, expose both old and crossed edges with explicit gates. After the evidence window, select one matching. Either choice preserves row degree, column degree, and cover identity exactly.

This turns the existing random switch-chain initialization into a learned local topology move without solving a global combinatorial repair problem after every proposal.

Required controls:

- random Metropolis switch with a declared energy and acceptance law;
- joint competition followed by contribution-based resolution;
- immediate resolution without a competition window;
- uncolored degree-preserving switch;
- fixed support with equal extra compute;
- support union kept permanently at the augmented degree.

Do not apply the projection `|w| sqrt(v_hat)` score naively to softmax probabilities. Attention edges are input-dependent and normalized jointly. Gate-level contribution, output counterfactuals, exact downstream adjoints, and held-out task loss are the relevant evidence.

Keep local windows, expander covers, tree routes, and semantic links in separate colored budget pools. Their invariants and null controls differ.

## Tree/view realization: augment transient traversals, not storage

The multi-centered design wants a stable canonical interval DAG. Candidate exploration should therefore augment:

- which phase supplies an interval;
- which anchor spines are active;
- which virtual splay traversal is used;
- which coarse downward branches open;
- which semantic cross-links supplement geometry.

It should not destructively rotate shared interval storage per query. Upward states remain cacheable facts. Anchor-conditioned downward messages remain transient or sparsely materialized reinterpretations.

The squeeze is a routing budget per query or per sequence, not necessarily a persistent deletion. Train against fixed candidate supersets first; only later test slow topology refresh from accumulated routing statistics.

The exact-row mass and value oracles define upper-bound teachers. A deployable router receives Q, cached interval summaries, and legal metadata—not the dense attention row it is supposed to avoid computing.

## How the current idea pool intersects

| Mechanism | What it contributes | What it must not stand in for |
|---|---|---|
| G6 L1/L2 evacuation | competition and gradual squeeze | proposal geometry or topology feasibility |
| G8 current paths | model-wide active-route prior | scalar strands or token attention |
| G8 leverage bridges | spectral novelty among represented nodes | semantic relevance |
| G8 quiet cross-links | low-drop alternate connectivity probe | proven useful bridge policy |
| strict token path covers | exact degree and reversible local moves | causal attention unless constructed causally |
| local token windows | exact near context | tree microsegments or exact regularity |
| interval reconstruction | multiscale representational headroom | trained routing evidence |
| shifted 2/3/4 trees | boundary/fanout hypotheses | learned anchor selection |
| anchor spines | short global viewpoints | duplicated full trees |
| downward revision | later-evidence reinterpretation | ordinary retrieval |
| semantic cross-links | non-geometric relations | free oracle labels |
| low-rank branch | global algebraic escape/control | explanation of sparse connectivity |
| boosted heterogeneous attention | residual functional correction | averaging incomparable raw attention maps |

The natural composition is factorial, not serial replacement. Projection-support evolution changes which features can flow through learned linear maps. Token support changes which observed positions interact. Tree/view routing changes how interval facts and revisions are organized. A positive result in one domain does not validate the others.

## Falsifiable hypotheses

**H1: competition-window value.** At identical post-squeeze support and compute, augment--compete--squeeze beats immediate prune-and-regrow on held-out loss and recovery time.

**H2: L2 sharing mechanism.** During condemnation, task-required function moves into multiple correlated non-condemned receivers more evenly with L2 sharing than with boosted L1 alone, without reducing post-squeeze held-out quality.

**H3: proposal value.** G8 path, leverage, bridge, and quiet cohorts have different survival and counterfactual-value distributions after controlling for birth count, tile occupancy, and proposer score.

**H4: provenance interaction.** Multi-labeled candidates selected by both path and bridge criteria survive more often than score-matched single-family candidates.

**H5: structural squeeze.** Constraint-aware squeezing preserves or improves held-out quality at the same scalar budget relative to independent coordinate squeezing because it retains complementary routes.

**H6: learned token switches.** Alternating-cycle competition improves final-next-byte held-out loss over random degree-preserving switches at exact identical degree and edge count.

**H7: adaptive tree routing.** Q-and-summary routing captures a measurable fraction of exact-row oracle headroom without materializing dense attention.

**H8: downward revision.** Sparse downward reinterpretation improves later-evidence disambiguation beyond an upward-only or retrieval-only arm at matched work.

Each hypothesis can fail independently. That independence is the point.

## Measurements that make the loop legible

### Competition and mass flow

- incumbent/newborn/condemned/pardoned/evicted counts by origin and proposal group;
- `sum |w|`, `sum w^2`, contribution energy, and task-gradient energy by cohort;
- concentration and effective support among correlated receivers;
- donor loss versus receiver gain during each condemnation window;
- exact or sketched correlation between donor activation contribution and receiver contribution;
- intervention shock and steps-to-recovery after squeeze.

### Connectivity

- live scalar count and augmented peak;
- occupied tiles and tile occupancy distribution;
- complete path count, unique path count, path overlap, and edge membership multiplicity;
- per-projection-family incidence and bypass rate;
- source/output coverage, model-boundary reachability, and cut slack;
- token row/column degree, colored-cover validity, receptive-field growth, and spectral gap;
- interval phase/anchor load, route entropy, downward opened edges, and cache invalidations.

### Behavior and cost

- training and held-out loss on identical sample histories;
- wall time, peak RSS, allocation traffic, and M4 kernel occupancy;
- exact downstream adjoint differences on small probes;
- distance-, entity-, contradiction-, and later-disambiguation-stratified behavior;
- robustness to seed, prime context size, checkpoint depth, and candidate slack.

## Experiment ladder

### E0: instrumentation before policy changes

Add candidate provenance and proposal-group records. Replay current G8/G6 unchanged. The acceptance criterion is that every admitted coordinate can be traced to a collection and candidate family, and every removal has a reason. This should not change coordinates, losses, or RNG consumption.

### E1: prove or kill the L1/L2 sharing story in a small correlated linear system

Construct known redundant and complementary receiver groups. Augment with challengers, condemn known low contributors, and compare:

- boosted L1 only;
- current matrix-global L2 sharing;
- newborn-cohort L2;
- proposal-group L2;
- random receiver grouping.

Measure where function moves, not merely whether donor weights shrink.

### E2: labeled projection proposal arms

On the mini transformer and temporal corpus, run path-only, leverage-only, bridge-only, quiet-only, union, and random matched candidate arms. Pair init/data/dynamics roots and derive proposal streams by typed domain. Use identical augmentation slack and squeeze schedule.

### E3: alternating-cycle token topology

Begin with strict regular bidirectional support and final-next-byte objective because that is the current executable oracle. Add a small number of non-overlapping switch groups per layer, compete, and resolve exactly. Compare to random switches and fixed support. Only after this is legible construct the causal analogue.

### E4: virtual tree routing

Use a stable exact 2/3 substrate and candidate phase/anchor traversals. Distill from mass/value oracles, then evaluate without oracle inputs. Keep upward-only, downward revision, and semantic links factorial.

### E5: cross-domain composition

Combine only mechanisms that cleared their own gates. Use a small factorial design before a single heroic arm. Report interaction effects: a token topology improvement may disappear when projection support changes, and vice versa.

## Decision gates

Advance a mechanism only if:

1. its topology invariants pass mechanically;
2. its RNG and sample-history pairing are exact;
3. post-squeeze held-out gain survives at least several independent roots;
4. the gain exceeds intervention shock and added routing/proposal cost;
5. the relevant simpler control does not explain it;
6. the result survives at a prime context near the next power-of-two scale;
7. the startup header and artifact metadata prove the actual arm that ran.

Stop or redesign when candidate families cannot be distinguished, augmented slack never returns to budget, routes collapse onto residual bypasses, or the router pays dense-search cost to discover sparse work.

## Recommended first code change

Do not implement learned token switching or scalar strands first. Preserve G8 proposal provenance through the existing G6 competition window without changing the policy.

That one instrumentation step answers whether the current proposal families are meaningfully different, makes the L1/L2 mass-sharing claim observable, and supplies the typed cohort machinery needed by every later augment-then-squeeze arm. It is the smallest change that increases the experiment's information bandwidth rather than merely its mechanism count.

## Source boundary

This note treats the live Rust source as executable truth, the named July notes as recorded evidence with their stated limits, and the multi-centered TeX as architecture intent. Historical handoffs and sidecar prose were used to locate and classify sources, not to override live code.
