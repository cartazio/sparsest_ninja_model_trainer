# Expander strand and scalar ordering checkpoint

Author: Carter Schonwald

Date: 2026-07-21 America/New_York

## Question

Does the union of independently generated scalar path covers become a useful
per-cut mixer, and is its full scalar bandwidth evidence of density?

## Coordinate semantics

A coordinate is local to a namespace. Concatenation is a tagged disjoint sum of
namespaces; prefix offsets arise only when a physical layout flattens that sum.
Ordering metrics therefore restrict a whole-graph order independently within every
source and destination namespace before measuring relation distance.

## Probe

Each arm used 33 namespaces of prime width 257. One path cover contains 257 disjoint
complete strands, each visiting one coordinate in every namespace. Every adjacent
namespace pair was connected by the cover's shuffled perfect matching. All roots below
were freshly obtained from the operating-system CSPRNG. The normalized second singular
value is estimated for each cut after projecting out the degree-weighted trivial vector.
The recorded arms sampled covers independently and therefore allowed two covers to reuse
the same edge. The estimator treats those duplicates as weighted multiplicities, while
the ordering graph deduplicates support edges. Thus the recorded cut is exactly regular
as a multigraph but not as a simple graph. Schema 3 makes edge-disjoint covers the default;
`--allow-overlap` retains exact replay of these older roots.

| path covers, counting multiplicity | complete strands | experiment root | mean lambda2 | mean gap | worst gap |
|---:|---|---:|---:|---:|
| 1 | 257 | `1016988368e51fa4a3b5008ee3c8403ffe2c1127d58c6a27056e1424e2fed868` | 1.000000 | 0.000000 | 0.000000 |
| 2 | 514 | `dc180ff79f996179dfdbd2bc23741a6a1fe8e7ea31e31721c930daabc62ea7fa` | 0.999349 | 0.000651 | 0.000164 |
| 3 | 771 | `1491a22183bb8f3d73e3ef8eafcbdf68c3b8d9367c6ffd7ffc10807a63d43d03` | 0.938829 | 0.061171 | 0.052835 |
| 4 | 1028 | `473f22a77ac74bb6cd40e26e58a15beda14f695e8d7339db3624e133a96fe72c` | 0.861766 | 0.138234 | 0.125634 |
| 8 | 2056 | `8f1a02ad7bc4351cc7a78987040b2255e968f8b4125688187910fefad103aebf` | 0.655347 | 0.344653 | 0.333697 |

The estimator's structural controls pass: a perfect matching has lambda2 equal to one,
and a complete bipartite graph has lambda2 approximately zero.

A strict schema-3 rerun forbidding repeated edges used fresh root
`96052b2d5f9be13f4631706732afbd7d9d205a0d34d81ca9c237b5f4c2d9625d`.
It produced exactly 32,896 distinct inter-namespace edges, hence a simple 4-regular
bipartite graph on every cut. Mean lambda2 was 0.857835, mean spectral gap 0.142165,
and worst-cut gap 0.130455. The expansion observation therefore survives enforcing
strict distinct degree four.

## Bandwidth is not density

For the fresh `k=4` arm rooted at
`5471ced8c27f079dead198b03a4ec52a85610b95125d092ea32b949a55a383b9`,
the identity ordering had scalar bandwidth 255, scalar matrix density 0.015471,
and scalar band-envelope density 0.015487. The relation is sparse and effectively
full-width, not a dense band. Dense payloads for occupied 8 by 8 tiles inflated scalar
storage by roughly 34 to 42 times across the tested identity, BFS, and RCM orders.

## Interpretation

One cover is a set of disconnected complete paths. Two covers are cycle-like across a
cut and have negligible spectral gap at this width. Three covers begin mixing; four are a plausible
mixing-per-byte point; eight are substantially stronger. The observed second singular
values are close to the random-regular reference `2*sqrt(k-1)/k`.

This establishes plausible expansion for each adjacent bipartite cut, not for the whole
33-stage chain. A long prefix of the chain has only one cut boundary, so its conductance
degrades with prefix length regardless of within-cut mixing.

Namespaced coordinates permit a useful gauge: recursively relabel each destination
namespace so one chosen strand family is the identity. That family becomes an implicit
contiguous spine, while the remaining permutations retain the expanding support. A
specialized permutation-plus-weight representation is therefore a better immediate
candidate than dense band storage or general CSR.

These measurements currently concern scalar feature-flow namespaces. Subquadratic
attention requires constructing and measuring the analogous graph over token or
token-block coordinates. The proposed attention ensemble keeps local microsegment
edges and bidirectional tree/merge edges for exact and multiscale semantics, while
expander edges provide cheap global transport. Training loss and validation trajectories,
not spectral gap alone, decide whether that composition works.

## Token smoke and scalar microbenchmark

A separate bidirectional token-support smoke used prime context 257, eight independently
generated layer supports, four independently sampled path covers, and local radius four.
The recorded schema allowed rare repeated edges between covers. The local arm is a
dense nearby window at each layer and is not itself a strand construction. With fresh
root `1f19f7ab95ac4199481322ecaeacd1bd36ca827044807752077d22a10b8f4101`,
expander-only receptive fields reached 98.0 percent mean coverage after five layers and
100 percent after six. Local plus expander reached 97.7 percent after three and 100 percent
after four. Local-only reached 23.7 percent after eight. This proves directed layered
reachability for the generated bidirectional support, not learning quality.

The corresponding strict token smoke used fresh root
`ff60fb531baf6367f8cd09a3413347ab07cd4ede3763fc9259ad2dab663fd2c7`.
Its expander-only arm reached 98.3 percent mean coverage after five layers and 100 percent
after six, with exactly 8,224 score edges across eight layers. Thus rare duplicate removal
does not explain the reachability result.

Exact full-support controls show that the scalar sparse attention primal and VJP match
the Accelerate dense implementations. At context 1021 and head width 64, a one-head
local-plus-four-family scalar support used 13,213 score edges rather than 1,042,441.
In isolated 31-iteration measurements, dense forward and reverse medians were 2.024 ms
and 1.133 ms; local-plus-expander medians were 0.295 ms and 0.405 ms. Peak resident set
size was 20.9 MB for the dense arm and 5.31 MB for the sparse arm. Dense retained-score
payload was 3.977 MiB versus 0.0504 MiB of retained sparse probabilities.

The microbenchmark is not a production attention path and its arms have different
semantics. It establishes a hardware crossover and an exact reverse kernel control.
Block-sparse attention with dense microblocks remains the next performance candidate.

## Connectivity evolution

Strict path covers define a constrained connectivity state space. A local reversible
move selects two strands in one cover at one namespace boundary and crosses their
destinations. This preserves the perfect matching, swaps the strands' suffixes, and is
rejected if either proposed edge already belongs to another cover.

The union of current and proposed matchings is an alternating cycle. It supplies a
temporary electrical network containing both old and proposed routes. A minimum-l2-energy
flow on that union can compare their currents under one shared demand.

Two algorithms must remain distinguished. A symmetric switch proposal with a Metropolis
energy difference is genuine MCMC. Admitting both edge sets, allowing weights and currents
to compete, and pruning back to strict degree is CML topology evolution but is not
automatically an MCMC transition. Maintaining cover labels preserves explicit complete
strands; an uncolored regular-graph switch preserves degrees but forgets strand identity.

Relevant primary work on degree-preserving switch chains:

- <https://arxiv.org/abs/1412.5249>
- <https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.APPROX-RANDOM.2018.36>

## Replay

```console
target/release/scalar_ordering_probe --stages 33 --width 257 \
  --path-covers PATH_COVERS --crosslinks-per-cut 0 --tile-widths 8 \
  --allow-overlap --seed EXPERIMENT_ROOT
```

The roots are replay identifiers, not permission to reuse a seed for a new experimental
arm.

## Primary neighboring work

- BigBird: local, random, and global sparse attention with linear token complexity.
  <https://papers.neurips.cc/paper_files/paper/2020/file/c8512d142a2d849725f31a9a7a361ab9-Paper.pdf>
- Exphormer: expander-supported sparse attention for graph transformers.
  <https://arxiv.org/abs/2303.06147>
- Native Sparse Attention: hardware-aligned hierarchical sparse attention.
  <https://arxiv.org/abs/2502.11089>
- LongNet: multiscale dilated attention with linear complexity.
  <https://www.microsoft.com/en-us/research/publication/longnet-scaling-transformers-to-1000000000-tokens/>
