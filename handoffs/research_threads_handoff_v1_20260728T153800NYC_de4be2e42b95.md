# Research Threads Handoff

- Author: Carter Schonwald
- Stamped: 2026-07-28 15:38 America/New_York
- Status: exploratory, non-authoritative

This is a continuity artifact for post-compaction work. It records Carter's live hypotheses and corrections; it does not claim that the designs are implemented or mathematically established.

## Sparse attention and tiling

- The intended structure is addressable entry-cache tiling: source and sink/data tiles become explicit work units suitable for CPU or CUDA scheduling.
- CUDA should receive native data-tile work units, with tile sizes tuned for the particular card. The target comparison is the strongest practical dense-attention CUDA baseline available on the RTX 3060-class device.
- Bottom-level tiles should be small enough to pipeline reads. Alternating row/column nesting may still help, but matrix axes, attention semantics, and tuning parameters must remain distinctly named.
- Stable index positions and semantic axis names are required; machine metaphors such as “lane” should not displace the actual coordinate meaning.
- Ragged nested CSR/CSC is a likely representation: a sparse metadata matrix whose entries describe uniform element tiles or locally packed sparse tiles relative to a local origin.
- Coordinate order and compression/sparsity are explicit per axis, overlapping conceptually with MLIR sparse tensor encodings.
- Sparse work is not intrinsically “source/sink”; those are attention/dataflow roles layered over the sparse coordinate structure.
- Destination-owned scheduling is attractive for avoiding read-modify-write races when gathering source responses into sink/destination state.

## Attention and sequence models

- Each attention head produces, per destination sequence position, a weighted mixture of source value vectors.
- `Q`, `K`, and `V` are learned projections of the incoming per-position representation. The score path must remain visible in equations:

  ```text
  output_i = Σ_j softmax_j(q_i · k_j / √d) v_j
  ```

- RoPE rotates paired coordinates of `Q` and `K`; it makes relative position legible through phase differences rather than merely shuffling local coordinates.
- A fused formulation that consumes projection weights directly may be cleaner and reduce materialization, but it changes the kernel boundary, not the model's algebra.
- Carter explored sequence-domain FFT factorization, then explicitly deprioritized FFT for now.
- Causal masking was challenged as an information/performance design choice rather than metaphysical causality. Any equivalence claim must specify the information-flow constraint and numerical approximation.
- Linear-attention families, Kimi/KDA, gated-delta rules, Mamba/state-space models, and sparse attention remain parallel comparison targets. The actual goal favors sparse methods that can be useful without requiring a GPU.

## Recurrent transducer and semantic cells

Two intersecting design axes motivated the imported `semantic-cells` code:

1. an adaptive recurrent transducer with:

   ```text
   Byte(b) | More | Done
   ```

   `More` means an epsilon/no-output recurrent step (“let me cook again”), `Byte` commits an output symbol, and `Done` halts;

2. stable complex-valued recurrence and gating as a basis for phase-bearing state.

Candidate complex mechanisms include:

- unitary rotations to preserve norm;
- radial gates separating magnitude from direction;
- complex residual/gain updates;
- Kuramoto-like phase coupling;
- gauge-covariant phase attention;
- Wirtinger derivatives for useful non-holomorphic operations;
- mixed or density states when a single complex amplitude cannot represent ambiguity.

## Phase-bearing coordinates

- A coordinate's phase can carry quantized payload bits; a raw `f32` phase has roughly 23–24 mantissa bits in an idealized encoding, while robust usable capacity will be lower.
- Parallel phase channels could encode document position, temporal recency, tone, and prosody.
- Magnitude can represent salience, confidence, or decay. Multiple frequencies/winding numbers can reduce wrap ambiguity.
- Current token embeddings are extremely bit-overprovisioned relative to a token ID. This suggests heterogeneous stable coordinates: payload, semantic phase, magnitude, control, and redundancy.
- Persistent information should be carried as registers/sidebands through layers, not re-embedded from scratch at every layer:
  - immutable source registers;
  - controlled state registers with equivariant updates;
  - freely transformed working channels.

## Order, scatter/gather, and iteration

- Strong reasoning may benefit from transport-order invariance: shuffling physical input fragments should not alter the global result when each fragment retains an unambiguous logical coordinate.
- This is not invariance to changing the logical coordinates.
- Desired forms include:
  - global output invariant to transport order;
  - per-coordinate output equivariant;
  - streaming state confluent after consuming the same labeled set.
- The mechanism resembles sparse scatter/gather message passing:
  1. a destination emits a query;
  2. routing scatters it to relevant sources;
  3. sources respond;
  4. an order-independent reducer gathers responses;
  5. the destination updates;
  6. `More` requests another round.
- Ragged CSR/CSC, sparse CUDA tiles, and recurrent `More` therefore intersect naturally.

## Zero magnitude, masks, and noisy decoding

- A complex scalar can act like `Option<Phase>`:
  - `r = 0`: absent/masked;
  - `r > 0`: present with phase.
- Letter payload position and sentence-order position can be independently nullable channels.
- Pure unitary/radial evolution cannot escape exact zero; an additive proposal path is required to create a value.
- A zero attention logit is not exclusion under softmax. Validity masks must participate explicitly in normalization.
- Phase perturbation becomes a symbol error; low/zero radius becomes low confidence or erasure.
- The complex mean's phase estimates a symbol while its magnitude measures concentration.
- Redundant channels, harmonics, or parity can provide error correction; repeated scatter/gather resembles belief propagation.
- Exact zero alone conflates missing data, uniform uncertainty, and cancellation. Preserve a separate observation bit, higher moments, or density/mixed state when those cases matter.

## Non-lexical coordinates

Potential hidden structure on delimiters/tokens includes:

- bracket kind and orientation;
- nesting path/depth;
- pair identity;
- scope or AST-node identity;
- confidence.

Arbitrary pair identifiers require rename equivariance/alpha-equivalence. Carter located this family of ideas in the Carter Kit Chat/OHP/MetaCog work, not in SnakeSkin itself.

## SnakeSkin and ANF

Repository inspected:

`https://github.com/cartazio/snake_skin_bytecode`

Observed design:

- Python bytecode is a transport “skin” from which AST/program structure can be recovered into a real language/compiler pipeline.
- Its ANF makes intermediates explicit with atomic operands and let-bound results.
- Join points are expressed as codata/additive structure rather than ordinary SSA phi nodes.
- The ANF is a candidate humane IR for reverse-mode automatic differentiation:
  - reverse binding order;
  - primitive VJPs;
  - contraction dualizes to gradient merging;
  - weakening dualizes to zero;
  - joins dualize to splits.

Carter's correction: missing exception, generator, async, recursion, or join-emission machinery concerns faithful embedding of Python semantics. Those gaps do not disqualify the generic ANF/codata IR or its use for AD.

Implementation/migration to SnakeSkin-style ANF is deferred for now. The longer-term hypothesis is to replace ad hoc model architectures with a programmable ANF-like model IR that can run backward for gradients.

## Repository integration direction

- Keep the current layout/storage and RNG work as base.
- Import standalone semantic cells first because their path overlap is zero.
- Review and mutually accept later improvements:
  - L3 projection/access/fiber/leapfrog algebra;
  - L4 layer factoring and traits;
  - attention provenance with actual dispatch instrumentation;
  - GOLF entry-cache and `copy_layout` concepts, not its broken whole snapshot.
- The L4 layer decomposition is architecturally promising, but import it in low-clobber stages: movement-only, then traits, then fanout. Restore the two token assertions absent from that snapshot.
- Keep mechanical transformer diffs as review aids; never apply the current-to-L4 collision map wholesale.

## Unresolved verification obligations

- Audit complex sign and conjugation conventions independently; snapshot tests may share the same mistaken oracle.
- Resolve the known `unitary.rs` and `radial_gate.rs` implementation/oracle differences.
- Establish a dense CUDA baseline and exact RTX 3060 memory/tile model before performance claims.
- Test transport-order invariance/confluence as algebraic properties, not prompt-level aspirations.
- Separate logical coordinate identity from physical stream order in every API.
- Treat Claude-authored/self-signed GitHub commits as unresolved provenance until Carter accepts individual code changes.

