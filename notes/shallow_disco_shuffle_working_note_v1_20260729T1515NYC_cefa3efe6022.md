# Shallow Disco Shuffle — Current Working Note

Author: Carter Schonwald

## Purpose

This is the current operational note for `carter/wip/shallow_disco_shuffle`.
It records Carter's model idea, the implementation failure, the corrected
performance boundary, unresolved semantics, and the next verification gates.
It is not canonical over Carter's turns or the code.

## Evidence

- Full project-thread Carter turns:
  [shallow_disco_shuffle_carter_turns](../handoffs/shallow_disco_shuffle_carter_turns_v1_20260729T1503NYC_73ee7a292163.md)
- Trailing-24-hour Carter corpus, grouped by authoritative root session:
  [carter_turns_24h_grouped](../handoffs/carter_turns_24h_grouped_v1_20260729T1514NYC_690ed1564c8b.jsonl)
- Pushed implementation under review: commit
  `c952e593afd6005a3e149222f048a7740c0b2cbb`.
- Relevant code:
  `src/transformer.rs`, `src/static_paged_attention.rs`,
  `src/static_paged_qkv.rs`, and `src/attention_support.rs`.

## Carter-stated model requirements

- Vanilla Transformer flavor.
- Every layer owns unique learned `WQ`, `WK`, `WV`, and `WO` parameters.
- Q/K/V activations are projected once per layer invocation.
- Logical work-width cycle is exactly `7, 13, 37, 53, 89`.
- Dense, non-triangular attention is performed over `p`-wide work.
- Never causal. The answer is withheld from the supplied context; observed
  context positions may interact in both directions.
- Work boundaries are internal. Dataset construction, targets, objective, and
  evaluation do not observe or align to them.
- Only the ragged physical trailer is padded; padding is invisible.
- Logical `p`, physical pages, packed storage, and AVX microtiles are different
  entities.
- Dense zero-centered Gaussian initialization; no unitary or symmetric
  constraint.
- Residual width may match concatenated head width when that is better for the
  kernel: `d_model = n_head × d_head`. Rectangular projections remain legal,
  not mandatory.
- Full model has at least 71 layers and more than two heads.
- Smoke model has 20 layers.
- Real Gutenberg/GITenberg data, cloned with Git; environment/run tooling uses
  `uv` or the WSL box.
- Gradients must be finite and meaningfully nonzero.
- Contexts below the long-context target must not suffer pathological setup
  overhead.

## Resolved attention relation

For layer `ℓ`, choose `pℓ` from the selected five-prime cycle and partition the
token axis from origin zero:

\[
I_{\ell,j}=[j p_\ell,\min((j+1)p_\ell,n)).
\]

Each interval receives independent full square, non-triangular attention:

\[
O_\ell[I_{\ell,j}]
=
\operatorname{DenseAttention}
\left(Q_\ell[I_{\ell,j}],K_\ell[I_{\ell,j}],V_\ell[I_{\ell,j}]\right).
\]

Cross-interval attention weights in one layer are zero. Changing `p` across
layers causes interval boundaries to cut across previous boundaries, providing
the disco shuffle and cross-layer information propagation. There is no
layer-dependent phase or shifting; it adds machinery without useful effect.

The intervals remain invisible to dataset construction, targets, objective,
readout, and latent features. They are layer-local relation/work structure.
Attention work is

\[
\Theta\left(Hd_h\sum_j |I_{\ell,j}|^2\right)
=O(n p_\ell H d_h).
\]

The previous v2 spec incorrectly selected globally dense `n × n` attention
tiled into `p × p` rectangles. That erases the proposed model flavor and its
`O(np)` zoom-zoom property.

## What was implemented and why it is invalid

The pushed `PrimeChunks` adapter:

- treated logical `p` as if it implied a physical `QUERY_TILE=PAGE=96`;
- copied projected Q/K/V into fresh chunk vectors;
- built a fresh `StaticPagedQkv`, relation, output, and LSE per interval;
- reset normalization at interval boundaries;
- used causal/triangular support;
- trained all shifted next-byte targets;
- left `padded_chunk_extent` unused in the generic path;
- used a scalar backward that recomputes probabilities;
- compared an immature allocation-heavy adapter against mature SGEMM and
  reported the result as if it described the architecture.

The real AVX QK microkernel geometry is 6 queries × 16 sources. `96` is wrapper
capacity, not the AVX tile.

At context 20K, `p=7` creates roughly 2,858 intervals. The bad adapter would
construct roughly 1.68 GB of transient packed-QKV allocation traffic for that
layer before metadata. This is an implementation defect, not a model tradeoff.

Tests were green but tested the wrong contract. The finite-difference test
covered four embedding coordinates in a tiny one-head/two-layer case with a
2% tolerance. It did not establish the requested gradient or training
experience.

## Zoom-zoom implementation boundary

Per layer invocation:

1. Project complete Q, K, and V exactly once.
2. Pack each complete activation tensor at most once, preferably projecting
   directly into native packed storage.
3. Keep Q/K/V backing storage stable throughout all `p` work.
4. Keep logical scheduling independent of page and microtile geometry.
5. Batch/fuse independent small `p=7` and `p=13` blocks onto the native 6×16
   kernels without allowing cross-block score terms. Physical microtiles may
   span storage boundaries only when cross-block lanes are masked.
6. Reuse caller-owned output, LSE, relation/work-plan, and workspace storage.
7. Implement the backward as a tile-native adjoint of the actual forward
   approximation.
8. Measure projection, packing, QK, normalization, PV, backward, allocations,
   and bytes moved separately.

Forbidden:

- Q/K/V projection, copying, packing, or allocation inside a `p` loop;
- page size or AVX tile size derived from `p`;
- causal or triangular support;
- padded coordinates participating in logits, normalization, output, loss, or
  gradients;
- claiming architecture performance from an adapter dominated by setup.

## Training and data state

Candidate matched presets:

- smoke: `d_model=256`, `n_head=4`, `d_head=64`, `n_layer=20`;
- full A: `d_model=512`, `n_head=8`, `d_head=64`, `n_layer≥71`;
- full B: `d_model=512`, `n_head=4`, `d_head=128`, `n_layer≥71`.

All head widths are multiples of the native 16-wide panel. Full A versus B is
an evidence-driven head-count/head-depth comparison, not a change to the prime
attention relation.

- Corpus: `data/scisci_gutenberg.bin`.
- Size: 2,998,172 bytes.
- SHA-256:
  `e7cf0e482ff7520b8e805dce6576eb8a06a9e24ee544cb34567e233764bae269`.
- Trainer SHA3-256:
  `7edb685454b2c79e0f13fc94e94c7ca765e1c959ed680a83930125a6ca3b25b2`.
- Seven GITenberg documents: six train; *Flatland* validation.
- Source ledger: `data/scisci_gutenberg.bin.sources.jsonl`.
- Span table: `data/scisci_gutenberg.bin.spans.tsv`.
- Existing smoke traces describe the invalid adapter and are not architecture
  or performance evidence.

## Collaboration and process failures

- Implementation began before Carter judged a precise architecture spec.
- QKV parameter matrices, projected activations, logical work intervals,
  physical pages, and AVX microtiles were conflated.
- Corrections were repeatedly sent to the same agent, preserving stale
  representations and sunk design.
- A high-reasoning full-history agent produced a 598-line solution to a JSONL
  filtering task.
- The root then proposed PowerShell after Carter had already preferred WSL.
- The corrected transcript collection is a WSL `jq` filter, not a parser
  framework.
- Accountability should remain factual: action, evidence, consequence,
  corrected invariant. Self-flagellation carries no engineering signal.

## Signal read from Carter's trailing 24 hours

High-signal repeated constraints:

- Keep mathematical semantics, buffer/storage semantics, and hardware tuning
  parameters separately named.
- Do not preserve an old abstraction merely for compatibility when no
  compatibility burden exists.
- Ground designs against Haskell/Lean algebra and actual Rust behavior.
- Make easy operations trivial and difficult operations humanely possible.
- Expose backing/storage flavor when it carries performance semantics, without
  leaking representation types into the mathematical API.
- Preserve full Carter turns and reverse provenance links in handoffs.
- Use WSL/Unix filters for line-oriented data; use Haskell for the typed,
  humane layer above the filter.
- Fresh agents for reframing or independent review; do not accumulate
  corrections in stale subagent context.
- Affect-rich corrections are high-bandwidth technical signals, especially
  when they identify a broken entity distinction.

## Verbatim Carter salience block

The complete turn set remains in the linked transcript artifacts. These
extracts are copied verbatim because Carter's own phrasing is part of the
compaction signal, not decoration.

✨🎉《Carter turns》🎉✨

```text
make suree we use our tiled attention to keep zoom zoom  on the p wise products
```

```text
…..:l why are you changing thebqkv , thryre fixed per layer wrf
```

```text
no fucking causal, label leakage only happe s if you give the answer before asking for it.   we dont know or see or care about chunk boundraries.
```

```text
89 or 257

shifting doesnt seem like it matters so skip
```

```text
whatever leave stuff cleaner and get shit working, it should be oretty zippy, also just do 89
```

```text
we can do roll forward training or rollw backward ?
```

```text
i meant shrinkingbut good point we can do that too
```

```text
make sire gradients are solid too. and that compaction has my words
```

✨🎉《/Carter turns》🎉✨

“Roll forward / roll backward” is resolved by the later turn as a
grow-versus-shrink training trajectory. Reverse-direction text training is a
separate possible experiment, not the meaning of that proposal. The dimension
or structure to shrink remains underdetermined; do not silently pick one.

## Next gates

1. Write a scalar block-local, non-triangular oracle.
2. Implement the exact `7, 13, 37, 53, 89` cycle.
3. Compare the matched 512-wide full presets (`8×64` and `4×128`).
4. Replace or revert the invalid adapter and README claims.
5. Add parameter-identity, one-projection/one-pack, padding-invisibility,
   relation-coverage, and gradient tests.
6. Build the tile-native forward and backward without per-interval allocation.
7. Run 20-layer smoke on real GITenberg data.
8. Construct and verify the ≥71-layer preset.
9. Benchmark 96, 1K, and 20K+ contexts with component timings and allocation
   traffic.
