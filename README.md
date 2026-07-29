# Sparsest Ninja Model Trainer — formerly sparse_cml Nightroad

## Required reading for agents

Automated agents must read [`clanker_hygiene.md`](clanker_hygiene.md)
completely before doing substantive work in this repository. Its authorization
gate applies: if the environment-provided critical-reading discipline cannot
be loaded, the agent is not authorized to work on this repository.

Bare-metal Rust experiments for decoder language models whose linear operators are never
materialized densely. Each projection is `W = U V^T + S`, where `S` is mutable scalar CSR
support and the optional low-rank escape path is disabled by default for headline budgets.

## Executable architecture

`--arch gemma4-31b` now executes the official Gemma 4 31B text-body shape:

- 60 layers, hidden width 5,376, feed-forward width 21,504, 32 query heads;
- five 1,024-token sliding-attention layers followed by one full-attention layer;
- sliding: 256-wide heads, 16 key/value heads, separate K and V projections;
- full: 512-wide heads, 4 key/value heads, shared raw K=V projection, distinct K/V norms;
- Q/K normalization, four block norms, GELU-tanh gated MLP, partial proportional RoPE in
  full layers, tied embeddings, embedding scale, and final logit soft-cap 30.

The sparse decoder-body ledger is exactly 410 matrices and 29,286,727,680 ambient scalar
coordinates. `--sparse_budget 10000000` and `20000000` are exact global live-coordinate
budgets. The current corpus/tokenizer experiment intentionally uses bytes (`vocab=256`),
not Gemma's production tokenizer; that is a declared ablation, not an architecture claim.

## Support arms

| Arm | Law |
|---|---|
| G1 | absolute magnitude/contribution gates; Nursery/Young/Tenured pressure |
| G2 | exact rank-normalized keep score, hysteresis, bounded churn |
| G3 | G2 plus elastic density response |
| G4 | deficit-driven fill, no budget reap |
| G5 | overlap plus grace and immediate budget reap |
| G6 | warm up; admit; settle; condemn lowest old or new; L1 donor evacuation plus L2 spread; reap after grace |
| G8 | G6 temporal law; whole-model electrical current paths plus resistance-leverage absent-tile births |

G8 packs projection coordinates into a model-wide tiled functional graph. Conductance is
ring energy with a small magnitude bootstrap. The explicit `--g8_conductance_span` option
median-centers and clips each block in log space (`0` is the raw ablation). It solves
`L(c) phi = b` in symmetric normalized-Laplacian coordinates, verifies the physical KCL
residual `b-L phi`, and samples complete
forward paths proportional to positive current, and maps their exact projection tiles back
to the collector. Separately, a Johnson-Lindenstrauss resistance sketch ranks absent tiles
by `c_candidate * R_eff`. Cross-path bridge admissions rank existing unsampled edges and
absent candidates whose endpoints are covered by disjoint sampled-path memberships.
General leverage ranks every unsampled projection edge as well as absent candidates; limiting
it to absent-scalar proposals can leave an apparently nonzero quota empty when paths already
cover those proposals' tiles. Electrical path/sketch randomness uses a derived substream, so
turning a zero-yield sketch ablation on cannot perturb the later collector RNG.
Admissions are hard-constrained to the union. Tensor structure is
changed only at collection boundaries, so instrumentation does not enter forward/backward.

G8 now defaults to AC2 approximate-Cholesky-preconditioned CG (`--g8_solver ac2`,
`--g8_ac_k 2`). One factor is reused for terminal flow and every resistance-sketch solve.
`--g8_solver ac` selects standard AC; `--g8_solver cg` retains normalized CG as the control.
This is the Kyng--Sachdeva / Gao--Kyng--Spielman elimination line and does not require a
low-stretch spanning tree. Every PCG convergence claim is checked against the recomputed
physical KCL residual. See `docs/electrical_solver_lineage.md` for the algorithm distinctions,
upstream pins, and first raw-conductance result.

## Real corpus

`scripts/build_corpus.py` uses a `uv` script header. It builds a byte corpus from Git-hosted
GITenberg repositories and optionally Hugging Face streaming datasets. It deliberately does
not filter by rights or license. `corpora/scisci_gutenberg.toml` currently selects seven
science/science-fiction/fantasy books and records source URLs, Git commits, byte ranges, and
hashes. The measured corpus is 2,997,536 bytes with SHA-256
`1e4533ace474b7ea6487fa1e871bdb7ba680ad5df8396001a936dd4b5b3baf71`.

## Build, test, run

```sh
cargo test

cargo run --release --bin sparse_cml -- \
  --transformer 1 --data data/scisci_gutenberg.bin \
  --arch gemma4-31b --arm g8 --sparse_budget 10000000 \
  --seq_len 8 --steps 1000 --warmup_steps 100 --check_every 25 \
  --g8_tile 128 --g8_paths 128 \
  --g8_resistance_dims 4 --g8_leverage_tiles 2 \
  --g8_bridge_tiles 2 \
  --g8_solver ac2 --g8_ac_k 2 \
  --g8_conductance_span 1 \
  --lr 0.0001 --rank 0 --perf_events 1 --stem output/g8/run
```

The experimental `--arch prime-chunks` preset is a 71-layer, 512-wide,
eight-head model. Layer `l` uses full-square, non-triangular attention
independently in non-overlapping intervals whose widths cycle through
`7, 13, 37, 53, 89`; only the final ragged interval is logically masked.
Logical interval width is independent of packed pages and the AVX microkernel.
Q, K, and V are projected once per layer, packed once per layer on accelerated
hosts, and reused across every interval. The objective withholds the final
byte and scores only that unseen byte. A smaller real-corpus smoke
configuration is:

```sh
cargo run --release --bin sparse_cml -- \
  --transformer 1 --data data/scisci_gutenberg.bin \
  --corpus_spans data/scisci_gutenberg.bin.spans.tsv \
  --arch prime-chunks --n_layer 20 \
  --d_model 256 --n_head 4 --n_kv_head 4 --d_head 64 --d_ff 512 \
  --seq_len 96 --steps 2 --rank 0 --check_every 0 \
  --val_windows 1 --val_every 1 --report_every 1
```

`--g8_resistance_dims 0` is the paths-only ablation. Hardware performance monitoring unit
(PMU) counters are requested directly with Linux `perf_event_open`; unavailable counters
are printed as `NA`, never replaced with timers under hardware labels.

See `NIGHTROAD_REVIEW.md` and `docs/nightroad_gemma4_31b.tex` for definitions, evidence,
loss trajectories, limitations, and the experiment grid.

`docs/cross_path_bridge_sampler.md` defines the bridge mixture and
`scripts/run_bridge_lint.sh` runs its 52.43M-ambient/1M-active real-corpus lint arm.
