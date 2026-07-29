# Prime training research — source record

Author: Carter Schonwald  
Prepared: 2026-07-29 America/New_York  
Scope: read-only audit of the deep local dense prime-chunk trainer and primary-source trainer research.

## User/session source

- Exact rollout log: `C:\Users\carte\.codex\sessions\2026\07\29\rollout-2026-07-29T15-51-45-019faf6e-db7e-71c2-af6f-65ec50a95c44.jsonl`
- Required extractor: `scripts/extract_carter_turns_v1_20260729T1453NYC_19b68c154f0a.py`
- Closed Carter-turn extraction: `handoffs/shallow_disco_shuffle_carter_turns_v1_20260729T1840NYC_4d598359e69f.md`
- Closed interval: `msg_019faf72-2d9a-7f60-845e-a0d58f36dd5f` through `msg_019fb008-88f8-7f31-8125-e23caf2c6caf`, inclusive.
- Validation: 59 Carter turns; 37,305 bytes; SHA3-256 `4d598359e69f2e0bb629250e618c71eaeccc9171b1836feb039a31d20bc3b4bf`; fresh extractor render was byte-identical.
- Extractor caveat: its final `Path.read_text()` assertion fails on Windows because universal-newline reading converts embedded CRLF in source turns; independent byte comparison against a fresh `render(...)` passed. The extractor was not altered.

## Repository evidence

Observed working tree commit: `c952e593afd6005a3e149222f048a7740c0b2cbb`.

Audited file hashes (SHA-256):

- `src/cli.rs`: `1B12120E478D678F498C1308B3FC13582AFCB8C657FDE073E82A82339E532BDB`
- `src/transformer.rs`: `255D36179E0A5DE0505DF3C58A4C81F8A310A8879B423C6C1F4D267C2031D420`
- `src/attention_support.rs`: `B96EB7B6ABC22AA6E666E1A670CF503B1D27511E9D3D31C632C43DDCE8ED70B6`

Key code references:

- Production cycle and parser: `src/attention_support.rs:5`, `src/attention_support.rs:69-94`.
- Runtime use by logical layer: `src/transformer.rs:51`, `src/transformer.rs:520-523`, `src/transformer.rs:3381-3389`, `src/transformer.rs:3488`.
- CLI allowlist omits `--prime_chunk_cycle`: `src/cli.rs:5-87`; unknown options are fatal at `src/cli.rs:122-166`.
- Final-next-byte objective: `src/transformer.rs:25-31`, `src/transformer.rs:1515-1521`, `src/transformer.rs:3667-3671`.
- Separate seed streams: `src/transformer.rs:3342-3347`.
- Document-aware train/validation spans and uniform-window sampler: `src/transformer.rs:3155-3269`, `src/transformer.rs:3285-3331`, `src/transformer.rs:3720-3784`.
- Dataset trace records each sampled start but no replay reader exists in the trainer: `src/transformer.rs:3786-3837`, `src/transformer.rs:3973-3983`.
- Fixed validation windows: `src/transformer.rs:3879-3894`.
- Constant-LR Adam update: `src/transformer.rs:2244-2263`, `src/transformer.rs:4006-4018`.
- `warmup_steps` gates structural regularization, not LR: `src/transformer.rs:3513-3515`, `src/transformer.rs:3986-3992`.
- Checkpoint architecture fields omit attention implementation and prime cycle: `src/transformer.rs:2317-2385`.
- Sidecar metadata records `attention_impl` but omits prime cycle: `src/transformer.rs:4449-4458`.
- Per-update log has cumulative wall time, loss, and sample starts: `src/transformer.rs:4035-4041`.
- Grad-check samples five embedding coordinates and does not fail on `CHECK`: `src/transformer.rs:3843-3876`.
- Initialization: embeddings use standard deviation `0.02`; sparse projection standard deviation is density-adjusted but not depth-scaled: `src/transformer.rs:452-497`.

Corpus observed:

- `data/scisci_gutenberg.bin`: 2,998,172 bytes.
- `data/scisci_gutenberg.bin.spans.tsv`: six train documents and one validation document; split is document-disjoint.

Verification attempts:

- `cargo test runtime_prime_cycle_parser_requires_exactly_five_primes -- --exact` did not reach the test. The current test binary fails to compile with nine `E0063` errors because `Cfg` initializers at `src/transformer.rs:4577,4624,4674,4722,4802,4847,4881,4925,4976` omit the new `prime_chunk_cycle` field.
- Absence of `--prime_chunk_cycle` from `cli::OPTIONS` was verified directly; therefore the strict parser rejects the argument before `transformer::run` can read it.

## Executable schedule calculation

For sequence length 1024 and 71 layers, layer `i` uses `cycle[i mod 5]`.

The current full-square implementation was counted per layer as:

`floor(1024/p) * p^2 + (1024 mod p)^2`.

Its padded score slots were counted as:

`ceil(1024/p) * p^2`.

The required causal lower-triangular topology was counted per layer as:

`floor(1024/p) * p*(p+1)/2 + r*(r+1)/2`, where `r = 1024 mod p`.

For causal receptive fields, every output position `x` was checked. Starting from `{x}`, reverse traversal of a layer replaces each current position `j` by all positions from its aligned chunk start through `j`. Both cycles cover the complete legal prefix `0..x` for every one of the 1024 outputs by layer 71. The deepest case is the final position.

Results:

| Cycle | Current full-square logical pairs | Required causal logical pairs | Current padded square slots | Causal layers to complete legal prefix |
|---|---:|---:|---:|---:|
| `[29,37,53,71,89]` | 3,969,032 | 2,020,868 | 4,166,646 | 42 |
| `[29,47,59,79,89]` | 4,323,540 | 2,198,122 | 4,478,314 | 37 |
| Candidate delta | +8.9319% | +8.7712% | +7.4801% | 5 layers earlier |

These are attention-score topology counts, not whole-model FLOPs. Physical work for the causal kernel depends on whether it actually skips the upper triangle or merely masks a square computation.

## Primary research sources

- Xiong et al., “On Layer Normalization in the Transformer Architecture” (ICML 2020): https://arxiv.org/abs/2002.04745
  - Pre-LN has better-behaved initialization gradients than Post-LN and was trained without LR warmup in their experiments. This supports testing little/no LR warmup, not assuming it for this novel sparse 71-layer trainer.
- Wang et al., “DeepNet: Scaling Transformers to 1,000 Layers” (2022): https://arxiv.org/abs/2203.00555
  - DeepNorm combines modified residual scaling with derived initialization for very deep Transformers. Relevant as a separate architecture/stability experiment, not a simultaneous change in the prime-cycle A/B.
- Loshchilov and Hutter, “Decoupled Weight Decay Regularization” (ICLR 2019): https://openreview.net/forum?id=Bkg6RiCqY7
  - AdamW separates parameter decay from the adaptive gradient update. It does not justify silently adding decay to the current coupled structural regularization system.
- Groeneveld et al., “OLMo: Accelerating the Science of Language Models” (2024): https://arxiv.org/abs/2402.00838
  - Public training details include AdamW, LR warmup and decay, global-norm clipping, deterministic/reconstructable data order, and full training artifacts.
- Hu et al., “MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies” (2024): https://arxiv.org/abs/2404.06395
  - Introduces warmup-stable-decay and “wind tunnel” small experiments. Useful after the isolated schedule experiment.
- Devlin et al., “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding” (NAACL 2019): https://aclanthology.org/N19-1423/
  - Bidirectional attention needs masked targets to avoid target leakage. Carter instead requires ordinary teacher forcing, so the prime topology itself must be causal.
- Wettig et al., “Should You Mask 15% in Masked Language Modeling?” (EACL 2023): https://aclanthology.org/2023.eacl-main.217/
  - Explicitly separates masking difficulty from the optimization benefit of more predictions. Supports a later multi-target byte-masking experiment.
- Raffel et al., “Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer” (JMLR 2020): https://jmlr.org/papers/v21/20-074.html
  - Systematic comparison of corruption objectives; useful for a later span-corruption design.
- Muennighoff et al., “Scaling Data-Constrained Language Models” (2023): https://arxiv.org/abs/2305.16264
  - Repetition is initially useful but eventually has diminishing value. Relevant to the 3 MB corpus and repeated sampled contexts.
- Yang et al., “Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer” (2022): https://arxiv.org/abs/2203.03466
  - μP transfers tuned hyperparameters across model widths. Relevant only if width scaling becomes a goal.
- Hoffmann et al., “Training Compute-Optimal Large Language Models” (2022): https://arxiv.org/abs/2203.15556
  - Compute comparisons must account for both model size/work and training tokens; supports reporting target-token-matched and compute-matched views separately.
