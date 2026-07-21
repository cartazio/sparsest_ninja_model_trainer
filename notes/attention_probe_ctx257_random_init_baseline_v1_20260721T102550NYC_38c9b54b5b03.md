# Context-257 random-initialization attention-compressibility baseline

Author: Carter Schonwald
Captured: 2026-07-21 10:25 America/New_York
Machine: MacBook Pro, Apple M4 Pro, 48 GiB unified memory
Code base: `3fdc5993edaeb5fa6a9cdfcfda67ad738542d62f` plus the recorded dirty probe change

## Purpose

Establish a null distribution for Candès-style attention-compressibility assays before
claiming that training, semantics, entities, or long-range structure induce sparse
recoverable innovations.

## Instrument

The opt-in one-shot attention probe observes exact causal probability rows after
softmax. Stable TSV schema 1 records:

- Shannon entropy and entropy effective support;
- participation-ratio effective support;
- maximum probability and coherence (`support * max_probability`);
- top-1/2/4/8/16/32/64/128 probability mass;
- probability mass in causal-distance octaves `{0}`, `{1}`, `{2,3}`, `{4..7}`, ...;
- orthonormal Haar non-DC detail energy and the coefficient counts required for
  90%, 95%, and 99% of that detail energy.

Probe activation occurs after gradient-check and checkpoint-resume setup. It therefore
observes the first actual training example at the selected runtime state. `None` layer
or head selectors mean all; a `None` query selector means the final causal query.

## Configuration

The run used the materialized exact oracle, 24 layers, `d_model=2048`, 32 query and KV
heads, `d_head=64`, `d_ff=4096`, context 257, rank zero, sparse budget `10,000,019`, G8,
seed `4,085,104`, one training step, no validation, no finite-difference preflight, and
all 24 x 32 final-query rows.

Raw outputs:

- `attention_probe_ctx257_random_init_raw_v1_20260721T102550NYC_330c77d10b83.log`
- `attention_probe_ctx257_random_init_time_v1_20260721T102550NYC_99e6f4199f67.log`

## Results

All 768 expected rows were present with support 257.

| Metric across layer/head rows | Minimum | Median | Maximum | Uniform reference |
|---|---:|---:|---:|---:|
| entropy effective support / 257 | 0.502364 | 0.814980 | 0.926222 | 1.0 |
| participation support / 257 | 0.285116 | 0.672064 | 0.860068 | 1.0 |
| coherence | 2.340197 | 4.687769 | 18.329494 | 1.0 |
| top-1 mass | 0.009106 | 0.018240 | 0.071321 | 0.003891 |
| top-8 mass | 0.067658 | 0.105861 | 0.246027 | 0.031128 |
| top-32 mass | 0.221052 | 0.302771 | 0.529294 | 0.124514 |

The Haar transform zero-pads 257 probabilities to 512, leaving 511 non-DC detail
coefficients. Coefficient counts needed for detail energy were:

| Energy retained | Minimum | Median | Maximum | Median fraction of 511 |
|---|---:|---:|---:|---:|
| 90% | 13 | 41 | 80 | 8.02% |
| 95% | 25 | 70 | 116 | 13.70% |
| 99% | 67 | 136 | 174 | 26.61% |

Layer means show weaker concentration with depth at initialization:

| Layer | Mean coherence | Mean top-8 mass | Mean entropy-support fraction |
|---:|---:|---:|---:|
| 0 | 6.569047 | 0.135612 | 0.741773 |
| 11 | 5.094010 | 0.105991 | 0.816502 |
| 23 | 4.658702 | 0.100967 | 0.826472 |

Process wall was 17.29 seconds and maximum RSS was 1,453,260,800 bytes.

## Interpretation boundary

Random initialization is already substantially more concentrated than a uniform row.
This establishes a nontrivial null: top-k mass or Haar compressibility alone cannot be
attributed to learned semantics.

It does not establish recoverability of useful long-range support. This is one seed,
one sampled sequence, one query position, and untrained weights. The Haar basis is a
fixed causal-position basis over zero-padded probabilities; it is not the archive's
claimed adaptive hyperplane/tree transform. Stable rank is a matrix property and is
not inferred from these row metrics.

## Next falsifiable comparisons

1. Repeat the same rows over multiple seeds, documents, and query positions.
2. Probe identical examples at stamped training checkpoints.
3. Separate local-octave background from the residual before measuring sparse detail.
4. Measure whether recovered top-k/detail support preserves attention output, loss, and
   entity/transitive-relation behavior—not merely probability-row norm.
5. Add matrix/block probes for stable rank and low-rank-plus-sparse decomposition.
