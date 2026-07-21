# NightRoad M4 Pro profiling checkpoint

Author: Carter Schonwald
Captured: 2026-07-21 09:52 America/New_York
Base commit: `e0f21cf3115b39be5a999d21f830ba9907f7b29a` (`main`, private origin)
Machine: MacBook Pro, Apple M4 Pro, 48 GiB unified memory

## Scope

This checkpoint records the first measured performance and allocation audit of the
24-layer mini transformer with `d_model=2048`, 32 query heads, 32 KV heads,
`d_head=64`, `d_ff=4096`, rank zero, and exact sparse budget `10,000,019` inside
ambient support `1,006,632,960`.

The corpus used for kernel measurements was `data/scisci_gutenberg.bin` (2.9 MB).
It is adequate for deterministic execution measurements but not for substantive
language-model science.

## Green verification

- `cargo test --profile profiling`: 68 active tests passed; 5 benchmark tests ignored.
- `cargo build --profile profiling`: passed.
- `cargo build --profile profiling --features alloc-profile`: passed.
- `cargo build --profile profiling --features tracy`: passed.
- `git diff --check`: passed.
- No trainer, xctrace, or Tracy process remained active at checkpoint time.
- macOS memory-pressure status was green after the large-context run exited.

Warnings are currently limited to known unused/dead-code surfaces and are not test
failures.

## Measurement controls

Short benchmarks use `--grad_check 0 --check_every 0 --ckpt_every 0`.
`--val_windows 0` was added so a nominal one-step timing contains one training
forward/backward rather than one training execution plus eight validation forwards.

The allocation-profile feature wraps the system allocator with atomic counters. It
reports requested allocation bytes and exact 64-byte, 8 KiB, and 16 KiB size classes.
Those totals are cumulative allocation traffic, not simultaneous RSS.

## Measured scale points

| Prime context | Trainer step wall | Process wall | Maximum RSS | Forward allocation bytes | Backward allocation bytes |
|---:|---:|---:|---:|---:|---:|
| 257 | 12.3 s | 15.81 s | 1,424,310,272 | 924,726,220 | 1,115,410,840 |
| 1021 | 152.8 s | 156.38 s | 5,198,807,040 | 4,871,767,196 | 5,629,410,104 |

From 257 to 1021, context increased by 3.972762646 and measured trainer time by
12.422764228. A two-point exponent is 1.826459229; this is a descriptive scale
observation, not a fitted architecture law.

At the current 1021 implementation, 1,000 steps would take approximately 42.44 hours
before validation and structural collection costs.

## Context-257 phase ledger

| Region | Wall | Fraction of end-to-end |
|---|---:|---:|
| end-to-end | 13.168291 s | 100.00% |
| attention backward | 5.600537 s | 42.53% |
| attention forward | 2.330805 s | 17.70% |
| linear forward | 1.856316 s | 14.10% |
| MLP backward | 1.414591 s | 10.74% |
| projection backward | 0.982994 s | 7.46% |

Attention forward plus backward accounted for 60.23% of the measured step. `mlp_core`
is nested inside `linear_fwd` and must not be added to it.

## Memory versus compute

The current mini schedule is full causal attention in all 24 layers. Materialized
probability payload is

```text
24 layers * 32 heads * T*(T+1)/2 causal pairs * 4 bytes
```

| Context | Stored probability payload | Retained non-probability BCache vector payload |
|---:|---:|---:|
| 257 | 0.094851 GiB | 0.564697 GiB |
| 1021 | 1.492684 GiB | 2.243408 GiB |
| 4093 | 23.970712 GiB | 8.993408 GiB |
| 10007 | 143.265804 GiB | 21.988037 GiB |

The retained-vector column audits eight `d_model` vectors and two `d_ff` vectors per
token-layer in the current mini `BCache`. It excludes model state, Vec headers, current
layer scratch, gradients, allocator state, and the OS; it is not an RSS prediction.

Exact online/tiled attention removes quadratic stored probabilities but retains
quadratic full-attention arithmetic. Local, sparse, routed, recurrent, or structured
attention is required to change compute complexity.

## Allocation findings and implemented corrections

1. `initial_young_age` allocated a roughly 60-byte hash preimage Vec for every live
   coordinate. This produced the measured ten-million-allocation 64-byte storm.
   A fixed stack preimage removes that storm while preserving deterministic output.
2. Mini attention retained raw Q/K/V copies needed only by Gemma normalization.
   Ownership transfer removes three `d_model` copies per token-layer.
3. Mini post-attention and post-FF caches retained two additional unused `d_model`
   copies per token-layer.
4. Validation retained the block input despite never running the adjoint.
5. Backward now reuses two dead `d_ff` scratch buffers.

For the one-training/eight-validation context-17 exercise, these ownership changes
reduced cumulative allocation payload from 725,683,204 to 535,091,716 bytes, a 26.26%
reduction. They did not produce a credible context-17 wall-time improvement; the value
is memory scaling and cleaner lifetimes, not a speed claim.

## Profiling facilities added

- Optimized `profiling` Cargo profile with symbols.
- Optional Tracy allocator, spans, capture script, and CSV export.
- Optional in-process allocation counters.
- macOS-safe wall timers: Linux `perf_event_open` is reported unavailable rather than
  invoked using a Darwin syscall number.
- Backward phase separation for MLP, attention, and projections.
- Instruments workaround: profile a disposable ad-hoc-signed binary copy carrying
  `com.apple.security.get-task-allow`; production binaries remain untouched.

## Immediate queue

The iCloud attention archive was reconciled against executable artifacts. Its evidence
levels must remain separate: slab-spike and tiered KV cache are implemented sketches
but not validated; hyperplane/Haar work is primarily diagnostic; the archived causal
intervention scales low-variance PCA/SVD components rather than tree/Haar coefficients;
log-distance, homotopy-band, and hyperplane-tree attention remain proposals. The
electrical-flow implementation operates on projection-support admission, not token
attention. No attention-related zstd design was found.

1. Preserve current materialized attention as a reference arm.
2. Add an exact scalar online-softmax arm saving Q/K/V/output/log-sum-exp but no `p`.
3. Validate loss and adjoints against materialized attention and finite differences.
4. Measure reference versus online at contexts 257 and 1021.
5. Add tiled scalar, NEON, and SME implementations under the same semantics.
6. Compare against MLX fused scaled-dot-product attention on the same M4 Pro.
7. Implement causal local plus logarithmic/octave summaries as the first Carter-native
   compute-changing arm; keep slab floors, content landmarks, entity anchors, and tree
   routing as separate factorial interventions.

## Compute-changing research queue

After the exact online oracle:

1. causal local windows;
2. fixed logarithmic/dilated links;
3. global or landmark tokens;
4. local plus pooled summaries and selected detailed blocks (NSA-like arm);
5. entity-indexed cross-links and persistent document/entity memory;
6. recurrent/linear hybrids after distance-stratified recall diagnostics exist;
7. wavelet/multiscale routing after simpler deterministic multiscale baselines.

Prime scale ladder: 17 for smoke only; 257 baseline; 1021 medium; 4093 after removal
of quadratic stored probabilities; 10007 only for a nonquadratic or sufficiently
optimized attention mechanism.

## Other open work

- Build a substantially deeper document-split Gutenberg science/science-fiction corpus.
- Preserve separate train/validation/test documents and provenance.
- Add associative-distance, entity, and transitive-relation evaluation.
- Integrate packed sparse tiled kernels into the production transformer path.
- Develop static selective activation retention/rematerialization after attention
  storage is corrected.
- Separate and commit the current corpus, tiled-kernel, profiling, and allocation work
  without discarding user-authored changes.
