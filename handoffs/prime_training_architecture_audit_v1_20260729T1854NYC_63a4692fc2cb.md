# Prime-chunk trainer architecture and actual-training A/B

Author: Carter Schonwald  
Prepared: 2026-07-29 America/New_York

## Bottom line

Do not launch the schedule training comparison yet. Current PrimeChunks is full non-triangular attention and therefore trains only the final next byte. Carter’s required objective is ordinary teacher forcing: position `i` sees inputs only through `i` and predicts byte `i+1`, yielding all 1024 objectives. Implement and verify causal lower-triangular prime chunks at every layer first. The candidate cycle also cannot pass the strict CLI, the checkpoint cannot distinguish the architectures, and the test target does not compile.

Then run one paired actual-training experiment:

- A: `[29,37,53,71,89]`
- B: `[29,47,59,79,89]`
- architecture: 71 layers, sequence length 1024, `d_model=128`, `n_head=2`, `n_kv_head=2`, `d_head=64`, `d_ff=256`, prime chunks, panel projections
- identical initial parameter bytes, sparse coordinates/ages, all four seed streams, corpus digest/spans, sampled-window trace, optimizer/controller state, target-token roll, validation windows, and executable/source hash
- only the prime cycle differs

This is an architecture A/B, not a kernel A/B. Under the required causal chunks at 1024×71, every output position reaches its entire legal prefix with both cycles. The deepest case reaches full-prefix coverage after 37 layers for the candidate versus 42 for the current cycle. The candidate performs 8.77% more logical causal attention-score pairs. Report both target-token-matched quality and compute/wall-matched efficiency.

## Hard blockers

1. **Objective/topology mismatch.** `AttentionImpl::PrimeChunks` uses full `dense_chunk_support` and is classified `final_next_byte`; `loss_and_grad` skips 1023 of 1024 targets. Add causal lower-triangular support for every aligned prime chunk in forward and backward paths, retain the masked trailer, and switch PrimeChunks to all-next-byte loss only after no-future leakage tests pass.
2. **CLI admission.** `transformer::run` reads `--prime_chunk_cycle`, but `src/cli.rs:5-87` does not allow it. Unknown options are fatal. Add the option and a CLI test proving both cycles are accepted and malformed cycles remain fatal.
3. **Checkpoint identity.** `save_ckpt`/`load_ckpt` validate dimensions, RoPE, and Gemma mode but omit `attention_impl`, causal-vs-bidirectional mode, objective, and `prime_chunk_cycle`. Serialize and validate all of them, record them in trace/checkpoint metadata, and bump the checkpoint schema.
4. **Broken test build.** Nine test `Cfg` initializers omit `prime_chunk_cycle`; targeted `cargo test` fails at compile time. Repair all initializers and require the prime parser, causal prime adjoint, no-future leakage, save/resume mismatch, and CLI tests to pass before training.
5. **No trace replay.** Starts are recorded, but the trainer has no trace-input mode. Add deterministic trace replay or, minimally, run paired arms with identical separated seeds and byte-compare/hash their emitted start sequences before accepting results.
6. **Weak gradient gate.** The startup check covers five embedding scalars and prints `CHECK` without aborting. The candidate schedule needs finite-difference checks that touch Q/K/V/O and both full and trailer chunks, with a fatal threshold.

## Token rolling: invariant optimizer units

Define a non-padding objective token as one target position that contributes to the cross-entropy numerator. After the required causal conversion, each unpadded 1024-byte input window contributes 1024 next-byte objectives. Compute padding in the final prime chunk contributes zero. Before that conversion, current PrimeChunks contributes only one target and is not Carter’s intended training objective.

Accumulate microbatches until exactly `K` non-padding objective targets have been seen, divide gradients and loss by `K`, then take one optimizer update. Persist in the checkpoint:

- cumulative objective targets;
- cumulative non-padding input bytes;
- cumulative logical attention pairs;
- partial-roll gradient sum and current roll count, if checkpointing mid-roll.

Use cumulative objective targets—not optimizer-step count—as the primary training x-axis and the unit for LR warmup/decay. Also report cumulative input-context bytes and logical attention pairs. With causal teacher forcing:

`objective_targets = 1024 × examples`, and `input_context_bytes = 1024 × examples`.

Prime-cycle A/B rules:

- hold `K`, LR at every target count, betas, epsilon, initialization, controller settings, and sampling trace identical;
- do not make the prime cycle depend on LR, warmup, beta, or corpus. It is the intervention;
- if later changing `K`, retune LR separately. Adam betas are per update, so changing targets/update changes their memory measured in tokens. To preserve the old token half-life when moving from `K0` to `K`, use `beta_new = beta_old^(K/K0)` as a principled starting point;
- corpus size and validation behavior determine total target budget and decay/early-stop location, not which cycle an arm receives;
- any DeepNorm/residual scaling, AdamW, masking objective, or width change is a separate factorial experiment.

## Two settings, two claims

### S0 — noisy systems/correctness smoke

- one 1024-byte window/update: `K=1024` objective targets, microbatch 1.
- 100 updates per arm = 102,400 objective targets, same single seed and exact sampled starts.
- structural support static (`check_every=0`) so schedule effects are not entangled with pruning/regrowth.
- disable periodic validation inside the timed region; run the same fixed validation windows before and after.
- record per-step deltas from cumulative `UPDATE` wall time; discard build/startup and the first ten updates for steady-state timing.
- claim only: both arms are finite, deterministic, checkpoint-safe, gradient-checked, and produce a rough systems delta. Do not call 100 updates a training-quality result.

### Q1 — credible training-quality comparison

- accumulate eight 1024-byte microbatches: `K=8192` non-padding objective targets/update.
- 1536 updates = 12,582,912 objective targets and 12,582,912 input-context bytes per arm/seed, about 4.2 corpus-byte equivalents.
- at least three paired seeds; every A seed has a B run with identical initial bytes and replayed starts.
- 256 fixed held-out windows sampled across all held-out documents; the present corpus has only one validation document, so add document-level held-out books before treating generalization as broad.
- validate every 256 updates and at the exact final target count.
- primary estimand: paired difference in held-out nats per predicted byte at 12,582,912 targets, with per-seed values and bootstrap or paired confidence interval.
- secondary: area under validation-loss curve versus objective targets; train-loss trajectory on the same sampled windows; median/p95 steady-state update time; input bytes/s; objective targets/s; logical attention pairs/s; peak memory.
- compute-matched companion: stop B at the logical-attention budget reached by A at 12,582,912 targets. Because projection/MLP work is common and substantial, use measured phase time or whole-model FLOP accounting rather than dividing target count by 1.0877 blindly.

The Q1 budget is a minimum informative run, not a convergence guarantee. Pre-register an extension rule—e.g. extend both arms together to 25,165,824 targets only if validation is still improving and no arm-specific stopping rule fires.

## Trainer practice: recommended sequence

For the schedule A/B, preserve the current optimizer and constant LR to isolate the intervention, but sweep a small common LR grid on A before preregistration and freeze the chosen LR for both arms. The current 71-layer model is Pre-LN, and Xiong et al. provide evidence that Pre-LN can avoid warmup, but this custom sparse/dynamic trainer is outside their setting. Therefore include a short stability wind tunnel comparing zero warmup with a small target-token warmup; choose once, then freeze.

After the schedule decision, modernize one dimension at a time:

1. Add global gradient-norm telemetry and fatal non-finite checks; then A/B clipping at norm 1.0.
2. Add LR schedules indexed by objective targets. Warmup-stable-decay is attractive for extendable runs; a simple warmup plus linear/cosine decay is easier to validate.
3. Evaluate AdamW only with an explicit decay exclusion policy for RMSNorm and embeddings and with awareness that CML already supplies structural regularization. “AdamW is modern” is not enough to justify mixing penalties.
4. For 71-layer stability, test depth-scaled residual initialization or DeepNorm separately. Current projection initialization compensates for sparse density but not depth.
5. Only if a bidirectional variant is separately desired, use masked byte/span targets. Never score a target byte visible to its query. That is a different model from Carter’s causal teacher-forced prime network.

Rejected for the schedule experiment:

- all-next-byte loss before causal chunks are proven: target leakage;
- simultaneous cycle, optimizer, LR schedule, masking, or residual-scaling changes: uninterpretable;
- “100 full passes” implemented as repeated forward/backward evaluation without Adam updates: not training;
- equal optimizer steps without equal objective targets: ambiguous if accumulation differs;
- declaring the candidate faster from leaf microbenchmarks: its end-to-end architecture executes different logical work.

## Acceptance gate

Proceed to S0 only when:

- strict CLI accepts and prints each exact cycle;
- all-next-byte PrimeChunks proves each query can reach only keys at positions `<= query`, including full and trailer chunks;
- every one of the 1024 loss positions contributes and changing future input bytes cannot change earlier logits/loss terms;
- checkpoint resume rejects a cycle mismatch;
- full test target compiles and prime parser/adjoint/checkpoint/CLI tests pass;
- paired starts hash identically;
- initial parameter/state bytes hash identically before the first update;
- Q/K/V/O finite differences pass on causal full and trailer chunks;
- logs contain cycle, corpus/source/executable hashes, all seeds, `K`, objective-target count, input bytes, and logical-pair count.

Proceed to Q1 only when S0 is deterministic and finite in two repeated executions per arm.
