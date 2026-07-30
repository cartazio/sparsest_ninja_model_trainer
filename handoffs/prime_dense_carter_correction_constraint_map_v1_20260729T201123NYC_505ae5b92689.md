# Prime-Dense Carter Correction Constraint Map

**Author:** Carter Schonwald  
**Artifact role:** Operational handoff; not canonical specification  
**Prepared:** 2026-07-29 20:11 America/New_York  
**Source:** `C:\Users\carte\.codex\sessions\2026\07\29\rollout-2026-07-29T15-51-45-019faf6e-db7e-71c2-af6f-65ec50a95c44.jsonl`

## Reading contract

This is a map of Carter's correction deltas, not a transcript summary. Every
normative Carter rule below cites a direct Carter turn. Derived engineering
requirements are labeled **DERIVED** and are not laundered into Carter quotes.

Evidence locators use `U<n>/L<n>`: the nth Carter message extracted from this
session and its one-based JSONL line. Excerpt descriptors are normalized only
for obvious typing noise. Later corrections dominate earlier exploration unless
the branches are explicitly retained.

Status vocabulary:

- **CURRENT** — latest Carter direction.
- **SUPERSEDED** — explicitly displaced by a later correction.
- **UNRESOLVED** — Carter raised or explored it without settling the design.
- **CURRENT / NOT INTEGRATED** — direction is settled, but the working tree does
  not yet execute it end-to-end.

The implementation observations were checked against the current working tree,
not inferred from earlier assistant claims. No build result is asserted here.

## Semantics

| ID | Correction delta | Direct evidence | Status | Falsifiable acceptance test | Affected surface / checked tree state |
|---|---|---|---|---|---|
| S1 | The product is a deep, local-dense, cycling-prime-block model that must be correct and fast at 1K+ tokens. `89` is not the architecture. | U4/L109 “real goal … deep local dense attention prime block model … fast and correct”; U5/L120 “fly at the 1k plus size token”; U8/L191 “stop … over anchoring on 89” | **CURRENT** | A production configuration with `T >= 1024` completes a numerically checked forward+reverse/update gate and reports latency; no code path assumes every layer uses P89. | `src/attention_support.rs:5` has `[29,37,53,71,89]`; `src/transformer.rs` supports per-layer cycle. Default prime preset still uses `seq_len=127`, so 1K is an explicit run setting rather than the default. |
| S2 | Batching is an evaluation strategy: parallel application of independent local operators. It must not become cross-block attention or a different model relation. | U9/L217 “batching is just parallel application” | **CURRENT** | Serial and parallel runs on identical weights/input are equal within the declared tolerance; perturbing one block cannot affect a disjoint block in the same layer. | `src/prime_attention_8.rs:213-215,336-340` partitions page/head storage with Rayon. |
| S3 | The closed layer cycle replaces P7/P13 with P29/P71: `[29,37,53,71,89]`. | U52/L1607 “drop the 7 and 13 and add two others”; U53/L1621 “yes, let’s measure” after the explicit P29/P71 proposal | **CURRENT** | Compile-time witnesses and runtime/checkpoint identity all produce exactly `[29,37,53,71,89]`; no default semantic path contains P7/P13. | Verified at `src/attention_support.rs:5`. |
| S4 | The packing-selected alternative `[29,47,59,79,89]` is a measured candidate, not an adopted semantic cycle. | U56/L1763 “scan primes through 200 and score packing”; U57/L1781 “also we should measure them”; U58/L1806 requests both schedules | **UNRESOLVED** | Two actual-training arms replay identical samples/seeds/update rules for 100 updates, report loss and latency, and do not mutate source between arms. Adoption requires a later Carter decision. | Runtime cycle parsing exists in `src/transformer.rs`; current default remains S3. |
| S5 | Two non-conflated objectives are required: `prime_chunks_causal` and parallelizable `prime_chunks_rolling`/noncausal. | U99/L3379 “create the causal version and the parallel non causal ones” | **CURRENT** | CLI/checkpoint round-trip distinguishes the modes; causal has no future edge; rolling matches explicit reveal-order evaluation. | `AttentionImpl::{PrimeChunks,PrimeChunksCausal}` and distinct checkpoint tags are present in `src/transformer.rs:14-81`; CLI names are present at `src/transformer.rs:3830-3832`. |

## Cache invalidation and reuse

| ID | Correction delta | Direct evidence | Status | Falsifiable acceptance test | Affected surface / checked tree state |
|---|---|---|---|---|---|
| C1 | Prime-block isolation makes both causal and rolling-bidirectional prefixes cacheable. Ordinary “causal KV cache only” reasoning is too weak. | U102/L3497 “windows actually allow prefix caching”; U103/L3517 “the prime blocks are cacheable because of isolation” | **CURRENT** | Append one token, recompute only invalidated work, and compare every layer output bitwise/tolerantly against a full recomputation for both policies. Cache-hit blocks must remain untouched. | A planner/cache scaffold exists in `src/prime_change_set.rs`; no call from `src/transformer.rs` currently uses it. |
| C2 | Use change-set-driven scheduling with the concurrency pool; invalidation must follow actual changed tokens through each layer's current prime partition. | U104/L3565 “needs correct caching logics too, we can do change set based concurrency pool?” | **CURRENT / NOT INTEGRATED** | For arbitrary sparse edit sets, planner output equals a brute-force dependency oracle at every layer; dispatched tasks are disjoint; cached execution equals full execution. | `ChangeSet`, `CachePolicy`, `plan_layer`, `plan_stack`, `LayerBlockCache` exist in `src/prime_change_set.rs`; module is only exported from `src/lib.rs:11`. |
| C3 | **DERIVED:** rolling-bidirectional invalidation expands a dirty token to its whole intersecting P-block at each layer; causal invalidation expands from the earliest changed token to that block's end. Append-at-end causal remains one query per layer. | Derived from C1/C2 plus the two mode relations; the exact frontier law was assistant work, not a Carter quote. | **CURRENT PROPOSAL / NEEDS END-TO-END PROOF** | Exhaustively enumerate short sequences, every edit position, both policies, and mixed P stacks; compare incremental/full activations and gradients. Include ragged tails. | Unit oracles are present in `src/prime_change_set.rs:313+`; they do not prove transformer integration. |
| C4 | **DERIVED:** cache identity must include model/parameter revision and sequence identity; optimizer updates or reusing storage for another example invalidate all layers. Reveal-length shrink must retract validity. | Required to make “correct caching” falsifiable; not stated directly by Carter. | **UNRESOLVED API, SCAFFOLD PRESENT** | Reuse a cache after one optimizer update and after swapping examples; the API must reject or cold-plan every affected block. Shrink then regrow a prefix and compare with cold execution. | `CacheIdentity { model_revision, sequence_revision }` and `LayerBlockCache::prepare` are present, but not wired into trainer/model revision changes. |
| C5 | **DERIVED:** layer tasks may run concurrently, but a layer barrier is required before the next layer consumes published outputs. Publication must not leave holes. | Follows from U16/L375 partitioning and U104/L3565 pool proposal. | **CURRENT PROPOSAL** | Poison unpublished rows; next-layer execution must never read poison. Random task completion order must produce the same output. | `BlockSlot::publish` enforces a contiguous validity frontier; not integrated into transformer execution. |

## Concurrency

| ID | Correction delta | Direct evidence | Status | Falsifiable acceptance test | Affected surface / checked tree state |
|---|---|---|---|---|---|
| P1 | Do not make the model generally thread-safe. Work is partitioned; retain `Arc` ownership/views but do not add locks merely for parallel layer evaluation. | U15/L358 “we don’t need thread safety”; U16/L375 “it’s all partitioned”; U17/L383 “why did you drop Arc” | **CURRENT** | Thread sanitizer/race-oriented stress over disjoint tasks shows no shared mutable writes; hot path contains no mutex/atomic; Arc-backed immutable views remain cheap aliases. | `src/prime_attention_8.rs` uses exclusive mutable chunks. Full Arc/view preservation across the production integration needs code-level review beyond this handoff. |
| P2 | Use one worker pool; start with 16 workers. Measure 30-thread SMT separately rather than calling logical CPUs physical cores. | U100/L3404 “worker pool”; U101/L3433 “16 threads at first”; U42/L1399 “30 in SMT case” | **CURRENT** | Same run/seed measured at 16 then 30 workers, never concurrently; telemetry records logical visibility and chosen workers; report throughput and variance. | Global Rayon pool at `src/transformer.rs:3789-3800`, default `min(logical,16)`, telemetry at `:4065`. |
| P3 | Let the OS schedule production-like runs unless measurement shows affinity/reservation is beneficial; topology experiments may isolate SMT/core/cache effects. | U43/L1420 “we can also let OS schedule?”; U44/L1434 “depends on IO. check IO per SMT vs core vs cache”; U45/L1459 “or just let the OS not suck” | **CURRENT MEASUREMENT POLICY** | Compare unpinned 16/30 with controlled same-core/different-core/cache-group probes; report cache/IO counters or clearly label their absence. | No affinity API was found in the prime trainer path. |
| P4 | **DERIVED:** rolling-prefix jobs need worker-local model-gradient/tape arenas followed by deterministic reduction; page×head work can write disjoint slices directly. | The need for parallel noncausal work is explicit at U99/L3379; the reduction mechanism is derived. | **UNRESOLVED / NOT INTEGRATED** | Parallel rolling gradients equal the explicit serial prefix mean across multiple worker counts and completion orders; no allocator activity inside jobs. | Rolling remains a serial `for end in 1..=tokens.len()` at `src/transformer.rs:983`. |

## Kernels and layouts

| ID | Correction delta | Direct evidence | Status | Falsifiable acceptance test | Affected surface / checked tree state |
|---|---|---|---|---|---|
| K1 | Prime width is a const/static layer code, selected once at the layer boundary. | U11/L271 “const static param type … layer P codes” | **CURRENT** | All default primes dispatch to monomorphized kernels; no runtime P branch appears in token/block inner loops. | `Prime<const P: usize>` at `src/attention_support.rs:8`; `StaticPrimeCache` dispatch exists in `src/transformer.rs`. |
| K2 | Dense local blocks must not pay a per-application rematerialization/repacking tax. Padding belongs to the representation and is reused. | U10/L237 “no rematerialize tax cause … dense”; U24/L568 “padded data to fill tile size” | **CURRENT** | Allocation/copy counters over 100 hot calls show zero Q/K/V repacks and zero hot-loop allocation after warmup; include forward and reverse. | Static cache retains packed attention/tape in `src/transformer.rs`, but complete projection-to-native-layout/no-repack proof remains open. |
| K3 | Layouts should be nested, capability/evidence-driven, and grounded in the existing Lean/Haskell/static-dense design. Index arithmetic is not the semantic API. | U20/L443 “look at my layout … Lean or HS vibes. indexing is a lie”; U23/L552 “you can nest layouts; look at the static dense codes”; U39/L1330 “HPC Haskell via a straw” | **CURRENT** | Public kernel APIs accept typed layout/prime/orientation capabilities; unsafe address arithmetic is confined to audited leaves; logical P and physical tile are distinct witnesses. | `src/prime_attention_8.rs` documents distinct Q/K/V/O physical orientations. Architectural conformance still needs a focused API review. |
| K4 | The actual hot path needs explicit vectorized tile kernels; do not label a scalar fallback as SGEMM/BLIS. Existing static attention contains the custom tile kernel. | U26/L948 “wait no AVX loop?!?”; U28/L1060 “literal tile kernel in static attn”; U27/L1037 “duh” | **CURRENT** | Disassembly or intrinsic audit proves AVX2/FMA leaf use on supported x86; runtime telemetry names the executed backend; scalar fallback is separately measured/labeled. | `src/prime_attention_8.rs` and `src/dense_kernels.rs` contain AVX2 paths; `prime_kernel_name` distinguishes static/SGEMM/fallback in `src/transformer.rs:88-107`. |
| K5 | Write and measure the 8×8 family, including reverse; do not stop at a proposal. | U29/L1115 “square it better … another kernel”; U33/L1196 “need a reverse tile kernel?”; U36/L1281 “8x8 needs to be written to be measured” | **CURRENT** | For all active primes and ragged tails: scalar forward/reverse oracle, finite differences, padding-poison test, stable-buffer reuse, and compute-only plus trainer A/B. | Paired MR8×8 forward/reverse APIs exist in `src/prime_attention_8.rs`; production telemetry names `static-mr8x8-…+packed-reverse`. |
| K6 | Reverse must preserve layout structure; whether this is expressed as an explicit typed `Dual<L>` remains an open API choice. | U37/L1307 “do we need to dualize reverse layout for gradients?” | **UNRESOLVED** | Demonstrate zero heap transpose/repack in reverse and identical gradients. If `Dual<L>` is adopted, type tests must prevent primal/cotangent capability misuse. | Current packed reverse exists; no verified public `Dual<L>` abstraction was found. |
| K7 | Preallocate hot-path buffers if possible; allocation inside page/head/prefix jobs is suspect. | U38/L1319 “can pre alloc all our buffers?” | **UNRESOLVED QUESTION WITH STRONG PERFORMANCE INTENT** | Allocation profile after warmup reports zero allocation/resizing/Arc construction in kernel task loops; memory bound is reported for T=1024. | Reverse workspace is reusable in `src/prime_attention_8.rs`; rolling-prefix whole-model preallocation is not integrated. |
| K8 | Microkernel bake-off comes before whole-model interpretation; compare custom kernels honestly with naive BLIS on the same shapes. | U25/L916 asks corpus/order and naive BLIS; U40/L1340 “bench them all”; U46/L1468 “micro kernel bake off first”; U47/L1482 “beating BLIS … is sick” | **CURRENT** | Same inputs, warmups, iteration counts, thread count, packing inclusion policy, useful/physical FLOPs, forward and reverse; then end-to-end trainer A/B. | `src/bin/token_attention_microbench.rs` is the relevant harness. Prior session numbers are evidence leads, not re-certified here. |
| K9 | Benchmark names/tables must distinguish custom static/nested kernels, BLIS SGEMM, row AVX, primal/reverse, and tile geometry. | U31/L1147 “static one or BLIS … nomenclature is bad”; U32/L1186 “legible table”; U48/L1531 asks what bold means; U49/L1541 “where’s the table” | **CURRENT** | Machine output contains stable backend IDs; human table states units/protocol and defines emphasis. No label “static” alone identifies a backend. | Runtime names are substantially improved; microbench output requires inspection before claiming complete nomenclature cleanup. |
| K10 | Packing choices require both arithmetic scan and measurement. Worst-case padding slop must be surfaced. | U54/L1735 “what percent slop worst padding”; U55/L1749 “how’s 43?”; U56/L1763 scan primes; U57/L1781 measure | **CURRENT** | Enumerate every prime <=200 under each physical tile geometry, report utilization/overhead, benchmark nominated candidates, and keep locality/model semantics separate from packing score. | Candidate benchmark support exists; current semantic cycle remains S3. |

## Trainer objective and update flow

| ID | Correction delta | Direct evidence | Status | Falsifiable acceptance test | Affected surface / checked tree state |
|---|---|---|---|---|---|
| T1 | Rolling objective is literal reveal → predict next → append ground truth → repeat. At step `i`, only `1..i` is physically loaded. | U71/L2156 “don’t reveal the future till after it’s predicted”; U74/L2216 gives the complete loop; U75/L2224 “do it my way”; U77/L2251 “let’s try this” | **CURRENT** | For every prefix, loss/logits equal an independently constructed model call on exactly that prefix; changing any unrevealed byte cannot change the result. | `rolling_prefix_loss_and_grad` at `src/transformer.rs:969-992` explicitly slices prefixes. |
| T2 | Causal teacher-forced chunking is retained as a separate clever batching/mode, not substituted silently for T1. | U77/L2251 acknowledges the other batching; U99/L3379 explicitly requests causal and noncausal versions | **CURRENT** | Paired mode table reports semantic relation, objectives/pass, latency, loss, and cache policy separately. | Separate mode exists; causal static forward exists in `src/prime_attention_8.rs:139+`. |
| T3 | Each rolling prediction contributes once; the update aggregation must match the explicit prefix objective. Contribution weighting/CML should not distort this load. | U70/L2138 asks prediction per point; U73/L2208 “contribution weighted doesn’t matter in this load?”; U74/L2216 exact objective | **CURRENT, NORMALIZATION DETAIL DERIVED** | Serial explicit sum/mean of every prefix loss and gradient equals trainer update gradients for B=1 and B>1. | Tests named `rolling_prime_update_averages_every_prefix_gradient` exist in `src/transformer.rs`; rolling implementation divides by token count. |
| T4 | CML is not salient to the first correctness/performance validation of this training load; use a real bypass, then reintroduce as a separate axis. | U79/L2330 “CML isn’t salient here does it” | **CURRENT** | `--cml 0` performs no contribution snapshots, penalty/controller mutation, glide, or structural collection; data gradient/update remains identical to a direct optimizer baseline. | `--cml` and bypass branches are present throughout `src/transformer.rs`. |
| T5 | “Actual training” means the real sampler → batch/gradient accumulation → optimizer/update → validation flow, not repeated forward/backward evaluation. | U59/L1832 “actual training”; U60/L1857 “real training flow”; U69/L2121 “real real training flow” | **CURRENT** | A/B uses the executable trainer, applies optimizer updates, replays identical sample traces, and records all changed/disabled subsystems. | Real trainer loop is at `src/transformer.rs:4499+`. |
| T6 | Compare 100 full passes/updates in both prime schedules and report loss. | U58/L1806 “measure 100 full passes in both schedules and loss”; U59/L1832 corrects this to “actual training” | **CURRENT / NOT YET ESTABLISHED BY THIS AUDIT** | 100 optimizer updates per arm, same initialization/data trace/tokens per update, cycle is sole architecture delta, report step/time/token-indexed loss and validation. | Runtime `--prime_chunk_cycle` permits the experiment; no results are certified by this artifact. |
| T7 | Tokens/update, rolling horizon, LR, warmup, and schedule comparison are coupled; there is no settled production token/update choice yet. | U68/L2097 asks good token rolling/schedule variance; U69/L2121 redirects to real flow | **UNRESOLVED** | Sweep tokens/update with fixed cumulative objective tokens and paired seeds; choose via learning/throughput evidence, not update count alone. | CLI exposes batch/sequence and trainer schedules; no Carter-approved final schedule is recorded. |

## Measurement

| ID | Correction delta | Direct evidence | Status | Falsifiable acceptance test | Affected surface / checked tree state |
|---|---|---|---|---|---|
| M1 | Measure all relevant kernels, reverse included, before claiming a winner. | U40/L1340 “did you bench them all”; U46/L1468 “micro kernel bake off first” | **CURRENT** | Matrix covers active primes, QK/PV/reverse, row/custom/BLIS, useful and physical work, with confidence/variance. | Microbench exists; prior results need reproducible command/provenance capture. |
| M2 | Do IO/traffic math per physical core, SMT sibling, and cache-sharing group; also state bus widths. | U41/L1377 “cores hyper or real”; U44/L1434 “IO per SMT vs core vs cache”; U50/L1551 “IO math per core or SMT”; U51/L1589 “and the bus width” | **CURRENT** | Report physical/logical topology, affinity policy, cache hierarchy, SIMD/cache-line/DRAM widths, measured counters or explicit counter absence. | Worker telemetry reports logical CPUs only; no complete counter harness was verified. |
| M3 | Report actual optimizer batch latency, exact running architecture/configuration, and distinguish smoke from production. | U91/L2960 trainer status; U92-93/L2993-3003 correct “which model” to running code; U94/L3013 batch latency; U95/L3023 “real … no larps” | **CURRENT** | Every run prints model dimensions/mode/kernel/cycle/workers/objectives/update and wall time per update. A deep T=1024 one-update gate precedes any long launch. | Metrics config contains those fields at `src/transformer.rs:4352+`; the one-update launch gate is process policy, not a verified code guard. |
| M4 | **DERIVED FROM FAILED EXPERIMENT:** a process consuming CPU for minutes without update 1 is not acceptable evidence of health; stop and fix the execution decomposition. | Carter: U98/L3349 “it was hanging for minutes.” Failure evidence in session: the deep rolling run had no completed update. | **CURRENT PROCESS INVARIANT** | Production launcher has a bounded first-update performance gate and distinguishes live/progressing from merely CPU-active. | No explicit watchdog was found. |

## Observability

| ID | Correction delta | Direct evidence | Status | Falsifiable acceptance test | Affected surface / checked tree state |
|---|---|---|---|---|---|
| O1 | Surface training loss and validation loss in a localhost panel. | U86/L2661 “track / surface loss and val in a local host panel” | **CURRENT** | Panel API tails the selected live metrics file, train/val curves update during a real run, stale/smoke source is visibly identified, HTTP/UI smoke passes. | `tools/training-panel/{server.py,index.html,app.js,styles.css}` exist; trainer emits config/update/report JSONL including `val_loss`. |
| O2 | Observability must identify the running code/model, not the assistant model and not an old smoke artifact. | U92/L2993 “which model”; U93/L3003 “the code that’s running”; U95/L3023 “real … no larps” | **CURRENT** | Panel header/config includes architecture, dimensions, attention mode, kernel backend, cycle, workers, objective count, PID/run stem, and live/stale state. | Most config fields are emitted; PID/live-vs-stale semantics need verification in the panel. |

## Naming and API shape

| ID | Correction delta | Direct evidence | Status | Falsifiable acceptance test | Affected surface / checked tree state |
|---|---|---|---|---|---|
| N1 | Names must encode backend, representation, tile geometry, and direction well enough to distinguish custom static from BLIS. | U30/L1137 asks which is the inline kernel; U31/L1147 rejects names and asks static-vs-BLIS | **CURRENT** | Given any benchmark row/runtime string, a reader can identify `{custom|BLIS|row}`, `{nested|line|token-major}`, `{MRxNR}`, and `{forward|reverse}` without surrounding prose. | `prime_kernel_name` is clear; audit microbenchmark identifiers before declaring complete. |
| N2 | API should read like performance Haskell/Lean lowered through Rust: closed witnesses, nested layouts, explicit capabilities, minimal indexing/ownership trivia. | U18/L399 “power user perf Haskell”; U19/L413 “normal Rust is trash”; U20/L443 “Lean or HS vibes. indexing is a lie” | **CURRENT** | Core layer/kernels can be explained without raw offset formulas; illegal layout/orientation combinations fail at compile time or at one checked boundary. | Partially reflected by const generics and packed types; whole production API remains mixed with runtime indexing. |
| N3 | Legacy `prime_chunks` naming is ambiguous now that causal and rolling are distinct. | U99/L3379 establishes two modes; U31/L1147 establishes strict naming requirement. Exact legacy alias policy was not stated by Carter. | **UNRESOLVED API MIGRATION** | Help/checkpoint diagnostics never print bare `prime_chunks` without resolving it to rolling/causal; migration policy is explicit. | `prime_chunks` currently aliases rolling at `src/transformer.rs:3830`; help prefers explicit names. |

## Process and provenance

| ID | Correction delta | Direct evidence | Status | Falsifiable acceptance test | Affected surface / checked tree state |
|---|---|---|---|---|---|
| R1 | Distill in reverse chronological authority order so later corrections supersede earlier exploration, while retaining contradictory branches. | U3/L97 “reverse order might be better” | **CURRENT** | Constraint map marks S3 current, S4 unresolved, fixed-P89 superseded, and rolling/causal as parallel branches rather than flattening them. | This artifact follows that policy. |
| R2 | All dirty-tree work is in service of this request; preserve it and continue. | U13/L316 “all dirty tree stuff is … in service to this current ask”; U82/L2427 “I committed … get back to work” | **CURRENT** | No unrelated-revert/reset; implementation diff is reviewed as one project change set. | Git status could not be safely asserted in this delegate audit because repository ownership is marked dubious for the delegate account. |
| R3 | Keep code slop down; implement mechanisms, not explanatory scaffolding that never reaches production. | U80/L2388 “keep code slop down”; U95/L3023 “stand up the real … no larps”; U96/L3062 “fix it” | **CURRENT** | No duplicate semantic paths without a tested reason; microbench kernel is wired into production before production performance claims. | Static MR8 is wired; rolling cache/concurrency remains scaffold-only. |
| R4 | Preserve the session log path and delegate Carter-turn extraction/trainer research so intent survives compaction. Recursive delegation is permitted when bounded. | U61/L1874 exact request; U62/L1901 trainer/architecture research goal; U105-108/L3640-3652 corrections-distillation delegation | **CURRENT** | Handoff includes exact source locator, direct evidence for every MUST, implementation acceptance tests, and no production mutation by extraction workers. | This artifact is one result. A separate extraction agent exists; do not assume its conclusions without source verification. |
| R5 | Secrets mentioned in the session are not part of model/trainer requirements and must not enter handoffs or code. | U63-64/L1950-1980 contain credentials; later work identified their roles. The values are intentionally omitted here. | **CURRENT DATA-INTEGRITY GUARD** | Secret scanners find no credential value in repository artifacts; notifications read only external secret state. | No credential value is reproduced by this artifact. |

## Supersession and contradiction ledger

1. **Fixed P89 architecture — SUPERSEDED.** U8/L191 rejects over-anchoring.
   Current default is the five-prime cycle S3.
2. **Old `[7,13,37,53,89]` cycle — SUPERSEDED.** U52-53/L1607-1621
   replace P7/P13 with P29/P71.
3. **“PrimeChunks means one final target over a full window” — SUPERSEDED for
   the trainer objective.** U71-77/L2156-2251 settle literal rolling prefixes.
4. **“Replace rolling with triangular teacher forcing” — SUPERSEDED as the sole
   design, not deleted.** U77/L2251 chooses rolling first; U99/L3379 later
   requests both explicit modes.
5. **“Only causal prefixes cache” — SUPERSEDED.** U103/L3517 corrects the
   assistant: rolling blocks cache by isolation too.
6. **“No thread safety implies remove Arc” — SUPERSEDED.** U17/L383 explicitly
   challenges that move. Current rule is Arc ownership without lock-heavy
   shared mutation.
7. **“Static/custom kernel” and “BLIS” as interchangeable labels —
   CANNOT-LINK.** U31/L1147 explicitly demands that distinction.
8. **Packing candidate cycle adoption — UNRESOLVED.** Measurement was requested;
   semantic adoption was not.
9. **Typed `Dual<L>` and universal buffer preallocation — UNRESOLVED API
   choices.** Carter raised them as questions, not final commands.
10. **Exact production tokens/update/LR/warmup — UNRESOLVED.** Carter redirected
    discussion to defining the real flow before choosing.

## Immediate implementation gates in dependency order

These gates are derived from the current corrections; they are not extra Carter
quotes.

1. Prove the `prime_change_set` planner/cache storage against a brute-force
   dependency oracle, including sparse edits, tails, identity changes, shrink,
   and both policies.
2. Integrate layer caches into actual causal decode and rolling-prefix
   evaluation. A standalone planner is not completion.
3. Parallelize rolling prefix/change-set jobs with preallocated worker-local
   state and deterministic gradient reduction. The current serial prefix loop
   is the dominant known violation.
4. Add exact incremental-versus-cold transformer tests before timing.
5. Run one-update T=1024 gates for causal and rolling at 16 workers. Only after
   those finish promptly, compare 16 versus 30 SMT.
6. Run the controlled 100-update schedule A/B with identical replay and surface
   train/validation loss in the localhost panel.

