# Carter Prime-Attention Corrections — Operational Handoff

Author: Carter Schonwald

Status: operational extraction, not canonical implementation truth.

## Scope and verification

- Primary source: `C:\Users\carte\.codex\sessions\2026\07\29\rollout-2026-07-29T15-51-45-019faf6e-db7e-71c2-af6f-65ec50a95c44.jsonl`
- Session: `019faf6e-db7e-71c2-af6f-65ec50a95c44`
- Source is live/append-only. Verification snapshot: 3,726 physical JSONL records, 0 parse failures, 7,620,165 bytes, snapshot SHA3-256 `35f5df0877c311a117373d223568418c4b7744c25fafbede6fc9632a638cb57c`.
- Independent counts: 108 `response_item/message role=user` records; two are injected plugin/AGENTS/environment envelopes at lines 6 and 1212, not Carter turns; 106 Carter-authored turns remain. Independent `event_msg/user_message` count: 106.
- Correction-bearing set: 68 Carter turns. Selection includes rejections, revisions, sharpenings, repairs, and materially narrowing probes about the technical model, semantics, benchmark, naming, execution, or process.
- Secret-bearing lines 1950 and 1980 are excluded and redacted. They are not corrections. No credential value is reproduced here.
- Extraction was reviewed newest-first. The ledger below is newest-first, while every locator retains UTC timestamp, source line, and message ID.
- Claims about implemented code, measurements, hardware, and trainer state remain unverified unless independently checked against code/execution. This artifact records Carter's corrections to the agent's working model.

## Extraction trigger (not counted in the 68-turn correction set)

The current delegation request is recorded separately because it commands this extraction rather than correcting the prime-attention design:

- `L3652 · 2026-07-30T00:09:05.563Z · msg_019fb05a-731b-74e3-957f-cac8cae96bb7`: confirms shared understanding.
- `L3644 · 2026-07-30T00:09:00.893Z · msg_019fb05a-60dd-7de0-a10a-ba51176e25e4`: delegate one or two agents to extract corrections and distill logs.
- `L3642 · 2026-07-30T00:09:00.881Z · msg_019fb05a-60d1-7d13-b190-27adac3309c7`: recursive delegation may be useful.
- `L3640 · 2026-07-30T00:09:00.870Z · msg_019fb05a-60c6-7c70-8fc2-dd724567f6fd`: same delegation instruction.

## Correction chains

### 1. Cache semantics: prime-block isolation enables change-set recomputation

Locators:

- `L3565 · 2026-07-30T00:04:49.620Z · msg_019fb056-8b54-7f83-93ef-bc4f29be6cd5`
- `L3517 · 2026-07-30T00:02:55.224Z · msg_019fb054-cc78-7c40-bc40-049a6f62efb3`
- `L3497 · 2026-07-30T00:00:24.583Z · msg_019fb052-8007-7953-b9dc-cc0898a1dd64`

Target repaired: the agent treated rolling noncausal prefixes as broadly non-cacheable and causal inference as the only meaningful cache win.

Carter's correction: “the prime blocks are cacheable because of isolation”; use correct caching logic and a “change set based concurrency pool.”

Implementation consequence: represent changed token ranges explicitly; at each layer map them to affected prime blocks, recompute only those blocks, publish disjoint writes after a layer barrier, and propagate the resulting change set. Causal append and rolling-bidirectional invalidation are distinct policies over the same typed cache/pool substrate.

Supersession: this replaces the earlier “parallelize 1,024 independent full-prefix applications” plan. Parallel prefix jobs remain a reference/fallback, not the intended optimized rolling implementation.

### 2. Two semantic modes, one persistent pool, 16 workers first

Locators:

- `L3433 · 2026-07-29T23:58:16.550Z · msg_019fb050-8be6-7d30-90c7-e91dcfd9509d`
- `L3404 · 2026-07-29T23:56:55.277Z · msg_019fb04f-4e6d-7301-b4c5-94db6f77bfc9`
- `L3379 · 2026-07-29T23:56:04.764Z · msg_019fb04e-891c-7c01-afda-36799f0533a5`

Target repaired: forcing causal and rolling objectives through one execution schedule.

Carter's correction: create both the causal version and parallel noncausal version; use a worker pool; begin with 16 threads.

Implementation consequence: distinct CLI/checkpoint identities and correctness tests; one persistent pool reused by page×head work and rolling/change-set work; no spawn-per-prefix; 16-worker production gate before SMT exploration.

Supersession: 30-SMT remains a later measured schedule, not the initial default.

### 3. Runtime honesty: a multi-minute first update is a failure signal

Locators:

- `L3349 · 2026-07-29T23:54:42.659Z · msg_019fb04d-4863-7cb3-b650-e51b7f55cb98`
- `L3062 · 2026-07-29T23:31:08.057Z · msg_019fb037-b299-7741-a6fb-d99998cd7e42`
- `L3023 · 2026-07-29T23:30:03.502Z · msg_019fb036-b66e-7712-bba8-bdea44ef134a`

Target repaired: presenting a deep production-shaped run as healthy while it produced no update for minutes, after relying on toy smoke results.

Carter's correction: it “was hanging for minutes”; “stand up the real shit … no larps”; fix the actual implementation.

Implementation consequence: a bounded one-update latency gate must precede long launch; report PID/config/progress honestly; never infer deep 1K viability from tiny T=32 or T=128 controls.

Supersession: the serial rolling-prefix deep launch is rejected as a viable production run.

### 4. Report the running architecture and update latency, not the assistant model

Locators:

- `L3013 · 2026-07-29T23:29:30.446Z · msg_019fb036-354e-7f02-af8b-940fb59ec719`
- `L3003 · 2026-07-29T23:27:32.560Z · msg_019fb034-68d0-7d23-817b-bc2a9447390a`
- `L2993 · 2026-07-29T23:27:07.798Z · msg_019fb034-0816-7d30-9aff-ba599a2ddfcb`

Target repaired: entity conflation between the Codex serving model and the Rust model/process being trained.

Carter's correction: “the fucking code that's running”; give batch latency per update.

Implementation consequence: status reports must name architecture, dimensions, attention mode/kernel, corpus/schedule, worker count, live PID/state, and measured optimizer-update latency.

Supersession: assistant-model identity is irrelevant to trainer status unless explicitly asked.

### 5. Windows tool provenance and observable training

Locators:

- `L2877 · 2026-07-29T23:23:53.570Z · msg_019fb031-1162-7021-b5c9-d700d1870bb5`
- `L2661 · 2026-07-29T23:15:48.633Z · msg_019fb029-ab19-75f2-a839-b3da692a8e55`

Target repaired: using an application-private `uv` path without explaining provenance; training without live loss/validation visibility.

Carter's correction: fix PATH and explain Winget versus Jan; surface loss and validation in a localhost panel.

Implementation consequence: use the standalone Winget-managed Astral `uv`, keep PATH provenance legible, and stream task loss, validation loss, throughput/update latency, model identity, and run state to a loopback-only panel.

Supersession: the Jan-bundled `uv` is not the preferred persistent tool path.

### 6. Serde patches are tactical; programmatic architecture is the real repair

Locators:

- `L2498 · 2026-07-29T23:07:15.946Z · msg_019fb021-d86a-7793-af03-001eced70ea3`
- `L2463 · 2026-07-29T23:05:26.765Z · msg_019fb020-2ded-76a1-9e78-4a4944e69d2b`

Target repaired: treating repeated stale configuration/serde fixtures as the architectural solution.

Carter's correction: probe whether serdes are stale; “the real fix is programs ;)”, deferred.

Implementation consequence: make the immediate checkpoint/config repair minimal, but preserve the design direction toward typed programs that derive configuration identity/serialization rather than duplicating fields across fixtures.

Supersession: programmatic derivation is explicitly later work, not authorization to expand the current trainer patch.

### 7. Repository state and code-quality boundary

Locators:

- `L2427 · 2026-07-29T23:04:01.195Z · msg_019fb01e-dfab-7793-af9b-e803d2cb487b`
- `L2396 · 2026-07-29T23:01:30.071Z · msg_019fb01c-9156-7853-83b0-3f405581dc99`
- `L2388 · 2026-07-29T23:01:17.016Z · msg_019fb01c-5e58-7633-be50-57daffd50cf9`
- `L316 · 2026-07-29T20:03:49.082Z · msg_019faf79-e4d9-74b2-9722-2033ee446ce5`

Target repaired: pausing over dirty-tree ownership after Carter declared it in scope, and allowing implementation sprawl.

Carter's correction: all dirty-tree work serves the ask; later Carter committed it and ordered work to resume; keep code slop down.

Implementation consequence: inspect repository state, preserve unrelated content, then continue without re-litigating authorized changes; use small typed modules and focused diffs.

Supersession: the commit updates the earlier dirty-tree uncertainty but does not authorize destructive cleanup.

### 8. CML is not salient to the objective comparison

Locator:

- `L2330 · 2026-07-29T22:58:53.020Z · msg_019fb01a-2bdc-7c91-a5e4-fb3b36b8e4d6`

Target repaired: allowing CML/controller details to dominate the rolling-objective experiment.

Carter's correction: “CML isn't salient here, does it?”

Implementation consequence: disable or hold CML constant for the causal-versus-rolling semantic/performance trial; do not let it confound attribution.

Supersession: CML matters in later full-training architecture work, not this isolated load.

### 9. Literal rolling reveal→predict→append semantics

Locators:

- `L2251 · 2026-07-29T22:55:56.149Z · msg_019fb017-78f5-76b3-923b-1d8fe2aa1b0d`
- `L2240 · 2026-07-29T22:53:44.761Z · msg_019fb015-77b9-7d73-b1eb-e473c9d693e2`
- `L2224 · 2026-07-29T22:52:41.657Z · msg_019fb014-8139-7430-8fb7-0bcf21dbeab7`
- `L2216 · 2026-07-29T22:52:12.203Z · msg_019fb014-0e2a-7a33-89ba-10cd97911bf4`
- `L2208 · 2026-07-29T22:51:08.271Z · msg_019fb013-146f-7e90-a772-0faf46bb6479`
- `L2185 · 2026-07-29T22:50:36.666Z · msg_019fb012-98fa-7032-87e1-dc6036af445e`
- `L2156 · 2026-07-29T22:49:29.867Z · msg_019fb011-940a-7fa2-be32-eceb3ddf21d5`
- `L2121 · 2026-07-29T22:48:02.554Z · msg_019fb010-3efa-7631-ab42-49e8895bfe73`

Target repaired: the agent proposed full-window all-position teacher forcing with causal masking after detecting leakage, thereby changing Carter's requested training process.

Carter's correction: do not reveal the future until after prediction. At step `i`, load only `1..i`, predict `i+1`, insert the answer, then repeat. Try this objective even though parallel causal teacher forcing is a clever batching alternative.

Implementation consequence: rolling mode uses dense bidirectional attention only over the physically revealed prefix and final-state next-token loss at every prefix. Normalize the optimizer update over the intended `B×T` objectives. Contribution weighting was questioned as irrelevant for this isolated load and should not silently alter it.

Supersession: the later mode split preserves both rolling and one-pass causal teacher forcing; causal is not allowed to erase rolling semantics.

### 10. Training research and benchmarks must exercise actual optimizer flow

Locators:

- `L1901 · 2026-07-29T22:39:37.208Z · msg_019fb008-88f8-7f31-8125-e23caf2c6caf`
- `L1857 · 2026-07-29T22:35:52.807Z · msg_019fb005-1c67-7720-8ab6-90c32f7b368f`
- `L1832 · 2026-07-29T22:33:03.869Z · msg_019fb002-887d-7321-bf99-af7e3a79fe37`
- `L1806 · 2026-07-29T22:32:21.334Z · msg_019fb001-e256-7622-9419-f8b34142a742`

Target repaired: measuring forward/backward calls or kernel passes and presenting them as training; treating log extraction as the final delegated goal.

Carter's correction: run actual training, 100 full passes in both schedules with loss, using the real training-pass flow. The delegated goal is research into good trainer practice and architecture; log extraction is context transport.

Implementation consequence: compare corpus sampler → objective accumulation → regularization/controller state → optimizer update → validation/checkpoint flow. Pair seeds/data order; report loss versus seen objective tokens and wall time. Research recommendations must bind to this actual code path.

Supersession: microbenchmarks remain leaf evidence only.

### 11. Prime selection must be measured, not packing-scored alone

Locators:

- `L1781 · 2026-07-29T22:28:36.134Z · msg_019faffe-72a6-77e3-b7d7-e68ebeb46e39`
- `L1607 · 2026-07-29T21:51:33.805Z · msg_019fafdc-89ad-74f3-920e-ed3b93255018`

Target repaired: retaining small primes 7/13 and later selecting replacements solely from a packing formula.

Carter's correction: drop 7 and 13, add two others, and measure the candidates.

Implementation consequence: scan packing to generate candidates, but promote only after measured primal/reverse and end-to-end training comparisons. Prime cycle is checkpoint/model identity.

Supersession: proposed cycles such as `[29,37,53,71,89]` or `[29,47,59,79,89]` are candidates until the full measurement gate passes.

### 12. Hardware accounting must distinguish SMT, cores, caches, and bus width

Locators:

- `L1589 · 2026-07-29T21:23:56.709Z · msg_019fafc3-40a5-77b0-b2e2-9d7da628e009`
- `L1551 · 2026-07-29T21:17:50.797Z · msg_019fafbd-ab4d-7180-8915-0bc220f6385d`
- `L1434 · 2026-07-29T21:09:00.421Z · msg_019fafb5-9385-7860-b3e4-ac166680b966`
- `L1399 · 2026-07-29T21:06:44.583Z · msg_019fafb3-80e7-7073-b370-a1113085e1fc`

Target repaired: conflating logical CPUs with physical cores and interpreting throughput without cache/I/O context.

Carter's correction: 30 workers in the SMT case, not 32; compute I/O per core or SMT; compare cache behavior; include bus width.

Implementation consequence: report worker count, topology evidence, useful/physical bytes, cache level, and bandwidth denominator. Measure 16 physical-worker and 30 logical-worker schedules separately; do not call 30 workers “30 cores.”

Supersession: WSL guest CPU numbering is insufficient proof of host topology; topology claims require native affinity/counters or cautious labeling.

### 13. Measurements require a legible table and defined emphasis

Locators:

- `L1541 · 2026-07-29T21:14:16.852Z · msg_019fafba-6794-7ed2-b43a-4bd9b164241b`
- `L1531 · 2026-07-29T21:13:51.061Z · msg_019fafba-02d5-77b1-839f-38b4b1972833`

Target repaired: prose-first benchmark claims and unexplained bold cells.

Carter's correction: provide the table; explain what bold means.

Implementation consequence: every bake-off table names backend/representation/tile, unit, sample protocol, objective direction, and confidence. Bold means a stated criterion such as lowest observed median, not statistical proof.

### 14. Microkernel bake-off precedes orchestration conclusions

Locator:

- `L1468 · 2026-07-29T21:10:39.256Z · msg_019fafb7-1597-7183-9251-856ade61a9e1`

Target repaired: interpreting whole-attention timings before isolating leaf arithmetic.

Carter's correction: “micro kernel bake off first perf.”

Implementation consequence: compare QK and PV leaves separately across MR6×16, MR8×8, and BLIS with warmup/batching/assembly inspection, then measure softmax/orchestration/reverse/end-to-end.

### 15. Preallocated primal/reverse layout, implemented and measured

Locators:

- `L1319 · 2026-07-29T20:56:51.883Z · msg_019fafaa-75ab-7853-96a8-49edf20856ab`
- `L1307 · 2026-07-29T20:55:31.689Z · msg_019fafa9-3c69-7cc2-983b-cf607b24f3fc`
- `L1281 · 2026-07-29T20:54:42.872Z · msg_019fafa8-7db8-7a20-9b79-b1c119048656`
- `L1196 · 2026-07-29T20:51:52.807Z · msg_019fafa5-e567-7c01-bb78-77db1d1bc312`

Target repaired: designing an 8×8 forward sibling without a measured reverse path and tolerating hot-path allocation/repacking.

Carter's correction: the 8×8 must be written to be measured; use AMD/Intel optimization guidance; determine whether reverse needs the dual layout and a reverse tile kernel; preallocate buffers.

Implementation consequence: implement forward and reverse as a paired typed program; retain forward tape/native layouts; preallocate padded probability/adjoint/worker scratch; benchmark generated code and both directions.

Supersession: unimplemented architectural prose earns no benchmark claim.

### 16. Kernel nomenclature must identify ownership and backend

Locators:

- `L1186 · 2026-07-29T20:50:44.922Z · msg_019fafa4-dc3a-7550-a4ad-cc6d4e12d437`
- `L1147 · 2026-07-29T20:48:09.752Z · msg_019fafa2-7e18-73a0-bb4e-c3f695949c2d`
- `L1137 · 2026-07-29T20:46:57.723Z · msg_019fafa1-64bb-7b31-83b5-c7bfc6cf405d`

Target repaired: ambiguous labels such as “static,” “inline,” and similarly named `_tiles`/`_run` functions obscured whether numbers were custom or BLIS.

Carter's correction: identify which kernel is ours and distinguish static/custom from BLIS; provide a legible table.

Implementation consequence: names and telemetry encode backend, representation, and register tile, e.g. custom nested AVX versus BLIS SGEMM versus row fallback.

### 17. Inspect and square the existing literal static tile kernel

Locators:

- `L1115 · 2026-07-29T20:46:21.922Z · msg_019fafa0-d8e2-77e1-a5fc-e379ee9a7c67`
- `L1060 · 2026-07-29T20:44:13.249Z · msg_019faf9e-e240-79e2-9a9c-a9ad6bb5983d`
- `L948 · 2026-07-29T20:37:27.856Z · msg_019faf98-b2b0-7d71-8e82-61a37e19f213`
- `L916 · 2026-07-29T20:36:47.660Z · msg_019faf98-15ac-7643-b009-81b61521254a`

Target repaired: benchmarking generic row/SGEMM paths while overlooking the repository's AVX/static tile leaf and omitting corpus/order/baseline provenance.

Carter's correction: there must be an AVX loop; a literal tile kernel already exists in static attention; try a better square sibling; compare against naive BLIS and disclose corpus/order.

Implementation consequence: inventory existing static leaves before designing new ones; benchmark custom tile, row AVX, and BLIS on identical data across all prime widths; separate compute-only from packing/orchestration.

### 18. Layouts nest; padding is representation, not exceptional indexing

Locators:

- `L568 · 2026-07-29T20:17:12.945Z · msg_019faf86-28f0-74f2-98d7-8202901be98e`
- `L552 · 2026-07-29T20:16:14.374Z · msg_019faf85-4426-7fc3-a5ab-f8270ef0e5e4`
- `L443 · 2026-07-29T20:09:06.084Z · msg_019faf7e-bb24-7362-9305-fbed051ebd52`

Target repaired: flat index arithmetic and runtime block species that ignored the repository's static dense layout machinery.

Carter's correction: layouts can nest; inspect static dense code; padded storage fills tile size; ground the API in Lean/Haskell structure because “indexing is a lie.”

Implementation consequence: model logical prime blocks nested over physical machine tiles, with padding/tails represented by layout evidence and typed capabilities. Keep raw indexing inside verified leaf interpreters.

### 19. Power-user performance Haskell surface

Locator:

- `L399 · 2026-07-29T20:06:48.054Z · msg_019faf7c-9ff6-7f42-9dac-c43b8b0dda38`

Target repaired: ordinary Rust ownership/indexing vocabulary dominating the architecture.

Carter's correction: write it as “power user perf Haskell.”

Implementation consequence: expose prime witnesses, layouts, programs, duals, and parallel application algebraically; confine Rust ownership/unsafe mechanics beneath that interface.

### 20. Partition ownership removes synchronization, not `Arc`

Locators:

- `L383 · 2026-07-29T20:06:04.592Z · msg_019faf7b-f630-7101-87d6-0d868f17e073`
- `L375 · 2026-07-29T20:05:46.216Z · msg_019faf7b-ae59-70c3-8f29-c2fd9b690aeb`
- `L358 · 2026-07-29T20:04:58.779Z · msg_019faf7a-f51b-7732-bd4b-fb7e7adb1c29`

Target repaired: introducing thread-safety machinery for disjoint partitions, then incorrectly dropping `Arc` along with locks.

Carter's correction: no thread safety is needed because work is fully partitioned; ask why `Arc` was dropped.

Implementation consequence: immutable backing may remain shared through `Arc`; workers receive exclusive disjoint output/adjoint regions; avoid mutexes/atomics. Shared parameter-gradient accumulation is a deterministic reduction after local work.

Supersession: “no locks” does not imply “no shared immutable ownership.”

### 21. Dense blocks must not pay rematerialization tax

Locators:

- `L271 · 2026-07-29T20:01:40.457Z · msg_019faf77-ee69-7190-81bd-60b4cf617667`
- `L237 · 2026-07-29T20:00:22.926Z · msg_019faf76-bf8e-7c43-92d9-2e691c97d415`
- `L217 · 2026-07-29T19:59:39.253Z · msg_019faf76-14f5-79d0-96ec-eb41de4b9997`

Target repaired: inventing a batching abstraction and repeatedly packing/materializing Q/K/V for local attention.

Carter's correction: batching is parallel application; dense storage should incur no rematerialization tax; use const/static parameter-type machinery for layer prime codes.

Implementation consequence: projections/retained tape/backward consume native dense views; precompile the closed prime cycle into monomorphized layer programs; allocate only reusable scratch and necessary AD state.

### 22. Prime 89 is one cycle member, not the architecture

Locator:

- `L191 · 2026-07-29T19:58:57.086Z · msg_019faf75-703e-77c1-9a23-82e90633f818`

Target repaired: overanchoring performance and threading discussion on P89.

Carter's correction: stop overcharging/overfocusing on 89.

Implementation consequence: report every cycle member, tail behavior, and depth-weighted totals; P89 may be worst-case evidence but not the model identity.

### 23. “Threads” meant parallel layer calculations

Locator:

- `L163 · 2026-07-29T19:58:20.641Z · msg_019faf74-e1e1-72c2-84a3-bda1ad8bf142`

Target repaired: interpreting Carter's permission to use threads primarily as Codex subagent delegation.

Carter's correction: “I meant in the layer calcs.”

Implementation consequence: prioritize host execution parallelism over `(block,page,head)` work; subagents are only auxiliary research/review.

### 24. Governing goal and scale

Locators:

- `L120 · 2026-07-29T19:55:54.494Z · msg_019faf72-a6fe-78d0-9d79-046a88deca36`
- `L109 · 2026-07-29T19:55:23.418Z · msg_019faf72-2d9a-7f60-845e-a0d58f36dd5f`

Target repaired: log aggregation becoming the endpoint.

Carter's correction: the real goal is a deep local dense prime-block model that is fast and correct; it should fly at 1K+ tokens.

Implementation consequence: every design, benchmark, and handoff must serve verified correctness and end-to-end 1,024+-token performance.

### 25. Review logs newest-first

Locator:

- `L97 · 2026-07-29T19:54:33.288Z · msg_019faf71-69c8-7d23-b2c7-99688f6c4b79`

Target repaired: reading hundreds of historical remarks only in source order.

Carter's correction: reverse order may be better.

Implementation consequence: extract newest-first so later corrections and supersessions frame earlier claims, while retaining timestamps/source ordering for audit.

## Adjacent human-owned session provenance

The primary source explicitly selected/read these three prior human-owned VS Code sessions:

1. `C:\Users\carte\.codex\sessions\2026\07\29\rollout-2026-07-29T13-46-43-019faefc-6367-7220-97cf-6544ed3be4e2.jsonl`
   - Primary-source references: lines 41, 45, 49, 53, 58, 62, 69.
   - Machine recount: 73 `event_msg/user_message` turns, 4,444 characters, UTC range `2026-07-29T17:46:46.194Z`–`2026-07-29T19:50:42.754Z`.
2. `C:\Users\carte\.codex\sessions\2026\07\28\rollout-2026-07-28T07-37-20-019fa883-d6c5-7092-bcc8-942eccf91adc.jsonl`
   - Primary-source references: lines 58, 62, 73.
   - Machine recount: 193 turns, 11,927 characters, UTC range `2026-07-28T11:37:21.597Z`–`2026-07-29T03:57:30.213Z`.
3. `C:\Users\carte\.codex\sessions\2026\07\28\rollout-2026-07-28T07-30-27-019fa87d-8821-7b10-b721-6af449a405bd.jsonl`
   - Primary-source references: lines 58, 62, 77.
   - Machine recount: 56 turns, 3,835 characters, UTC range `2026-07-28T11:30:29.227Z`–`2026-07-28T13:59:50.763Z`.

The 322-turn/20,206-character aggregate is mechanically consistent with those recounts. Their contents were not re-distilled in this artifact; they are indexed for a separate bounded pass.

## Existing extraction and staleness

- Existing script: `scripts\extract_carter_turns_v1_20260729T1453NYC_19b68c154f0a.py`.
- Existing verbatim extract: `handoffs\shallow_disco_shuffle_carter_turns_v1_20260729T1840NYC_4d598359e69f.md`.
- The existing extract covers 59 Carter turns through source line 1901. It is useful provenance but stale relative to this 106-turn session.
- The script correctly extracts a closed interval of `response_item/message role=user` records, but it does not distinguish Carter-authored turns from injected user-role envelopes. Any whole-session use must filter lines 6 and 1212 by source/sort.

## Omissions and confidence

- Omitted: acceptances without corrective content, status questions that did not narrow the contract, credential turns, and injected envelopes.
- Probes are preserved only when they materially repaired or constrained the technical model.
- Confidence in locators/counts: high; two independent full JSON parses agreed and every selected locator resolves to a Carter-authored turn.
- Confidence in interpretation: high for explicit rejection/clarification chains; medium for terse probes such as CML relevance, reverse-layout need, and bus width. Those are marked as probes and must not be laundered into settled facts.
- Implementation consequences are derived requirements, not claims that current code already satisfies them.
