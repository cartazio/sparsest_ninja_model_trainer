# Clanker hygiene

Author: Carter Schonwald

This is the operational map for humans and automated agents working on
NightRoad. The code is for Carter. Compilation is necessary; formatting is a
changeset operation, not ambient cleanup. Preserve logical changeset boundaries.

## Agent authorization gate

Before doing substantive work in this repository, an automated agent must:

1. Read this file completely.
2. Load and apply the environment-provided critical-reading discipline.

If the critical-reading discipline cannot be loaded in the current environment,
the agent is not authorized to work on this repository. It must stop without
analyzing or modifying repository state and report the missing capability to
Carter.

A summary, handoff, excerpt, or prior familiarity is not a substitute for
reading this file and loading critical reading.

## Non-negotiable rules

1. Read before changing. Do not infer a subsystem from filenames or one call
   site.
2. Inspect `git status`, staged state, and relevant diffs before any mutation.
3. Existing dirty changes are evidence. Never overwrite, reformat, stage, or
   commit them merely because they are nearby.
4. A formatter may touch the one coherent changeset currently being authored.
   It must not cross into another pending changeset.
5. Repository-wide formatting is allowed only from a green committed tree and
   must be its own isolated changeset. If the dirty tree contains more than one
   logical changeset, do not format it.
6. Stage semantic changes by exact path or hunk. Inspect `git diff --cached`
   and test the staged snapshot, not only the dirty working tree.
7. Checkpoint coherent work promptly. One commit should state one fact.
8. Never invent experimental seeds. Newly selected seeds come from a system
   entropy CSPRNG and are recorded in full. Reusing a recorded seed across
   matched A/B arms or exact replay is valid and desirable.
9. Never print, copy, commit, or persist credentials from the environment.
10. Generated measurements are not source code. Preserve their provenance,
    hashes, command line, machine, and code state.

## Reboot protocol for big models with small working context

Long tasks need an external cognitive state sheet. A conversation summary is
not enough: it tends to preserve nouns while dropping rejected branches,
decision evidence, exact blockers, and which agent is already doing what.

Maintain a short `REBOOT.md` or equivalently obvious task-local sheet containing:

- the exact goal and current continuation point;
- Carter's hard corrections in project vocabulary;
- decisions and the evidence that selected them;
- rejected approaches that must not silently return;
- facts labeled `verified`, `agent-reported`, or `not done`;
- live subagent jobs, write scopes, and blockers;
- clarifying source/code/artifact paths;
- the exact admission gate before tests, timings, or publication count;
- the first commands to run after restart.

Keep general operating rules here and task-specific state in the reboot sheet.
Treat the sheet as an operational artifact, not authority: after restart,
reload Carter's preferences and skills, read the sheet, inspect live agents,
then verify the current code and diff before acting.

Subagents are persistent working threads, not disposable prompt calls. Give
them disjoint write scopes, preserve their ownership across compaction, and do
not restart their work in the root context. Root coordinates and independently
checks their code. A green test does not prove that the requested architecture
or measured fast path was implemented.

## The rustfmt foot-gun

On 2026-07-21 an agent ran `cargo fmt --all` while the repository contained
several uncommitted changesets. It rewrote thousands of lines and obscured the
changeset boundaries. The semantic changes were recovered by comparing
the worktree against rustfmt-formatted HEAD copies, staging semantic patches,
and restoring proven formatting-only residue.

The safe alternatives are:

```sh
# Inspect one new file without rewriting the repository.
rustfmt --check src/new_file.rs

# Run the narrow test that establishes the edited contract.
cargo test --lib module::tests::specific_law

# Inspect exactly what would be committed.
git diff --cached --check
git diff --cached
```

Do not treat a formatting tool as harmless or read-only. A formatter is safe
only when its complete mutation set belongs to one known changeset.

## Current code map

The source namespace is historically flat. These are conceptual groupings, not
permission to move files in a semantic commit.

### Entrypoints and orchestration

- `src/main.rs`: primary `sparse_cml` executable, argument decoding, legacy MLP
  path, transformer dispatch, allocator selection, and experiment orchestration.
- `src/lib.rs`: small reusable library surface. A module listed here is compiled
  in the library crate; modules listed in `main.rs` are separately compiled in
  the binary crate.
- `src/bin/`: isolated experiment executables. Prefer this for a probe that does
  not need to complicate the primary CLI.
- `build.rs`: build metadata. Build scripts execute during Cargo builds; changes
  have repository-wide effects.

### Model and differentiation

- `src/transformer.rs`: transformer architecture, forward/reverse execution,
  attention, training loop, CLI experiment surface, checkpoint plumbing, and G8
  integration. This is a large high-coupling file; never whole-file stage it
  when another edit is present.
- `src/layer.rs`: sparse-plus-low-rank linear layer composition.
- `src/lowrank.rs`: low-rank parameters, forward/backward, optimizer state.
- `src/autodiff.rs`: small exact reverse graph used as a gradient oracle. It is
  not the main training engine.
- `src/bidi_tree.rs`: work-in-progress bidirectional interval-state revision
  probe: immutable leaves, upward sibling interaction, and downward revision.

### Sparse topology and science

- `src/sparse.rs`: mutable CSR values and optimizer state, generation lifecycle,
  collection, pruning/regrowth, ranking, contribution rings, and G1--G8 laws.
  This is another high-coupling file; collection semantics and array alignment
  must be tested together.
- `src/electrical.rs`: functional-graph electrical shadow, Laplacian solves,
  preconditioners, current paths, resistance sketches, and bridge/leverage
  selection.
- `src/budget.rs`: exact ambient/live budget apportionment and Gemma 4 ledger.
- `src/control.rs`: density/ratio feedback controller.
- `src/ctl.rs`: runtime control socket and trace handling.

### Layouts and kernels

- `crates/numerical-layout/`: zero-dependency compositional layout algebra.
  Logical indices, representation-owned addresses, blocking, storage, and
  residency are separate concerns.
- `src/layout.rs`: compatibility re-exports from `numerical-layout` for older
  trainer call sites.
- `src/tiled.rs`: block-CSR tile payloads and scalar/NEON forward and backward
  kernels.
- `src/sme2.rs`: Apple SME2 FP32 kernel probes and scalar equivalence tests.

Tiles consist of tiles. Structural slicing of a blocked rectilinear layout is
interpreted over `rectilinearShape == blockExtent` and selects whole tiles.
There are no unaligned tile fragments or cleanup trailers in that operation.
Cutting inside a tile is a distinct copy/reformat operation.

Prime logical sizes are valid experimental cases. Physical kernels may operate
on complete padded tiles while logical coordinates and masks retain the prime
extent; do not confuse physical padding with scalar semantic trailers.

### Tensor workspace debt

The transformer now stores rectilinear activations and adjoints as one flat
buffer plus a `numerical-layout` layout value. Returning to `Vec<Vec<f32>>` is
not an optimization option: separately owned rows erase affine stride and
blocking guarantees.

The current `TokenMatrix` and `FeaturePanel` objects are an execution bridge,
not the final storage API. Full-tensor operators must write through caller-owned
views; returning an owned row vector recreates allocation and copy churn at the
operator boundary. The intended factoring is a generic storage-plus-layout
tensor with immutable read, unique write, and additive join capabilities.

Allocation profiling on 2026-07-21 reduced a matched T=257 expander update from
247,381 allocation calls to 1,265, while requested bytes changed from 1.006 GB
to 0.997 GB. Steady-state time nevertheless regressed by roughly 25 percent
because the large buffers are still allocated and released each example.
Repayment is a layout-aware bump workspace: a forward-tape arena whose handles
survive through reverse, plus a shorter-lived reverse scratch arena reset at
layer/VJP boundaries. Do not paper over this with nested vectors or implicit
global buffer caches.

### Persistence, randomness, and hashing

- `src/ckpt.rs`: checkpoint schema, kind tags, and primitive serialization.
- `src/sampling/`: distribution combinators, typed streams, and the public
  sampling API.
- `src/sampling/rng/`: deterministic PRNG engines used after an experiment seed
  has been chosen. A PRNG does not justify choosing literal or sequential
  experimental seeds.
- `src/keccak.rs`: local Keccak implementation and reference tests.

Checkpoint changes must preserve schema/version reasoning, optimizer arrays,
RNG state, sparse topology, and controller state together. Loading a checkpoint
is not merely loading weights.

### Profiling and scientific instruments

- `src/perf.rs`: performance counters and region reporting. Hardware counter
  failure must remain `NA`; never relabel timers as hardware events.
- `src/alloc_profile.rs`: allocation instrumentation and optional global
  allocator.
- `src/attention_probe.rs`: exact attention-row compressibility metrics.
- `scripts/capture_tracy_profile.sh`: Tracy capture workflow.
- `scripts/mlx_tensor_exchange.py`: PEP 723 MLX inspection and exact selected-
  tensor export from MLX-readable GGUF/SafeTensors into verified SafeTensors.
  Quantized GGUF encodings unsupported by MLX remain unsupported here. Keep
  tensor exchange independent of Rust checkpoint semantics.

The Cargo features `tracy` and `alloc-profile` both install a global allocator
and are intentionally mutually exclusive.

### Corpora, experiment scripts, and reports

- `corpora/`: declarative corpus manifests.
- `scripts/build_corpus.py`: corpus construction and source provenance.
- `scripts/run_*_suite.sh`: controlled experiment schedules.
- `scripts/analyze_*`: postprocessing and comparisons.
- `data/`: large local corpus artifacts; normally ignored and not source.
- `notes/`: stamped measurements and handoffs.
- `docs/`: architecture, lineage, scientific reports, and maps.

### Corpus catalog portability debt

The live dashboard currently resolves human book titles and authors for the
PulpSF corpus by reopening the local source ZIP named in the corpus ledger and
joining its `pulp_meta.json` records to `pgNNN.txt` members. This is acceptable
for Carter's local runs, and much better than presenting storage filenames as
document names, but it is deliberately a debt instrument rather than a portable
artifact contract.

Repayment: corpus construction must emit a self-contained catalog sidecar keyed
by `document_id`, carrying at least title, primary author, stable upstream ID,
and source label. Run bundles and dashboards should consume that sidecar and
must not require the original iCloud/archive path. Until then, missing local
metadata must degrade visibly to a provenance ID; it must never fabricate a
title from body text or silently imply portability.

## Experimental evidence protocol

Every result intended as evidence should record:

- the exact code commit and whether the worktree was dirty;
- the complete command and all configuration values;
- corpus identity and content hash;
- machine and relevant runtime/compiler versions;
- a full-width CSPRNG-originated seed;
- raw output and timing/resource output;
- the comparison arms and metric definitions;
- failures, excluded runs, and stopping criteria.

For matched comparisons, generate a seed from the system CSPRNG and reuse it
across all arms. Repeat the entire matched block with independently generated
seeds to measure robustness. Never switch between paired and unpaired reporting
according to which makes an arm look better.

### RNG hygiene

The experiment root, stream topology, and leaf generator are distinct objects:

1. Draw one 256-bit experiment root from the operating-system CSPRNG. Record it
   in full. Omitting a seed means a new experiment, not an implicit all-zero
   seed.
2. Derive consumer roots with a versioned cryptographic hash over an
   unambiguous typed preimage such as `(protocol, domain, logical key, root)`.
   Current target domains include parameter initialization, training data,
   dynamics, evaluation, electrical collection, and worker/event identity.
   XOR constants and packed magic integers are not a derivation protocol.
3. Use a statistically strong, fast local engine for hot draws. The current M4
   candidate is L64X128Mix; engine choice remains an empirical parameter until
   end-to-end trainer measurements are recorded.
4. Give optional or control-flow-sensitive consumers independent derived
   streams. Enabling a resistance sketch, ablation, logger, or alternate solver
   must not shift the training-data or collector stream.
5. A matched comparison reuses the root only when this denotes the same logical
   random objects. If arm control flow would consume a shared stream
   differently, isolate typed substreams or materialize the sampled example IDs
   before running the arms.
6. A checkpoint stores the complete engine state plus any distribution-local
   cache such as the Box--Muller spare. Algorithm name and protocol version are
   part of the schema. Incompatible legacy states fail loudly.
7. Sampling an integer below a bound uses rejection or another proven unbiased
   mapping. Do not write `next_u64() % bound` in experiment code.

Follow Orange's separation of concerns: stream topology is composed explicitly;
distribution algorithms ask only for narrow capabilities such as random bits,
an unbiased bounded integer, a unit float, or a Bernoulli draw. In Rust, name
split composition explicitly (`zip_split`, `and_then_split`) or interpret a
sampler syntax tree. Do not disguise split-state behavior as an ordinary lawful
state monad.

Headline metrics need standard reference mechanisms. For the bidirectional
reinterpretation work, the minimum comparison set is:

1. constant/local-only predictor;
2. mean-pooling MLP;
3. small bidirectional recurrent model;
4. dense bidirectional attention;
5. additive interval tree;
6. product plus downward-revision interval tree.

Use the same examples, optimizer budget, and recorded seeds. Report parameter
count, measured wall time, peak memory, and task metrics. Explain scales: for a
balanced `{-1,+1}` target, MSE 1 is the useless zero predictor and MSE 0 is
perfect. Also report sign accuracy so intermediate MSE values are legible.

## Artifact integrity

Archive filenames normally use:

```text
{description}_v{n}_{YYYYMMDDTHHMMSS}NYC_{sha3-prefix}
```

where the suffix is the first 12 hexadecimal digits of SHA3-256 over the exact
file contents. The timestamp is America/New_York. A draft is not final evidence.

Do not silently edit a finalized non-VCS artifact. Create the next draft, diff
it, then publish by atomic rename. Keep source artifacts, derived outputs, and a
bundle containing both when delivering archival work.

Raw `.log` files under `notes/` are currently not covered by the root `/*.log`
ignore rule. Do not accidentally commit them. Either archive them deliberately
with their stamped hashes or add an explicit policy in a separate commit.

## Git and checkpoint procedure

Before work:

```sh
git status --short
git diff --check
git diff --stat
```

Before a commit:

```sh
git diff --cached --check
git diff --cached --stat
git diff --cached
```

When the working tree contains unrelated changes, test a staged snapshot in a
temporary worktree rather than assuming the dirty tree proves the commit:

```sh
git worktree add --detach /tmp/nightroad-staged-check HEAD
git diff --cached --binary | git -C /tmp/nightroad-staged-check apply --index -
cargo test --manifest-path /tmp/nightroad-staged-check/Cargo.toml
git worktree remove --force /tmp/nightroad-staged-check
```

Never use `git reset --hard`, `git checkout --`, broad `git restore`, or a
whole-file stage to escape a mixed diff. First prove which changes are
mechanical and which are semantic.

## Known foot-guns

- Root-level `cargo fmt --all` rewrites the entire codebase; run it only from a
  green committed tree as a deliberate single formatting changeset.
- `cargo test` in a dirty tree does not validate the staged commit.
- `main.rs` and `lib.rs` define different crate roots; adding a module to one
  does not add it to the other.
- The transformer, sparse collector, checkpoint schema, and RNG state are
  coupled even though they live in separate files.
- Optional global allocators conflict.
- macOS does not expose Linux `perf_event_open`; unavailable hardware counters
  are expected, not a reason to use `sudo` or fabricate substitutes.
- Allocation sawteeth can come from the reverse graph and saved intermediates;
  measure before attributing them to attention materialization.
- Full-sequence bidirectional mechanisms must be evaluated with objectives that
  do not reveal held-out targets trivially.
- A successful toy delayed-clue task proves information transport, not an
  advantage over ordinary bidirectional attention.
- A no-product ablation that succeeds on a task means the task did not require
  the product channel.
- Do not expose environment variables while diagnosing shell or path issues.
- `.DS_Store`, build outputs, corpus caches, model files, and profiler captures
  are not source checkpoints.

## Intended namespace cleanup

After all semantic work is checkpointed, perform a movement-only module
refactor toward:

```text
src/model/
src/sparse/
src/kernels/
src/math/
src/sampling/
src/storage/
src/observability/
src/bin/
```

Do not combine this movement with behavior changes. Promote a subsystem into a
separate Cargo crate only when its API and dependency direction are stable.
`crates/numerical-layout` is the current example of a justified crate boundary.
