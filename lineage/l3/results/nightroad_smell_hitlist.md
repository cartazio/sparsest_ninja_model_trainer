# NightRoad smell hit list

Author: Carter Schonwald (via code review 2026-07-23)

## Alloc in hot paths

- `lowrank.rs:72,130,137` — `vec![0.0f32; r]` per call. `r` bounded (4–16), stack array works.
- `transformer.rs:987,1651,1658,1693,1724,1781` — attention `probability`, `score_adjoint`, `value_adjoint`, `key_adjoint`, `dp` allocated per head per step. Candidates for workspace buffers.
- `stable_coord_key` heap alloc — **patched** (first patch).

## Duplicated Adam

Five copy-pasted Adam implementations:
- `sparse.rs:1994` (SparseMat)
- `lowrank.rs:227` (factored into local `fn adam()` — only one that did it right)
- `transformer.rs:221` (Rms)
- `transformer.rs:1998` (Model embeddings)
- `main.rs:406` (MLP embeddings)

`lowrank.rs` already extracted a local `fn adam()`. Lift it to a shared util.

## `transformer.rs` is 4600 lines, `run()` is 1500+

53 `fn` definitions in one file. `run()` starts at line 3095, file ends at 4602. Contains: config parsing, model construction, training loop, G8 electrical collection, reporting, checkpointing. The hygiene doc already flags this.

## G3/G4/G5/G6 policy near-clones

Lines 3251–3311: four `AllocPolicy::Deficit` structs differing in 2–3 fields. `preferred_density`, `kappa`, `tau`, `p`, `beta`, `gamma` are identical across all four. A base + per-arm overrides collapses ~60 lines to ~15 and eliminates a silent-mismatch risk.

## `Rms` as manual trainable component

7 `Rms` instances per block × n_layer blocks. Each has its own `w/g/m/v`, hand-rolled `zero_grad/adam/save/load/scale_grad`. The pattern is identical to `LowRank`'s optimizer state and to the embedding Adam in `Model`. None of these implement `TrainableBranch` — they're structurally the same contract but not behind the trait.

## Phantom doc reference

`AD_AS_DUALITY.md` referenced in `main.rs:3`, `autodiff.rs:5`, `layer/mod.rs:12`, `layer/branch.rs:6`. File does not exist in the tree. `ANF_FRAMEWORK.md:7` references it as `writings/AD_AS_DUALITY.md` — may live outside this repo.

## `ckpt.rs` error handling

`write_cbor_frame`: 7× `.map_err(|error| error.to_string())?` in succession on `write_all`. 18× `.unwrap()` across the scalar read/write helpers (`wf32`, `rf32`, `wsc`, `rsc`). The framed CBOR path has proper error returns; the legacy scalar path panics on any I/O error.

## Clone in backward pass

`transformer.rs:1513` `da = dh.clone()`, `:1596` `dh_in = da.clone()` — full activation clones in the backward pass. May be avoidable with workspace swap or in-place accumulation, depending on alias constraints.

## `CollectionStats::AddAssign` manual field enumeration

43-line manual `+=` per field. **Guard test added** (second patch), but the manual impl remains.

## `new_random` vs `new_structured` RNG stream inconsistency

Both draw iid normals but consume the RNG in different orders (via vs ignoring `order` permutation). Weights are statistically equivalent but streams diverge. **Vestigial `let _ = k` cleaned** (first patch); structural inconsistency remains.

## `transformer.rs` unwrap/panic density

19 `.unwrap()` + 10 `panic!` in non-test production code. Mostly in checkpoint I/O and config parsing — not in the forward/backward hot path. Acceptable for a research binary but worth noting.

## `unsafe` in `dense_kernels.rs`

8 unsafe blocks. All in the workspace allocator (`FloatBuffer` pointer arithmetic) and the Accelerate FFI boundary. Localized and commented. The `FloatBuffer` raw pointer path is the hairiest — lifetime correctness depends on the workspace session discipline.
