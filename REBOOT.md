# CUDA dense-attention evaluation reboot sheet

Author: Carter Schonwald

Operational artifact, not authority. Verify against code, Git, hardware, and raw
measurements after every restart.

## Exact goal and continuation point

On `carter/wip/cuda`, build a correctness-first evaluation of:

1. Carter causal dense attention versus the exact ggml fused CPU analogue over
   realistic cache-resident, LLC-pressure, and DRAM-pressure model shapes on
   this AVX2 host;
2. the same contract with a manually unrolled, provably non-vectorized scalar
   comparator;
3. a CUDA-native, device-resident feed/layout on the RTX 3060, including FP16
   versus a measured current open-source dense-attention baseline;
4. if both regimes are solid, the contents and admission bar for a
   self-contained C/CUDA evaluation code drop.

Current continuation point: repository/kernel archaeology before benchmark
design or edits.

## Carter corrections

- `push main` was immediately corrected to `disco`: only
  `carter/wip/shallow_disco_shuffle` was pushed.
- Do not conflate dense causal semantics, the ggml wrapper, static-paged CPU
  layout, and a future CUDA-native layout.
- Carter clarified that `static_paged_attention` is the general dense engine.
  The target is its causal-dense arm, not `PrimeAttention8`.

## Verified facts

- Branch `carter/wip/cuda` was created from commit `854930b`.
- Remote disco advanced from `3b022d3` to `854930b`; `main` was untouched.
- Worktree was clean immediately before this file was added.
- Host reports AMD64 Family 25 Model 33, 32 logical CPUs.
- `nvidia-smi` reports RTX 3060 12 GiB; `nvcc` is CUDA 13.3.
- The tracked tree contains no `.cu` or `.cuh` file.
- `benches/reference/llama_ggml_attention.cpp` calls
  `ggml_flash_attn_ext` on the CPU backend with F32 precision.
- `benches/streaming_sink_attention.rs` defines `causal_dense` as
  `{ sinks: 0, window: tokens }` and routes it through
  `static_paged_fused_attention_range_with_workspace`.
- `PrimeAttention8` is a separate prime-block kernel lineage and is not the
  target of this evaluation.

## Agent-reported / not done

- `/root/cpu_attention_map`: read-only CPU identity/harness archaeology; live.
- `/root/cuda_attention_map`: read-only CUDA/layout archaeology; live.
- `/root/sota_drop_research`: primary-source SOTA/drop-contract research; live.
- Exact CPU SKU/cache sizes: not done.
- Carter-kernel identity: static-paged MR6xNR16 causal-dense path, verified.
- Benchmark pressure matrix: not done.
- CUDA smoke launch, correctness, timings, and SOTA comparison: not done.

## Decisions and rejected approaches

- Treat handoffs as leads only. The CUDA handoff's old “nvcc absent” statement
  is already falsified by `nvcc --version`.
- A CUDA arm must own device-native Q/K/V storage and report kernel-only and
  end-to-end timing separately.
- Rejected: claiming CUDA viability from compilation or launch alone.
- Rejected: allowing compiler auto-vectorization to make the scalar arm AVX.
- Rejected: choosing a SOTA winner by reputation instead of measuring valid
  candidates on this GPU.

## Admission gates

Before timings count:

- exact semantic contract and kernel identities are pinned;
- randomized differential correctness passes, including causal boundaries and
  padded/partial shapes;
- benchmark arms receive identical logical inputs and declared precision;
- warmup, synchronization, allocation, packing, transfer, and threading scopes
  are explicit;
- code commit/dirty state, complete command, machine/compiler versions,
  CSPRNG-originated matched seed, raw samples, failures, and exclusions are
  recorded.

Before an external code drop counts: clean rebuild instructions, correctness
oracle/tolerances, fixed manifest, raw machine-readable output, license/source
pins, and no dependency on undocumented Rust-tree state.

## First restart commands

```powershell
git status --short --branch
git diff --check
git diff --stat
nvcc --version
nvidia-smi
cargo test --lib
```
