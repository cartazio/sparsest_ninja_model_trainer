# CUDA-native static attention handoff

Author: Carter Schonwald  
Created: 2026-07-28 08:23:39 America/New_York  
Status: Operational snapshot, not authoritative; verify claims before building on them.

## Goal and decisions

Build a CUDA-native variant of the static-paged attention performance exercise
and compare it with the fastest dense CUDA attention available on the same GPU.

- The CUDA arm owns a distinct, device-resident Q/K/V representation whose
  physical tiles are native to the CUDA kernel. It is not a veneer over the CPU
  tile layout.
- The static attention relation generates compact addressable source/sink tile
  work units; a CUDA kernel consumes them.
- CUDA block, warp, and instruction tile shapes are tuning parameters for the
  target card. Existing CPU tile sizes do not constrain them.
- “RMW” referred to updating addressable tiles derived from the entry/cache
  tiling, not to both graph endpoints being concurrently mutable.
- Dense comparison candidates include cuDNN SDPA and FlashAttention-2; measure
  the valid candidates and use the fastest observed result rather than assuming
  a winner.

## Verified state

- Code anchors:
  - `src/static_paged_qkv.rs:322`: `StaticPagedQkv`.
  - `src/static_paged_attention.rs:1146`: `accumulate_segment`.
  - `src/static_paged_attention.rs:1270`: `query_chunk`.
  - `src/static_paged_attention.rs:1352`:
    `static_paged_fused_attention_range_with_workspace`.
  - `tests/static_paged_attention.rs:79`: chunked-growth correctness and
    zero-allocation compute test.
- No `.cu`, `.cuh`, or `.ptx` files were found, and the Cargo/build inputs have
  no CUDA integration.
- Host GPU: NVIDIA GeForce RTX 3060, 12,288 MiB, compute capability 8.6,
  Windows driver 560.94.
- Ubuntu 26.04 under WSL2 sees the same GPU and
  `/usr/lib/wsl/lib/libcuda.so.1`.
- `nvcc` is absent from both native Windows and WSL. No kernel launch has yet
  been demonstrated.

## Admission gate and next steps

Before performance claims:

1. Install or select a compatible CUDA compiler/toolkit and run a minimal
   device-launch smoke test.
2. Add an isolated CUDA probe with a CUDA-native tiled Q/K/V representation,
   compact source/sink work descriptors, and a device consumer kernel.
3. Differential-test against the existing scalar/static-paged oracle,
   including partial pages, causal masking, sink-plus-window support, and
   chunked append growth.
4. Only then tune CUDA tile geometry and benchmark kernel-only plus end-to-end
   execution against the fastest measured dense CUDA candidate.
