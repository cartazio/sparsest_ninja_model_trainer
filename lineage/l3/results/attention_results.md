# Layout Algebra Streaming Attention — Consolidated Results

Machine: Intel Xeon @2.1GHz base / ~2.8GHz turbo, AVX2, f32.
**Single core — `nproc` = 1.** Every "1 thread" figure below is a hardware
constraint, not a controlled variable. Thread scaling is UNMEASURED and
unmeasurable on this box; it is the largest open question against every
ratio in this document, because ggml FA has mature threading over query
blocks and heads while these kernels have none at all (no rayon, no
std::thread — the query-strip loop is sequential). The strip loop is
embarrassingly parallel in principle (per-strip softmax state is
independent), but K/V band contention across cores is exactly the
cache-hierarchy question §6 measures single-core and cannot answer
multi-core.

All criterion: 20 samples, mean [95% CI], non-overlapping.

AUDIT (this revision): every headline number re-measured in single
invocations. Three errors corrected from the prior revision — see the
caution note in §1. Ratios are durable; absolute times drift ±12% on this
shared box.

## 1. Sparse streaming attention (sink+window)

### Matrix structure

Attention score matrix: n_ctx × n_ctx, causal (lower-triangular), with
streaming/sink sparsity: each query q attends keys [0, 128) ∪ [q-2047, q].
At 16K context this keeps 12.4% of the causal triangle; at 8K, 23%.

Layout expression (the kernel's actual structure):

Pattern: Nest<Csr, Dense::row([16, 6])> — a CSR over the rectangular tile
grid (ceil(n_ctx/6) query strips × n_ctx/16 key tiles), with a row-major
16×6 score tile as the inner layout. The CSR encodes which (query_strip,
key_tile) pairs are live under the sink+window+causal predicate. Non-live
tiles never exist in the address space.

Operands (per-operand orientation, the 2×2 finding):
- Q: QSliver — A-format, Dense::column([64, 6]), 6 query rows packed
  contiguously per depth step. One sliver per query strip.
- K: KSlab — B-format, Dense::column([64, 16]), 16 keys packed contiguously
  per depth step. One slab per key tile.
- V: VSlab — row-major, Dense::row([64, 16]), 16 keys × 64 depth.
  The OTHER orientation from K — per-operand asymmetry as types.
- Output: Array<Dense::row([64, n_ctx]), f32>, row-major [d_head, n_ctx].

Stores: K and V in Array<PagedRow<Dense::row([1, 4])>, KSlab/VSlab> — paged
tile stores, 4 tiles per page, uniform pages (O(1) chunk lookup).

Microkernel: BLIS 6×16 shape. Per d step: 2 B-format loads (16 keys) +
6 A-format broadcasts (6 queries) + 12 FMA. FMA-bound (12 FMA / 8 loads at
2/cyc each = 6 cyc FMA vs 4 cyc load). PV pass is the same microkernel with
P as the broadcast operand and V as the streamed operand.

Traversal: CSR walked via seek_ge_from + next_addr + to_index. No row_ptr or
col_idx access in the kernel. Tile coordinates from to_index index directly
into the flat tile stores.

Parameters: d_head=64, n_sink=128, n_window=2048, causal, MR=6, NR=16.
Score tile: 6 queries × 16 keys = 96 elements. Online softmax: per query
row, (max, sumexp, acc[64]) state across tiles.

### Numbers (criterion)

| ctx | tiles (live/total) | density | ggml FA | composed kernel | vs FA |
|-----|---:|---:|----:|----:|----:|
| 8K  | 242K / 1.05M | 23.0% | 166.4 [165.7, 167.1] ms | 67.0 [66.5, 67.5] ms | 2.48× |
| 16K | 522K / 4.19M | 12.4% | 493.7 [489.9, 499.0] ms | 142.9 [141.6, 144.6] ms | 3.45× |

Both rows are single criterion invocations (FA and composed arms measured
back to back). Scaling per ctx doubling: FA 2.97×, composed 2.13×.

CAUTION ON ABSOLUTES: this is a shared cloud box. Re-running the same arms
across sessions moves absolute times by up to ±12%, and one earlier run
recorded FA at 16K as 991 ms — a 2× outlier that inflated a published ratio
to 5.50× before this audit. Ratios within a single invocation are the
durable quantity; absolute milliseconds are not.

## 2. Causal-dense attention

### Matrix structure

Full lower triangle: every (q, k) with k ≤ q is live. No sparsity. Both
kernels compute the identical work — this isolates inner-kernel quality.

Layout expression: same Nest<Csr, Dense::row([16, 6])> but the CSR is the
full causal triangle at tile level (every tile whose last key ≤ first query,
plus diagonal boundary tiles). Same operand layouts, microkernels, traversal.

Parameters: d_head=64, n_sink=n_ctx, n_window=n_ctx (= full causal).

### Numbers (criterion)

| ctx | ggml FA | v2 | v5 | v5 vs FA |
|-----|----:|----:|----:|----:|
| 8K  | 280.8 [278.2, 283.3] ms | 240.3 [237.8, 242.5] ms | 201.7 [197.6, 205.7] ms | 1.39× |
| 16K | 1157.0 [1130, 1183] ms | 998.2 [982.8, 1014] ms | 957.3 [942.6, 971.7] ms | 1.21× |

Single invocations per size. Ratios stable across sessions (1.21-1.39×);
absolutes drift ±12%.

## 3. Composed kernel overhead

v5 hand-rolled: raw row_ptr/col_idx array access, pack_q/pack_k flat
buffers, pointer arithmetic for tile access, output via bare &mut [f32].

Composed (layout-driven): Nest<Csr, Dense::row> walked via Layout trait
methods. K/V from Array<PagedRow, KSlab/VSlab> indexed by tile coordinate
from to_index. Output via Array::ordinal + vectorized SIMD write. No address
field access, no row_ptr/col_idx, no address_as_usize in the hot path.

Three interleaved quick-pass runs, 8K+16K: -0.7%, -0.2%/+0.0%, -1.6%/-1.8%.
Zero measurable overhead from using the layout algebra.

## 4. Per-operand orientation (the 2×2)

### Matrix structure

Same sparse streaming pattern as §1 at 16K. Same microkernels across all
arms. ONLY the tile-interior storage orientation of one operand changes per
arm. K or V independently set to Row or Column for the tile interior. The
softmax fold is held identical (scalar exp) to isolate the orientation effect.

K Row⊗Tile(Row) = untransposed: dot-product form, horizontal sums per score
element. K Row⊗Tile(Col) = kT slabs: broadcast-FMA GEMM form, no hsums.
V Row⊗Tile(Row) = natural: p-broadcast, v-row streamed.
V Row⊗Tile(Col) = vT slabs: dot-product form returns, hsum per output element.

### Numbers (criterion, 16K)

| K orient | V orient | ms [CI] | vs best |
|----------|----------|--------:|--------:|
| Col | Row | 411.3 [402, 423] | 1.00× |
| Row | Row | 453.3 [450, 457] | 1.10× |
| Col | Col | 670.6 [640, 709] | 1.63× |
| Row | Col | 685.7 [680, 693] | 1.67× |

## 5. Nesting-orientation zoo

### Matrix structure

4096×4096 f32 matrix (64 MB, > L2 < L3). Not attention — pure layout
traversal. Matrix packed into each nested layout via Array::from_index_fn
(logical [x, y] → value), then traversed in row-logical order (x varies
fastest) and col-logical order (y varies fastest) through to_address →
address_as_usize. Nesting depths 1-4 with per-axis extents 4096/512/64/8.

asym = worst-direction / best-direction sweep time. Measures the cost of
traversing one orientation in the other's preferred order.

### Numbers

| depth | nest | rowS ms | colS ms | asym |
|-------|------|--------:|--------:|-----:|
| 1 | R | 29.6 | 160.4 | 5.41 |
| 1 | C | 147.7 | 29.3 | 5.05 |
| 2 | RR | 36.8 | 52.2 | 1.42 |
| 2 | RC | 45.6 | 38.4 | 1.19 |
| 2 | CR | 38.4 | 55.2 | 1.44 |
| 2 | CC | 48.1 | 38.6 | 1.24 |
| 3 | RRR | 171.2 | 205.5 | 1.20 |
| 3 | RRC | 197.4 | 175.3 | 1.13 |
| 3 | RCR | 170.6 | 191.4 | 1.12 |
| 3 | RCC | 194.8 | 173.1 | 1.13 |
| 3 | CRR | 166.6 | 206.4 | 1.24 |
| 3 | CRC | 195.4 | 175.6 | 1.11 |
| 3 | CCR | 172.9 | 196.7 | 1.14 |
| 3 | CCC | 198.0 | 167.8 | 1.18 |
| 4 | RRRR | 52.1 | 61.7 | 1.19 |
| 4 | RCRC | 53.0 | 56.9 | 1.07 |
| 4 | CRCR | 56.0 | 50.7 | 1.10 |
| 4 | CCCC | 66.6 | 55.4 | 1.20 |

## 6. Cache hierarchy tiling

### Matrix structure

Same sparse streaming pattern, 32K context. Window varied (2048 vs 8192) to
control K+V band size relative to L2 (2 MB). The kernel visits K/V tiles in
a band around the diagonal; wider window = bigger band.

v2 = register tile only. v3 = register + L1 panel (P1=15 query tiles per
panel, derived from L1d=48KB via derive_tiling reading sysfs). v4 = register
+ L1 panel + L2 K-bands (W2=376 tile-width, from L2=2MB). All outputs
bitwise-identical to v2.

### Numbers (interleaved, 32K)

| window | K+V band | v2 | v3 (reg+L1) | v4 (reg+L1+L2) |
|--------|----------|----:|----:|----:|
| 2048 | 1 MB (fits L2) | 457.5 | 471.2 (0.97×) | 449.5 (1.02×) |
| 8192 | 4 MB (> L2) | 1679.0 | 1573.9 (1.07×) | 1548.6 (1.08×) |

## 7. Kernel progression

| kernel | GF/s | layout change |
|--------|-----:|---------------|
| v1 (8×8 scalar) | 6.4 | Row⊗Tile(Row) K and V |
| v2 (8×8, K col-packed) | 42 | K → Row⊗Tile(Col); score becomes GEMM-form |
| v5 (6×16 BLIS, Q+K packed) | 52-54 | Tile₈ₓ₈ → Tile₆ₓ₁₆; Q → A-format slivers |
| v5 + fold pairs | 57-60 | ILP in softmax fold (not a layout change) |

## 8. Phase profile (rdtsc, v5, 16K)

344K full tiles + 6.5K boundary tiles. Turbo ~2.8GHz inferred from isolated
score kernel exceeding 32 flops/refcyc (the AVX2 FMA ceiling at base clock).

| phase | share | cyc/tile in-situ | isolated ceiling | memory penalty |
|-------|------:|-----------------:|-----------------:|---------------:|
| score GEMM | 30.1% | 326 | 287 (at FMA peak) | +14% |
| softmax fold | 23.1% | 251 | 217 (fixed/tile) | +16% |
| PV GEMM | 35.2% | 382 | 325 (88% peak) | +18% |
| other | 11.7% | — | — | — |

Budget: 1085 refcyc/tile for 24576 flops = 47.6 GF/s. Matches measured.
Asymptote ~70 GF/s at d_head=64 (fold is the irreducible floor).

## 9. Crate changes (numerical-layout)

- Nest::address_as_usize: ordinal = outer_ord × inner_manifest + inner_ord
- Nest::address_pop_count: closed-form outer-split, O(depth) for dense
  compositions (replaced O(n) next_addr walk)
- Rectangular tile assert_core_laws: Nest<Dense::row([2,3]), Dense::row([16,6])>
- tile_full window-bound fix (was q_min, now q_max; unreachable at TILE=8/
  window=2048 by alignment, fired at MR=6)
- Array<L, T, R>: layout + buffer with element, block, and address access
- Fibered trait: base/fiber_at/fiber_offset/outer_addresses; impl Nest + Paged
- PagedRow/PagedCol: O(1) find_chunk for uniform outermost extent (detected
  at construction)
- PagedRowTile/PagedColTile: O(1) address_as_usize via multiply
- Csr: O(1) next_addr/prev_addr using row in address (was O(log n)
  row_for_offset binary search — violated spec's O(1) amortized)
- 38 tests green
