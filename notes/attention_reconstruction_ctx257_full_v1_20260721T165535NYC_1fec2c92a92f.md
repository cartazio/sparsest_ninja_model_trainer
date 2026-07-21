# Exact interval-tree reconstruction of context-257 attention

Author: Carter Schonwald

Date: 2026-07-21 America/New_York

Status: random-initialization mechanism probe; not trained-model evidence.

## Question

Does a no-padding interval-tree coordinate system reconstruct actual attention rows and their value-weighted outputs more efficiently than equally budgeted support-selection controls?

This tests the numerical skeleton adjacent to, but not identical with, *Multi-Centered Bidirectional Attention Trees v2*. The reconstruction is a fixed orthogonal scalar basis over one softmax row. Carter's architecture is a learned, vector-valued interval DAG with shifted phases, anchor-centered spines, explicit sibling interactions, and selective downward reinterpretation. The natural composition is to use sparse interval details as coordinates for facts and revision messages inside the learned DAG.

## Probe

- Model: `mini`, `d_model=2048`, 24 layers, 32 query/KV heads, `d_head=64`, `d_ff=4096`.
- Sparse parameter budget: 10,000,019.
- Context: 257 tokens, deliberately prime and trailer-sensitive.
- Rows: final query, every layer and head, 768 rows total.
- State: random initialization from recorded trainer seed 4085104.
- Random-support control root: `bf63cd8c34f1e0ab47b1a324f5afd4be8cf85da8f99047af8f93b85c6b8585bc`, freshly obtained from system entropy and recorded for replay.
- Budgets: 2, 3, 4, 7, 8, 16, 17, 31, 32, 64, 67, 127, 128, 256, 257 retained scalar values. For Haar, the budget includes one DC coefficient.

The exact interval Haar basis recursively splits each real interval into adjacent floor/ceiling children. A length-257 row therefore has exactly one DC plus 256 detail coordinates. It has no virtual leaves, padded tail, or cleanup trailer.

Controls at each budget:

1. largest-magnitude interval Haar details, followed by nonnegative simplex projection;
2. largest softmax probabilities (`top_k`);
3. newest positions (`local`);
4. uniform random support without replacement (`random`).

Measurements:

- probability L1 and relative L2 error;
- relative L2 error of the actual head output `sum_j p_j V_j`;
- relative L2 error of the score gradient for the local scalar objective `normalize(q) dot attention_output`.

The last item is gradient-relevant but is not the downstream language-loss gradient.

## Results

Median V-weighted output relative L2 over 768 rows:

| budget | interval Haar | top-k | local | random |
|---:|---:|---:|---:|---:|
| 2 | 0.0542 | 0.4974 | 0.5070 | 0.5115 |
| 4 | 0.0439 | 0.3737 | 0.4247 | 0.3830 |
| 8 | 0.0361 | 0.2843 | 0.4057 | 0.2781 |
| 16 | 0.0277 | 0.2137 | 0.3678 | 0.1995 |
| 17 | 0.0272 | 0.2073 | 0.3674 | 0.1906 |
| 31 | 0.0208 | 0.1565 | 0.3480 | 0.1392 |
| 32 | 0.0204 | 0.1529 | 0.3454 | 0.1324 |
| 64 | 0.0122 | 0.1007 | 0.3060 | 0.0908 |
| 67 | 0.0117 | 0.0967 | 0.3020 | 0.0877 |
| 127 | 0.0046 | 0.0506 | 0.2463 | 0.0525 |
| 128 | 0.0046 | 0.0501 | 0.2455 | 0.0524 |
| 256 | 0.000002 | 0.000411 | 0.003870 | 0.002123 |
| 257 | 0 | 0 | 0 | 0 |

For budgets 2 through 128, interval Haar had the lowest output error on at least 765 of 768 rows at every budget, and on all 768 rows at budgets 2, 3, 4, 8, 64, 67, 127, and 128. It had the lowest score-gradient error on all 768 rows at every reported budget from 2 through 128.

Median Haar score-gradient relative L2 fell from 0.534 at budget 2 to 0.364 at 16, 0.286 at 32, 0.192 at 64, and 0.086 at 128. These errors remain materially larger than the head-output errors; output reconstruction alone is therefore not a sufficient gradient-preservation test.

The prime/power siblings were monotone with budget but did not reveal a special power-of-two advantage: 16 versus 17, 31 versus 32, and 64 versus 67 behaved as the one-, one-, and three-coordinate budget increments suggest. The earlier padded implementation failed the full-budget check at 257; the exact interval basis repaired that methodological defect.

Runtime was 18.06 seconds wall, 17.50 seconds user, and 0.30 seconds system. Maximum resident set size was 1,458,913,280 bytes. The run reported zero page faults and zero swaps. Emitting all 46,080 reconstruction records added little wall time relative to the 257-token transformer pass.

## Interpretation

This is strong evidence that these random-initialization attention probability fields and their value-weighted outputs have useful multiscale interval structure. It is not evidence that a trained language model can replace attention with the proposed tree, because:

- the model is untrained;
- reconstruction sees the exact dense probability row before compressing it;
- routing/index construction cost is not yet charged;
- no language loss is recomputed under the approximation;
- the gradient proxy is local, not the actual downstream adjoint.

The mechanism result does justify the next nested ablations:

1. dense attention plus post-hoc exact interval reconstruction (this probe);
2. use reconstructed probabilities in the forward output, then measure loss and exact reverse-mode gradient differences;
3. predict sparse interval coordinates without first materializing the dense row;
4. compare one fixed tree with shifted phases;
5. add learned upward sibling cells;
6. add anchor-centered spines over a shared interval DAG;
7. add budgeted downward reinterpretation and test later-evidence disambiguation.

Steps 4-7 are the multi-centered bidirectional architecture. They should remain separate switches so the numerical compression and semantic reinterpretation hypotheses cannot launder evidence for one another.

## Exact invocation

```text
/usr/bin/time -l target/release/sparse_cml --transformer 1 --data data/scisci_gutenberg.bin --arch mini --d_model 2048 --n_layer 24 --n_head 32 --n_kv_head 32 --d_head 64 --d_ff 4096 --sparse_budget 10000019 --rank 0 --seq_len 257 --batch 1 --steps 1 --warmup_steps 1 --check_every 0 --ckpt_every 0 --val_windows 0 --grad_check 0 --arm g8 --perf_events 0 --seed 4085104 --attention_probe 1 --attention_probe_reconstruct 1 --stem /tmp/nightroad_attention_recon_tree_full
```

## Artifacts

- Raw probe log: `attention_reconstruction_ctx257_full_v1_20260721T165535NYC_fc9520759dff.log`
  - SHA3-256: `fc9520759dffae4f582bddb54c96fd051a49fe4f816d338711122dc26fb538cc`
- `/usr/bin/time -l` output: `attention_reconstruction_ctx257_time_v1_20260721T165535NYC_abbcaca233aa.log`
  - SHA3-256: `abbcaca233aa2ded8c930782a79e63ae0c0f1cc16fd06d6bc198a40072cb9a57`
- Code version printed by the run: `4a71ce1f43b7-dirty`; the dirty suffix is the exact interval reconstruction changes checkpointed with this report.
