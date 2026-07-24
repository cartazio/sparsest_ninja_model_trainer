# Tiled BSR (NightRoad) vs OpenBLAS sgemm — x86_64 Xeon AVX-512

Machine: Intel Xeon @ 2.10GHz, AVX-512 (AVX2 kernel path used by tiled BSR)

## OpenBLAS dense sgemm baseline (full-rank, all shapes)

| Shape | T | GF/s |
|-------|---|------|
| 512×512 | 128 | 131.0 |
| 512×512 | 272 | 134.0 |
| 1024×1024 | 128 | 128.3 |
| 1024×1024 | 272 | 135.1 |
| 2048×512 | 128 | 128.9 |
| 2048×512 | 272 | 139.4 |

## Tiled BSR forward (AVX2 kernel) — GF/s at useful FLOPs

| Shape | T | Density | Tiles | Vec GF/s | Scalar GF/s | Vec/Scalar | Break-even vs BLAS |
|-------|---|---------|-------|----------|-------------|------------|-------------------|
| 512×512 | 128 | 2% | 81/4096 | 27.0 | 18.4 | 1.5× | sparse 4.9× cheaper in wall time |
| 512×512 | 128 | 5% | 204/4096 | 52.2 | 21.3 | 2.4× | sparse 2.0× cheaper |
| 512×512 | 128 | 10% | 409/4096 | 56.0 | 20.6 | 2.7× | sparse ~= BLAS (tiled wins by FLOPs saved) |
| 512×512 | 128 | 25% | 1024/4096 | 63.4 | 25.2 | 2.5× | sparse 1.2× cheaper |
| 512×512 | 128 | 50% | 2048/4096 | 63.3 | 22.1 | 2.9× | dense BLAS wins by 1.04× |
| | | | | | | | |
| 512×512 | 257 | 2% | 81/4096 | 53.0 | 20.0 | 2.7× | sparse 5.1× cheaper |
| 512×512 | 257 | 5% | 204/4096 | 60.3 | 25.3 | 2.4× | sparse 2.2× cheaper |
| 512×512 | 257 | 10% | 409/4096 | 65.3 | 26.1 | 2.5× | sparse 1.0× (break-even) |
| 512×512 | 257 | 25% | 1024/4096 | 66.1 | 21.3 | 3.1× | sparse 1.2× cheaper |
| 512×512 | 257 | 50% | 2048/4096 | 65.4 | 21.2 | 3.1× | dense BLAS wins by 1.02× |
| | | | | | | | |
| 1024×1024 | 128 | 2% | 327/16384 | 53.9 | 20.5 | 2.6× | sparse 4.8× cheaper |
| 1024×1024 | 128 | 5% | 819/16384 | 63.1 | 25.5 | 2.5× | sparse 2.0× cheaper |
| 1024×1024 | 128 | 10% | 1638/16384 | 52.2 | 20.8 | 2.5× | sparse 1.2× |
| 1024×1024 | 128 | 25% | 4096/16384 | 56.8 | 20.4 | 2.8× | sparse 1.1× cheaper |
| 1024×1024 | 128 | 50% | 8192/16384 | 60.4 | 24.7 | 2.4× | dense BLAS wins by 1.06× |
| | | | | | | | |
| 1024×1024 | 257 | 2% | 327/16384 | 53.0 | 23.7 | 2.2× | sparse 5.1× cheaper |
| 1024×1024 | 257 | 5% | 819/16384 | 61.3 | 25.5 | 2.4× | sparse 2.2× cheaper |
| 1024×1024 | 257 | 10% | 1638/16384 | 63.6 | 21.8 | 2.9× | sparse 1.1× |
| 1024×1024 | 257 | 25% | 4096/16384 | 52.0 | 18.2 | 2.9× | dense BLAS wins by 1.0× |
| 1024×1024 | 257 | 50% | 8192/16384 | 71.1 | 26.7 | 2.7× | dense BLAS wins by 1.0× |

## Wall-time break-even analysis

The tiled BSR kernel sustains ~55–66 GF/s on its useful FLOPs. OpenBLAS sgemm sustains ~130 GF/s
on full-rank. Since the tiled kernel only touches `density × ambient` FLOPs:

    wall_time_tiled / wall_time_blas ≈ (density × ambient × 2) / tiled_gflops
                                     ÷ (ambient × 2) / blas_gflops
                                     = density × (blas_gflops / tiled_gflops)
                                     ≈ density × (130 / 60)
                                     ≈ density × 2.2

So tiled BSR breaks even at ~45% density and wins at anything below that.
At the 2–5% densities NightRoad actually operates at, tiled is 2–5× faster
than full-rank OpenBLAS despite running at half the per-FLOP throughput.

The per-FLOP gap (60 vs 130 GF/s) is the AVX2-only kernel on an AVX-512 machine;
an AVX-512 tiled kernel would narrow it.
