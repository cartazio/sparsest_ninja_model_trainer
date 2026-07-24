//! Exact global sparse-budget apportionment and architecture ledgers.
//!
//! A per-matrix density or `live_div` is not an active-parameter budget: matrices have
//! different shapes, and rounding independently changes the total. This module allocates
//! one integer budget across all linear maps by shape-weighted largest remainder.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixShape {
    pub layer: usize,
    pub role: &'static str,
    pub rows: usize,
    pub cols: usize,
}

impl MatrixShape {
    pub fn ambient(self) -> usize {
        self.rows
            .checked_mul(self.cols)
            .expect("matrix ambient overflow")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    LengthMismatch,
    MinimumExceedsCapacity { matrix: usize },
    BudgetBelowMinimum { budget: usize, minimum: usize },
    BudgetAboveAmbient { budget: usize, ambient: usize },
}

/// Allocate exactly `budget` live scalar coordinates, proportional to each matrix's
/// available ambient capacity after its minimum. Ties are resolved by matrix order.
pub fn apportion_exact(
    capacities: &[usize],
    minimums: &[usize],
    budget: usize,
) -> Result<Vec<usize>, Error> {
    if capacities.len() != minimums.len() {
        return Err(Error::LengthMismatch);
    }
    for (matrix, (&capacity, &minimum)) in capacities.iter().zip(minimums).enumerate() {
        if minimum > capacity {
            return Err(Error::MinimumExceedsCapacity { matrix });
        }
    }
    let minimum: usize = minimums.iter().sum();
    let ambient: usize = capacities.iter().sum();
    if budget < minimum {
        return Err(Error::BudgetBelowMinimum { budget, minimum });
    }
    if budget > ambient {
        return Err(Error::BudgetAboveAmbient { budget, ambient });
    }
    if capacities.is_empty() {
        return Ok(Vec::new());
    }

    let remaining = budget - minimum;
    let available: Vec<usize> = capacities
        .iter()
        .zip(minimums)
        .map(|(c, m)| c - m)
        .collect();
    let available_total: usize = available.iter().sum();
    if available_total == 0 {
        return Ok(minimums.to_vec());
    }

    let mut allocation = minimums.to_vec();
    let mut ranking = Vec::with_capacity(capacities.len());
    let mut assigned = 0usize;
    for (index, &weight) in available.iter().enumerate() {
        let product = (remaining as u128) * (weight as u128);
        let floor = (product / available_total as u128) as usize;
        let remainder = product % available_total as u128;
        allocation[index] += floor;
        assigned += floor;
        ranking.push((remainder, index));
    }
    ranking.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(_, index) in ranking.iter().take(remaining - assigned) {
        allocation[index] += 1;
    }
    debug_assert_eq!(allocation.iter().sum::<usize>(), budget);
    debug_assert!(allocation.iter().zip(capacities).all(|(a, c)| a <= c));
    Ok(allocation)
}

/// Official text-body dimensions for `google/gemma-4-31B(-it)` as of 2026-07-19.
/// This is an architecture ledger, not a claim that the current trainer implements all
/// Gemma 4 semantics (hybrid windows, K=V, norms, RoPE variants, and GELU still matter).
pub mod gemma4_31b {
    use super::MatrixShape;

    pub const D_MODEL: usize = 5_376;
    pub const D_FF: usize = 21_504;
    pub const N_LAYER: usize = 60;
    pub const N_Q_HEAD: usize = 32;
    pub const SLIDING_N_KV_HEAD: usize = 16;
    pub const SLIDING_HEAD_DIM: usize = 256;
    pub const GLOBAL_N_KV_HEAD: usize = 4;
    pub const GLOBAL_HEAD_DIM: usize = 512;
    pub const SLIDING_WINDOW: usize = 1_024;
    pub const VOCAB: usize = 262_144;

    pub fn is_full_attention(layer: usize) -> bool {
        (layer + 1) % 6 == 0
    }

    /// Trainable linear maps in the text decoder body. `attention_k_eq_v` applies to
    /// full-attention layers only: those layers use one K projection whose raw output is
    /// fed to distinct K/V normalizers. Sliding layers retain separate K and V maps.
    pub fn linear_shapes() -> Vec<MatrixShape> {
        let mut shapes = Vec::with_capacity(410);
        for layer in 0..N_LAYER {
            let (head_dim, kv_heads) = if is_full_attention(layer) {
                (GLOBAL_HEAD_DIM, GLOBAL_N_KV_HEAD)
            } else {
                (SLIDING_HEAD_DIM, SLIDING_N_KV_HEAD)
            };
            let q_width = N_Q_HEAD * head_dim;
            let kv_width = kv_heads * head_dim;
            shapes.extend([
                MatrixShape {
                    layer,
                    role: "q",
                    rows: q_width,
                    cols: D_MODEL,
                },
                MatrixShape {
                    layer,
                    role: "k",
                    rows: kv_width,
                    cols: D_MODEL,
                },
                MatrixShape {
                    layer,
                    role: "o",
                    rows: D_MODEL,
                    cols: q_width,
                },
                MatrixShape {
                    layer,
                    role: "gate",
                    rows: D_FF,
                    cols: D_MODEL,
                },
                MatrixShape {
                    layer,
                    role: "up",
                    rows: D_FF,
                    cols: D_MODEL,
                },
                MatrixShape {
                    layer,
                    role: "down",
                    rows: D_MODEL,
                    cols: D_FF,
                },
            ]);
            if !is_full_attention(layer) {
                shapes.push(MatrixShape {
                    layer,
                    role: "v",
                    rows: kv_width,
                    cols: D_MODEL,
                });
            }
        }
        shapes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn largest_remainder_is_exact_stable_and_capacity_safe() {
        let got = apportion_exact(&[10, 20, 30], &[1, 1, 1], 17).unwrap();
        assert_eq!(got.iter().sum::<usize>(), 17);
        assert_eq!(got, vec![3, 6, 8]);
        assert!(got.iter().zip([10, 20, 30]).all(|(a, c)| *a <= c));
    }

    #[test]
    fn gemma4_31b_ledgers_exact_10m_and_20m_supports() {
        let shapes = gemma4_31b::linear_shapes();
        assert_eq!(shapes.len(), 410);
        assert_eq!(
            (0..60)
                .filter(|&l| gemma4_31b::is_full_attention(l))
                .count(),
            10
        );
        let capacities: Vec<usize> = shapes.iter().map(|s| s.ambient()).collect();
        assert_eq!(capacities.iter().sum::<usize>(), 29_286_727_680);
        let minimums = vec![1usize; shapes.len()];
        for budget in [10_000_000usize, 20_000_000] {
            let allocation = apportion_exact(&capacities, &minimums, budget).unwrap();
            assert_eq!(allocation.iter().sum::<usize>(), budget);
            assert!(allocation.iter().all(|&n| n > 0));
        }
    }
}
