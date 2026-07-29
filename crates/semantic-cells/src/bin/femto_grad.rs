//! `cargo run -p semantic-cells --release --bin femto_grad`
//!
//! Reproduces the femto Experiment 1 gradient-transport bake-off (femto_grad.py in Rust).
//! Prints the median [p10, p90] table across depths and cell variants.
//!
//! Expected shape of output (numbers should track GPT's Python run to ~1 sigfig):
//!   - plain: geometric decay through depth
//!   - leaky g=0.01: slow decay, still positive at T=256
//!   - residual α=0.1: median grows through depth (explodes)
//!   - rms_residual α=0.1: median holds near 1, wide p10/p90 spread at deep T
//!   - complex_rotation: median exactly 1.0, zero variance, at every depth

use semantic_cells::bake_off::{format_table, run_bake_off};

fn main() {
    // Defaults match femto_grad.py: d=32, seeds=32, depths=[1, 4, 16, 64, 256].
    let d: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let n_seeds: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let depths = vec![1, 4, 16, 64, 256];

    eprintln!("bake-off: d={} n_seeds={} depths={:?}", d, n_seeds, depths);
    let rows = run_bake_off(d, n_seeds, &depths);
    println!("{}", format_table(&rows));
}
