use semantic_cells::experiments::{
    format_composition_depth_table, format_eps_sensitivity_table, format_overlap_table,
    run_composition_depth, run_mixed_state_overlap_preservation, run_radial_gate_eps_sensitivity,
};

fn main() {
    let d: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let n_seeds: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let depths = [1usize, 4, 16, 64, 256];

    println!("science runner: d={} n_seeds={}\n", d, n_seeds);

    println!("=== Experiment 1: composition depth ===");
    let e1 = run_composition_depth(d, &depths, n_seeds);
    print!("{}", format_composition_depth_table(&e1));
    println!();

    println!("=== Experiment 2: mixed-state overlap preservation ===");
    let e2 = run_mixed_state_overlap_preservation(d, &depths, n_seeds);
    print!("{}", format_overlap_table(&e2));
    println!();

    println!("=== Experiment 3: radial gate eps sensitivity ===");
    let alphas = [0.01f32, 0.1, 1.0, 10.0, 100.0];
    let e3 = run_radial_gate_eps_sensitivity(d, &alphas);
    print!("{}", format_eps_sensitivity_table(&e3));
}
