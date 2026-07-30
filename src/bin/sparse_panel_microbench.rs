use sparsest_ninja_model_trainer::dense_kernels::{
    panel_axpy, panel_axpy4, panel_axpy8, panel_dot, panel_dot_axpy, FeaturePanel, TokenMatrix,
};
use std::hint::black_box;
use std::time::{Duration, Instant};

const TOKENS: usize = 1024;
const DEGREE: usize = 24;
const BANK: usize = 32;
const ROUNDS: usize = 9;

fn elapsed(mut body: impl FnMut()) -> Duration {
    let start = Instant::now();
    body();
    start.elapsed()
}

fn median_ns(mut samples: Vec<Duration>) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2].as_nanos()
}

fn report(name: &str, samples: Vec<Duration>, iterations: usize) {
    let nanoseconds = median_ns(samples);
    let edge_tokens = iterations as f64 * DEGREE as f64 * TOKENS as f64;
    println!(
        "KERNEL\t{name}\tmedian_ns={nanoseconds}\tns_per_edge_token={:.6}",
        nanoseconds as f64 / edge_tokens
    );
}

fn benchmark_reformat(features: usize, iterations: usize) -> (Vec<Duration>, f32) {
    let input = TokenMatrix::from_fn(TOKENS, features, |token, feature| {
        ((feature * 131 + token * 17 + 11) % 251) as f32 * (1.0 / 251.0) - 0.5
    });
    let mut samples = Vec::with_capacity(ROUNDS);
    let mut checksum = 0.0;
    for round in 0..ROUNDS + 2 {
        let timing = elapsed(|| {
            for _ in 0..iterations {
                let panel = FeaturePanel::from_token_matrix(black_box(&input));
                let rows = panel.into_token_matrix();
                checksum += black_box(rows[(round * 17) % TOKENS][(round * 13) % features]);
            }
        });
        if round >= 2 {
            samples.push(timing);
        }
    }
    (samples, checksum)
}

fn main() {
    let iterations = std::env::args()
        .nth(1)
        .map(|value| value.parse::<usize>().expect("iterations must be usize"))
        .unwrap_or(2_000);
    let inputs: Vec<Vec<f32>> = (0..BANK)
        .map(|feature| {
            (0..TOKENS)
                .map(|token| ((feature * 131 + token * 17 + 11) % 251) as f32 * (1.0 / 251.0) - 0.5)
                .collect()
        })
        .collect();
    let adjoints: Vec<Vec<f32>> = (0..BANK)
        .map(|feature| {
            (0..TOKENS)
                .map(|token| ((feature * 43 + token * 71 + 19) % 257) as f32 * (1.0 / 257.0) - 0.5)
                .collect()
        })
        .collect();
    let weights: Vec<f32> = (0..DEGREE)
        .map(|edge| (edge as f32 - 11.5) * 0.00390625)
        .collect();

    println!(
        "# sparse panel microbench tokens={TOKENS} degree={DEGREE} bank={BANK} iterations={iterations} rounds={ROUNDS}"
    );

    let mut forward_control = Vec::with_capacity(ROUNDS);
    let mut forward4 = Vec::with_capacity(ROUNDS);
    let mut forward8 = Vec::with_capacity(ROUNDS);
    let mut reverse_control = Vec::with_capacity(ROUNDS);
    let mut reverse_fused = Vec::with_capacity(ROUNDS);
    let mut checksum = 0.0f32;

    for round in 0..ROUNDS + 1 {
        let mut output = vec![0.0f32; TOKENS];
        let timing = elapsed(|| {
            for _ in 0..iterations {
                for edge in 0..DEGREE {
                    panel_axpy(
                        black_box(weights[edge]),
                        black_box(&inputs[edge % BANK]),
                        black_box(&mut output),
                    );
                }
            }
        });
        checksum += output[(round * 7) % TOKENS];
        if round > 0 {
            forward_control.push(timing);
        }

        let mut output = vec![0.0f32; TOKENS];
        let timing = elapsed(|| {
            for _ in 0..iterations {
                for base in (0..DEGREE).step_by(4) {
                    panel_axpy4(
                        std::array::from_fn(|lane| black_box(weights[base + lane])),
                        std::array::from_fn(|lane| {
                            black_box(inputs[(base + lane) % BANK].as_slice())
                        }),
                        black_box(&mut output),
                    );
                }
            }
        });
        checksum += output[(round * 11) % TOKENS];
        if round > 0 {
            forward4.push(timing);
        }

        let mut output = vec![0.0f32; TOKENS];
        let timing = elapsed(|| {
            for _ in 0..iterations {
                for base in (0..DEGREE).step_by(8) {
                    panel_axpy8(
                        std::array::from_fn(|lane| black_box(weights[base + lane])),
                        std::array::from_fn(|lane| {
                            black_box(inputs[(base + lane) % BANK].as_slice())
                        }),
                        black_box(&mut output),
                    );
                }
            }
        });
        checksum += output[(round * 13) % TOKENS];
        if round > 0 {
            forward8.push(timing);
        }

        let mut input_adjoints = vec![vec![0.0f32; TOKENS]; BANK];
        let timing = elapsed(|| {
            let mut gradient = 0.0;
            for _ in 0..iterations {
                for edge in 0..DEGREE {
                    let feature = edge % BANK;
                    gradient += panel_dot(
                        black_box(&adjoints[edge % BANK]),
                        black_box(&inputs[feature]),
                    );
                    panel_axpy(
                        black_box(weights[edge]),
                        black_box(&adjoints[edge % BANK]),
                        black_box(&mut input_adjoints[feature]),
                    );
                }
            }
            checksum += black_box(gradient);
        });
        checksum += input_adjoints[(round * 3) % BANK][(round * 17) % TOKENS];
        if round > 0 {
            reverse_control.push(timing);
        }

        let mut input_adjoints = vec![vec![0.0f32; TOKENS]; BANK];
        let timing = elapsed(|| {
            let mut gradient = 0.0;
            for _ in 0..iterations {
                for edge in 0..DEGREE {
                    let feature = edge % BANK;
                    gradient += panel_dot_axpy(
                        black_box(weights[edge]),
                        black_box(&adjoints[edge % BANK]),
                        black_box(&inputs[feature]),
                        black_box(&mut input_adjoints[feature]),
                    );
                }
            }
            checksum += black_box(gradient);
        });
        checksum += input_adjoints[(round * 5) % BANK][(round * 19) % TOKENS];
        if round > 0 {
            reverse_fused.push(timing);
        }
    }

    report("forward_edge_control", forward_control, iterations);
    report("forward_row4", forward4, iterations);
    report("forward_row8", forward8, iterations);
    report("reverse_dot_plus_axpy_control", reverse_control, iterations);
    report("reverse_fused_edge", reverse_fused, iterations);
    let reformat_iterations = (iterations / 20).max(10);
    for features in [512, 1024] {
        let (samples, reformat_checksum) = benchmark_reformat(features, reformat_iterations);
        let nanoseconds = median_ns(samples);
        let scalar_copies = reformat_iterations as f64 * TOKENS as f64 * features as f64 * 2.0;
        println!(
            "REFORMAT\tfeatures={features}\tmedian_ns={nanoseconds}\tns_per_scalar_copy={:.6}",
            nanoseconds as f64 / scalar_copies
        );
        checksum += reformat_checksum;
    }
    println!("CHECKSUM\t{}", black_box(checksum));
}
