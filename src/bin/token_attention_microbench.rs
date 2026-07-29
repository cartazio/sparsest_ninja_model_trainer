use sparsest_ninja_model_trainer::dense_kernels::{
    panel_axpy, panel_dot, sgemm, sgemm_backend_name, Transpose,
};
use sparsest_ninja_model_trainer::sampling::{
    domain::{TokenAttentionTopology, TokenAttentionValues},
    ExperimentSeed, Stream,
};
use sparsest_ninja_model_trainer::prime_attention_8::{
    microbench_pv_mr8_nr8, microbench_qk_mr8_nr8, PrimeAdjoint8, PrimeAttention8,
    PrimeBackwardWorkspace8, PrimeOutput8, PrimeTape8,
};
use sparsest_ninja_model_trainer::static_paged_attention::{
    microbench_pv_mr6_nr16, microbench_qk_mr6_nr16,
    static_paged_dense_pages_with_workspace_and_lse, StaticPagedAttentionWorkspace,
};
use sparsest_ninja_model_trainer::static_paged_qkv::{QkvLayoutConfig, StaticPagedQkv};
use std::hint::black_box;
use std::time::Instant;

fn shuffle(values: &mut [usize], rng: &mut Stream<TokenAttentionTopology>) {
    for index in (1..values.len()).rev() {
        let other = rng.uniform_below((index + 1) as u64) as usize;
        values.swap(index, other);
    }
}

fn matching(
    tokens: usize,
    used_sources: &[Vec<usize>],
    allow_overlap: bool,
    rng: &mut Stream<TokenAttentionTopology>,
) -> Vec<usize> {
    loop {
        let mut destination: Vec<usize> = (0..tokens).collect();
        shuffle(&mut destination, rng);
        let mut source_for_target = vec![0usize; tokens];
        for source in 0..tokens {
            source_for_target[destination[source]] = source;
        }
        if allow_overlap
            || source_for_target
                .iter()
                .enumerate()
                .all(|(target, source)| !used_sources[target].contains(source))
        {
            return source_for_target;
        }
    }
}

fn expander_support(
    tokens: usize,
    path_covers: usize,
    allow_overlap: bool,
    rng: &mut Stream<TokenAttentionTopology>,
) -> Vec<Vec<usize>> {
    let mut incoming = vec![Vec::with_capacity(path_covers); tokens];
    for _ in 0..path_covers {
        let source_for_target = matching(tokens, &incoming, allow_overlap, rng);
        for target in 0..tokens {
            incoming[target].push(source_for_target[target]);
        }
    }
    for sources in &mut incoming {
        sources.sort_unstable();
        sources.dedup();
    }
    incoming
}

fn local_support(tokens: usize, radius: usize) -> Vec<Vec<usize>> {
    (0..tokens)
        .map(|target| {
            let first = target.saturating_sub(radius);
            let end = (target + radius + 1).min(tokens);
            (first..end).collect()
        })
        .collect()
}

fn support_union(left: &[Vec<usize>], right: &[Vec<usize>]) -> Vec<Vec<usize>> {
    left.iter()
        .zip(right)
        .map(|(left, right)| {
            let mut sources = Vec::with_capacity(left.len() + right.len());
            sources.extend(left);
            sources.extend(right);
            sources.sort_unstable();
            sources.dedup();
            sources
        })
        .collect()
}

fn sparse_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    lanes: usize,
    support: &[Vec<usize>],
    output: &mut [f32],
    scores: &mut Vec<f32>,
) -> f32 {
    output.fill(0.0);
    let scale = 1.0 / (lanes as f32).sqrt();
    for (target, sources) in support.iter().enumerate() {
        scores.clear();
        let query = &q[target * lanes..(target + 1) * lanes];
        for &source in sources {
            scores.push(scale * panel_dot(query, &k[source * lanes..(source + 1) * lanes]));
        }
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut denominator = 0.0f32;
        for score in scores.iter_mut() {
            *score = (*score - maximum).exp();
            denominator += *score;
        }
        let destination = &mut output[target * lanes..(target + 1) * lanes];
        for (&source, &score) in sources.iter().zip(scores.iter()) {
            panel_axpy(
                score / denominator,
                &v[source * lanes..(source + 1) * lanes],
                destination,
            );
        }
    }
    output.iter().step_by(lanes.max(1)).sum()
}

fn sparse_probabilities(
    q: &[f32],
    k: &[f32],
    lanes: usize,
    support: &[Vec<usize>],
) -> Vec<Vec<f32>> {
    let scale = 1.0 / (lanes as f32).sqrt();
    support
        .iter()
        .enumerate()
        .map(|(target, sources)| {
            let query = &q[target * lanes..(target + 1) * lanes];
            let mut probability: Vec<f32> = sources
                .iter()
                .map(|&source| scale * panel_dot(query, &k[source * lanes..(source + 1) * lanes]))
                .collect();
            let maximum = probability
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let denominator: f32 = probability
                .iter_mut()
                .map(|score| {
                    *score = (*score - maximum).exp();
                    *score
                })
                .sum();
            for score in &mut probability {
                *score /= denominator;
            }
            probability
        })
        .collect()
}

fn dense_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    lanes: usize,
    probability: &mut [f32],
    output: &mut [f32],
) -> f32 {
    sgemm(
        Transpose::No,
        Transpose::Yes,
        tokens,
        tokens,
        lanes,
        1.0 / (lanes as f32).sqrt(),
        q,
        k,
        0.0,
        probability,
    );
    for row in probability.chunks_exact_mut(tokens) {
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut denominator = 0.0f32;
        for score in row.iter_mut() {
            *score = (*score - maximum).exp();
            denominator += *score;
        }
        for score in row {
            *score /= denominator;
        }
    }
    sgemm(
        Transpose::No,
        Transpose::No,
        tokens,
        lanes,
        tokens,
        1.0,
        probability,
        v,
        0.0,
        output,
    );
    output.iter().step_by(lanes.max(1)).sum()
}

#[allow(clippy::too_many_arguments)]
fn sparse_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output_adjoint: &[f32],
    lanes: usize,
    support: &[Vec<usize>],
    probability: &[Vec<f32>],
    q_adjoint: &mut [f32],
    k_adjoint: &mut [f32],
    v_adjoint: &mut [f32],
    probability_adjoint: &mut Vec<f32>,
) -> f32 {
    q_adjoint.fill(0.0);
    k_adjoint.fill(0.0);
    v_adjoint.fill(0.0);
    let scale = 1.0 / (lanes as f32).sqrt();
    for (target, sources) in support.iter().enumerate() {
        let output_row = &output_adjoint[target * lanes..(target + 1) * lanes];
        probability_adjoint.clear();
        for &source in sources {
            probability_adjoint.push(panel_dot(
                output_row,
                &v[source * lanes..(source + 1) * lanes],
            ));
        }
        let probability_dot: f32 = probability[target]
            .iter()
            .zip(probability_adjoint.iter())
            .map(|(probability, adjoint)| probability * adjoint)
            .sum();
        for ((&source, &p), &dp) in sources
            .iter()
            .zip(&probability[target])
            .zip(probability_adjoint.iter())
        {
            panel_axpy(
                p,
                output_row,
                &mut v_adjoint[source * lanes..(source + 1) * lanes],
            );
            let score_adjoint = p * (dp - probability_dot) * scale;
            panel_axpy(
                score_adjoint,
                &k[source * lanes..(source + 1) * lanes],
                &mut q_adjoint[target * lanes..(target + 1) * lanes],
            );
            panel_axpy(
                score_adjoint,
                &q[target * lanes..(target + 1) * lanes],
                &mut k_adjoint[source * lanes..(source + 1) * lanes],
            );
        }
    }
    q_adjoint.iter().step_by(lanes.max(1)).sum::<f32>()
        + k_adjoint.iter().step_by(lanes.max(1)).sum::<f32>()
        + v_adjoint.iter().step_by(lanes.max(1)).sum::<f32>()
}

#[allow(clippy::too_many_arguments)]
fn dense_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output_adjoint: &[f32],
    tokens: usize,
    lanes: usize,
    probability: &[f32],
    probability_adjoint: &mut [f32],
    score_adjoint: &mut [f32],
    q_adjoint: &mut [f32],
    k_adjoint: &mut [f32],
    v_adjoint: &mut [f32],
) -> f32 {
    sgemm(
        Transpose::No,
        Transpose::Yes,
        tokens,
        tokens,
        lanes,
        1.0,
        output_adjoint,
        v,
        0.0,
        probability_adjoint,
    );
    let scale = 1.0 / (lanes as f32).sqrt();
    for target in 0..tokens {
        let start = target * tokens;
        let p = &probability[start..start + tokens];
        let dp = &probability_adjoint[start..start + tokens];
        let probability_dot: f32 = p
            .iter()
            .zip(dp)
            .map(|(probability, adjoint)| probability * adjoint)
            .sum();
        for source in 0..tokens {
            score_adjoint[start + source] = p[source] * (dp[source] - probability_dot) * scale;
        }
    }
    sgemm(
        Transpose::No,
        Transpose::No,
        tokens,
        lanes,
        tokens,
        1.0,
        score_adjoint,
        k,
        0.0,
        q_adjoint,
    );
    sgemm(
        Transpose::Yes,
        Transpose::No,
        tokens,
        lanes,
        tokens,
        1.0,
        score_adjoint,
        q,
        0.0,
        k_adjoint,
    );
    sgemm(
        Transpose::Yes,
        Transpose::No,
        tokens,
        lanes,
        tokens,
        1.0,
        probability,
        output_adjoint,
        0.0,
        v_adjoint,
    );
    q_adjoint.iter().step_by(lanes.max(1)).sum::<f32>()
        + k_adjoint.iter().step_by(lanes.max(1)).sum::<f32>()
        + v_adjoint.iter().step_by(lanes.max(1)).sum::<f32>()
}

fn bench(mut operation: impl FnMut() -> f32, iterations: usize) -> (f64, f64, f32) {
    black_box(operation());
    let mut elapsed = Vec::with_capacity(iterations);
    let mut checksum = 0.0f32;
    for _ in 0..iterations {
        let start = Instant::now();
        checksum += black_box(operation());
        elapsed.push(start.elapsed().as_secs_f64());
    }
    elapsed.sort_by(|left, right| left.partial_cmp(right).unwrap());
    (elapsed[0], elapsed[elapsed.len() / 2], checksum)
}

fn report_bench(
    phase: &str,
    name: &str,
    edges: usize,
    flops_per_edge_lane: f64,
    lanes: usize,
    iterations: usize,
    operation: impl FnMut() -> f32,
) {
    let (minimum, median, checksum) = bench(operation, iterations);
    let nominal_flops = flops_per_edge_lane * edges as f64 * lanes as f64;
    println!("TOKEN_ATTN_BENCH phase={} pattern={} edges={} min_ms={:.6} median_ms={:.6} nominal_gflops_min={:.3} checksum={:.9e}",
        phase, name, edges, 1.0e3 * minimum, 1.0e3 * median,
        nominal_flops / minimum / 1.0e9, checksum);
}

fn report_static_dense<const PAGE: usize>(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    lanes: usize,
    iterations: usize,
) {
    const QUERY_TILE: usize = 96;
    let qkv = StaticPagedQkv::<PAGE>::from_token_major_with_config(
        PAGE,
        1,
        lanes,
        q,
        k,
        v,
        QkvLayoutConfig::panelized(PAGE, lanes),
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let mut output = vec![0.0f32; PAGE * lanes];
    let mut logsumexp = vec![0.0f32; PAGE];
    let mut workspace = StaticPagedAttentionWorkspace::new(QUERY_TILE, PAGE, lanes);
    report_bench(
        "forward",
        "nested_avx2_mr6_nr16",
        PAGE * PAGE,
        4.0,
        lanes,
        iterations,
        || {
            static_paged_dense_pages_with_workspace_and_lse::<QUERY_TILE, PAGE>(
                &pool,
                &qkv,
                0,
                PAGE,
                &mut output,
                &mut logsumexp,
                &mut workspace,
            )
        },
    );
}

fn report_square8_dense<const PAGE: usize>(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    output_adjoint: &[f32],
    lanes: usize,
    iterations: usize,
) {
    let attention = PrimeAttention8::<PAGE>::from_token_major(PAGE, 1, lanes, q, k, v);
    let mut output = PrimeOutput8::<PAGE>::zeros(PAGE, 1, lanes);
    let mut tape = PrimeTape8::<PAGE>::new(PAGE, 1);
    let packed_output_adjoint =
        PrimeOutput8::<PAGE>::from_token_major(PAGE, 1, lanes, output_adjoint);
    let mut backward_workspace = PrimeBackwardWorkspace8::new(&attention);
    let mut adjoint = PrimeAdjoint8::zeros(&attention);
    let scale = (lanes as f32).sqrt().recip();
    attention.forward_into(scale, &mut output, &mut tape);
    report_bench(
        "forward",
        "nested_avx2_mr8_nr8",
        PAGE * PAGE,
        4.0,
        lanes,
        iterations,
        || attention.forward_into(scale, &mut output, &mut tape),
    );
    report_bench(
        "reverse",
        "nested_avx2_mr8_nr8",
        PAGE * PAGE,
        8.0,
        lanes,
        iterations,
        || {
            attention.backward_into(
                &tape,
                &packed_output_adjoint,
                scale,
                &mut backward_workspace,
                &mut adjoint,
            )
        },
    );
}

fn report_leaf_bakeoff<const PAGE: usize>(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    lanes: usize,
    iterations: usize,
    repeats: usize,
) {
    assert_eq!(lanes % 16, 0, "MR6 control requires a multiple of sixteen lanes");
    let qtiles6 = PAGE.div_ceil(6);
    let stiles6 = PAGE.div_ceil(16);
    let qtiles8 = PAGE.div_ceil(8);
    let stiles8 = PAGE.div_ceil(8);
    println!(
        "TOKEN_ATTN_LEAF_SHAPE p={} useful_edges={} mr6_physical_edges={} mr8_physical_edges={} lanes={} repeats={}",
        PAGE,
        PAGE * PAGE,
        qtiles6 * 6 * stiles6 * 16,
        qtiles8 * 8 * stiles8 * 8,
        lanes,
        repeats
    );

    let q6 = vec![0.03125f32; lanes / 16 * 96];
    let k6 = vec![-0.046875f32; lanes / 16 * 256];
    let mut scores6 = vec![0.0f32; 96];
    report_bench(
        "qk_leaf",
        "nested_avx2_mr6_nr16",
        repeats * PAGE * PAGE,
        2.0,
        lanes,
        iterations,
        || {
            let mut checksum = 0.0;
            for _ in 0..repeats {
                for _ in 0..qtiles6 * stiles6 {
                    checksum += microbench_qk_mr6_nr16(
                        &q6,
                        &k6,
                        lanes / 16,
                        1.0,
                        &mut scores6,
                    );
                }
            }
            checksum
        },
    );

    let q8 = vec![0.03125f32; lanes / 8 * 64];
    let k8 = vec![-0.046875f32; lanes / 8 * 64];
    let mut scores8 = vec![0.0f32; 64];
    report_bench(
        "qk_leaf",
        "nested_avx2_mr8_nr8",
        repeats * PAGE * PAGE,
        2.0,
        lanes,
        iterations,
        || {
            let mut checksum = 0.0;
            for _ in 0..repeats {
                for _ in 0..qtiles8 * stiles8 {
                    checksum +=
                        microbench_qk_mr8_nr8(&q8, &k8, lanes / 8, 1.0, &mut scores8);
                }
            }
            checksum
        },
    );

    let weights6 = vec![0.015625f32; stiles6 * 96];
    let values6 = vec![0.0625f32; stiles6 * 256];
    let mut output6 = vec![0.0f32; 96];
    report_bench(
        "pv_leaf",
        "nested_avx2_mr6_nr16",
        repeats * PAGE * PAGE,
        2.0,
        lanes,
        iterations,
        || {
            let mut checksum = 0.0;
            for _ in 0..repeats {
                for _ in 0..qtiles6 * (lanes / 16) {
                    checksum +=
                        microbench_pv_mr6_nr16(&weights6, &values6, stiles6, &mut output6);
                }
            }
            checksum
        },
    );

    let weights8 = vec![0.015625f32; stiles8 * 64];
    let values8 = vec![0.0625f32; stiles8 * 64];
    let mut output8 = vec![0.0f32; 64];
    report_bench(
        "pv_leaf",
        "nested_avx2_mr8_nr8",
        repeats * PAGE * PAGE,
        2.0,
        lanes,
        iterations,
        || {
            let mut checksum = 0.0;
            for _ in 0..repeats {
                for _ in 0..qtiles8 * (lanes / 8) {
                    checksum +=
                        microbench_pv_mr8_nr8(&weights8, &values8, stiles8, &mut output8);
                }
            }
            checksum
        },
    );

    let mut score = vec![0.0; PAGE * PAGE];
    report_bench(
        "qk_leaf",
        sgemm_backend_name(),
        repeats * PAGE * PAGE,
        2.0,
        lanes,
        iterations,
        || {
            for _ in 0..repeats {
                sgemm(
                    Transpose::No,
                    Transpose::Yes,
                    PAGE,
                    PAGE,
                    lanes,
                    1.0,
                    q,
                    k,
                    0.0,
                    &mut score,
                );
            }
            score.iter().step_by(PAGE).sum()
        },
    );
    let mut block_output = vec![0.0; PAGE * lanes];
    report_bench(
        "pv_leaf",
        sgemm_backend_name(),
        repeats * PAGE * PAGE,
        2.0,
        lanes,
        iterations,
        || {
            for _ in 0..repeats {
                sgemm(
                    Transpose::No,
                    Transpose::No,
                    PAGE,
                    lanes,
                    PAGE,
                    1.0,
                    &score,
                    v,
                    0.0,
                    &mut block_output,
                );
            }
            block_output.iter().step_by(lanes).sum()
        },
    );
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let integer = |name: &str, default: usize| {
        arguments
            .windows(2)
            .find(|pair| pair[0] == name)
            .map(|pair| pair[1].parse().expect("invalid integer argument"))
            .unwrap_or(default)
    };
    let tokens = integer("--tokens", 257);
    let lanes = integer("--lanes", 64);
    let path_covers = arguments
        .windows(2)
        .find(|pair| pair[0] == "--path-covers")
        .or_else(|| arguments.windows(2).find(|pair| pair[0] == "--families"))
        .map(|pair| pair[1].parse().expect("invalid path-cover count"))
        .unwrap_or(4usize);
    let local_radius = integer("--local-radius", 4);
    let iterations = integer("--iterations", 7);
    let leaf_repeats = integer("--leaf-repeats", 1);
    let allow_overlap = arguments
        .iter()
        .any(|argument| argument == "--allow-overlap");
    let selected_pattern = arguments
        .windows(2)
        .find(|pair| pair[0] == "--pattern")
        .map(|pair| pair[1].as_str())
        .unwrap_or("all");
    assert!(
        [
            "all",
            "dense",
            "blas",
            "static",
            "nested",
            "square8",
            "leaves",
            "full",
            "row",
            "local",
            "expander",
            "local_expander"
        ]
        .contains(&selected_pattern),
        "invalid --pattern {selected_pattern:?}"
    );
    assert!(
        tokens > 1
            && lanes > 0
            && path_covers > 0
            && path_covers <= tokens
            && iterations > 0
            && leaf_repeats > 0
    );
    let supplied_seed = arguments
        .windows(2)
        .find(|pair| pair[0] == "--seed")
        .map(|pair| ExperimentSeed::from_hex(&pair[1]).expect("invalid --seed value"));
    let (root, seed_origin) = match supplied_seed {
        Some(root) => (root, "recorded-reuse"),
        None => (
            ExperimentSeed::from_system_entropy().expect("operating system CSPRNG unavailable"),
            "system-csprng",
        ),
    };
    let mut topology_rng = root.stream::<TokenAttentionTopology>(0);
    let mut value_rng = root.stream::<TokenAttentionValues>(0);
    let expander = expander_support(tokens, path_covers, allow_overlap, &mut topology_rng);
    let full = vec![(0..tokens).collect::<Vec<_>>(); tokens];
    let local = local_support(tokens, local_radius);
    let combined = support_union(&local, &expander);
    let values = tokens * lanes;
    let mut random_values =
        || -> Vec<f32> { (0..values).map(|_| value_rng.next_normal()).collect() };
    let q = random_values();
    let k = random_values();
    let v = random_values();
    let output_adjoint = random_values();
    let mut output = vec![0.0f32; values];
    let mut q_adjoint = vec![0.0f32; values];
    let mut k_adjoint = vec![0.0f32; values];
    let mut v_adjoint = vec![0.0f32; values];
    let mut scores = Vec::<f32>::new();
    println!("TOKEN_ATTN_MICROBENCH schema=3 experiment_seed={} seed_origin={} tokens={} lanes={} path_covers={} strands_per_cover={} total_strands={} matching_overlap={} simple_regular_per_cut={} local_radius={} iterations={} selected_pattern={} dense_score_mib={:.3}",
        root.to_hex(), seed_origin, tokens, lanes, path_covers, tokens,
        path_covers * tokens, if allow_overlap { "allowed" } else { "forbidden" },
        !allow_overlap, local_radius, iterations, selected_pattern,
        (tokens * tokens * size_of::<f32>()) as f64 / 1_048_576.0);
    if matches!(selected_pattern, "all" | "dense" | "blas") {
        let mut probability = vec![0.0f32; tokens * tokens];
        dense_attention(&q, &k, &v, tokens, lanes, &mut probability, &mut output);
        let mut dense_probability_adjoint = vec![0.0f32; tokens * tokens];
        let mut dense_score_adjoint = vec![0.0f32; tokens * tokens];
        report_bench(
            "forward",
            sgemm_backend_name(),
            tokens * tokens,
            4.0,
            lanes,
            iterations,
            || dense_attention(&q, &k, &v, tokens, lanes, &mut probability, &mut output),
        );
        report_bench(
            "reverse",
            sgemm_backend_name(),
            tokens * tokens,
            8.0,
            lanes,
            iterations,
            || {
                dense_backward(
                    &q,
                    &k,
                    &v,
                    &output_adjoint,
                    tokens,
                    lanes,
                    &probability,
                    &mut dense_probability_adjoint,
                    &mut dense_score_adjoint,
                    &mut q_adjoint,
                    &mut k_adjoint,
                    &mut v_adjoint,
                )
            },
        );
    }
    if matches!(selected_pattern, "static" | "nested") {
        match tokens {
            29 => report_static_dense::<29>(&q, &k, &v, lanes, iterations),
            37 => report_static_dense::<37>(&q, &k, &v, lanes, iterations),
            53 => report_static_dense::<53>(&q, &k, &v, lanes, iterations),
            71 => report_static_dense::<71>(&q, &k, &v, lanes, iterations),
            89 => report_static_dense::<89>(&q, &k, &v, lanes, iterations),
            _ => panic!("static pattern requires a prime-cycle token count"),
        }
    }
    if matches!(selected_pattern, "static" | "nested" | "square8") {
        match tokens {
            29 => report_square8_dense::<29>(
                &q,
                &k,
                &v,
                &output_adjoint,
                lanes,
                iterations,
            ),
            37 => report_square8_dense::<37>(
                &q,
                &k,
                &v,
                &output_adjoint,
                lanes,
                iterations,
            ),
            53 => report_square8_dense::<53>(
                &q,
                &k,
                &v,
                &output_adjoint,
                lanes,
                iterations,
            ),
            71 => report_square8_dense::<71>(
                &q,
                &k,
                &v,
                &output_adjoint,
                lanes,
                iterations,
            ),
            89 => report_square8_dense::<89>(
                &q,
                &k,
                &v,
                &output_adjoint,
                lanes,
                iterations,
            ),
            _ => panic!("square8 pattern requires a prime-cycle token count"),
        }
    }
    if selected_pattern == "leaves" {
        match tokens {
            29 => report_leaf_bakeoff::<29>(&q, &k, &v, lanes, iterations, leaf_repeats),
            37 => report_leaf_bakeoff::<37>(&q, &k, &v, lanes, iterations, leaf_repeats),
            47 => report_leaf_bakeoff::<47>(&q, &k, &v, lanes, iterations, leaf_repeats),
            53 => report_leaf_bakeoff::<53>(&q, &k, &v, lanes, iterations, leaf_repeats),
            59 => report_leaf_bakeoff::<59>(&q, &k, &v, lanes, iterations, leaf_repeats),
            71 => report_leaf_bakeoff::<71>(&q, &k, &v, lanes, iterations, leaf_repeats),
            79 => report_leaf_bakeoff::<79>(&q, &k, &v, lanes, iterations, leaf_repeats),
            89 => report_leaf_bakeoff::<89>(&q, &k, &v, lanes, iterations, leaf_repeats),
            _ => panic!("leaf bake-off requires a prime-cycle token count"),
        }
    }
    for (name, support) in [
        ("row_dot_axpy_dispatch", &full),
        ("local", &local),
        ("expander", &expander),
        ("local_expander", &combined),
    ] {
        let selected = match selected_pattern {
            "full" | "row" => "row_dot_axpy_dispatch",
            selected => selected,
        };
        if selected != "all" && selected != name {
            continue;
        }
        let edges = support.iter().map(Vec::len).sum();
        report_bench("forward", name, edges, 4.0, lanes, iterations, || {
            sparse_attention(&q, &k, &v, lanes, support, &mut output, &mut scores)
        });
        let sparse_probability = sparse_probabilities(&q, &k, lanes, support);
        let retained_probability_bytes =
            sparse_probability.iter().map(Vec::len).sum::<usize>() * size_of::<f32>();
        println!(
            "TOKEN_ATTN_RETAINED pattern={} probability_mib={:.6}",
            name,
            retained_probability_bytes as f64 / 1_048_576.0
        );
        report_bench("reverse", name, edges, 8.0, lanes, iterations, || {
            sparse_backward(
                &q,
                &k,
                &v,
                &output_adjoint,
                lanes,
                support,
                &sparse_probability,
                &mut q_adjoint,
                &mut k_adjoint,
                &mut v_adjoint,
                &mut scores,
            )
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_full_support_matches_dense_attention() {
        let (tokens, lanes) = (7, 5);
        let q: Vec<f32> = (0..tokens * lanes)
            .map(|index| 0.03 * index as f32 - 0.4)
            .collect();
        let k: Vec<f32> = (0..tokens * lanes)
            .map(|index| 0.02 * index as f32 - 0.2)
            .collect();
        let v: Vec<f32> = (0..tokens * lanes)
            .map(|index| 0.01 * index as f32 - 0.1)
            .collect();
        let support = vec![(0..tokens).collect::<Vec<_>>(); tokens];
        let mut dense = vec![0.0; tokens * lanes];
        let mut sparse = vec![0.0; tokens * lanes];
        dense_attention(
            &q,
            &k,
            &v,
            tokens,
            lanes,
            &mut vec![0.0; tokens * tokens],
            &mut dense,
        );
        sparse_attention(&q, &k, &v, lanes, &support, &mut sparse, &mut Vec::new());
        for (dense, sparse) in dense.iter().zip(sparse) {
            assert!(
                (*dense - sparse).abs() < 2.0e-6,
                "dense={dense} sparse={sparse}"
            );
        }
    }

    #[test]
    fn sparse_full_support_matches_dense_reverse() {
        let (tokens, lanes) = (7, 5);
        let q: Vec<f32> = (0..tokens * lanes)
            .map(|index| 0.03 * index as f32 - 0.4)
            .collect();
        let k: Vec<f32> = (0..tokens * lanes)
            .map(|index| 0.02 * index as f32 - 0.2)
            .collect();
        let v: Vec<f32> = (0..tokens * lanes)
            .map(|index| 0.01 * index as f32 - 0.1)
            .collect();
        let dy: Vec<f32> = (0..tokens * lanes)
            .map(|index| 0.04 * index as f32 - 0.3)
            .collect();
        let support = vec![(0..tokens).collect::<Vec<_>>(); tokens];
        let sparse_probability = sparse_probabilities(&q, &k, lanes, &support);
        let mut dense_probability = vec![0.0; tokens * tokens];
        dense_attention(
            &q,
            &k,
            &v,
            tokens,
            lanes,
            &mut dense_probability,
            &mut vec![0.0; tokens * lanes],
        );
        let mut dense_buffers = (
            vec![0.0; tokens * tokens],
            vec![0.0; tokens * tokens],
            vec![0.0; tokens * lanes],
            vec![0.0; tokens * lanes],
            vec![0.0; tokens * lanes],
        );
        dense_backward(
            &q,
            &k,
            &v,
            &dy,
            tokens,
            lanes,
            &dense_probability,
            &mut dense_buffers.0,
            &mut dense_buffers.1,
            &mut dense_buffers.2,
            &mut dense_buffers.3,
            &mut dense_buffers.4,
        );
        let mut sparse_buffers = (
            vec![0.0; tokens * lanes],
            vec![0.0; tokens * lanes],
            vec![0.0; tokens * lanes],
            Vec::new(),
        );
        sparse_backward(
            &q,
            &k,
            &v,
            &dy,
            lanes,
            &support,
            &sparse_probability,
            &mut sparse_buffers.0,
            &mut sparse_buffers.1,
            &mut sparse_buffers.2,
            &mut sparse_buffers.3,
        );
        for (dense, sparse) in dense_buffers
            .2
            .iter()
            .chain(&dense_buffers.3)
            .chain(&dense_buffers.4)
            .zip(
                sparse_buffers
                    .0
                    .iter()
                    .chain(&sparse_buffers.1)
                    .chain(&sparse_buffers.2),
            )
        {
            assert!(
                (*dense - *sparse).abs() < 5.0e-5,
                "dense={dense} sparse={sparse}"
            );
        }
    }
}
