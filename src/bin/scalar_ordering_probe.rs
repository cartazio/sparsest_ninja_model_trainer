use sparsest_ninja_model_trainer::sampling::{
    domain::{ScalarOrderingMeasurement, ScalarOrderingTopology},
    ExperimentSeed, Stream,
};
use sparsest_ninja_model_trainer::scalar_ordering::{print_report, Graph};

fn shuffle(values: &mut [u32], rng: &mut Stream<ScalarOrderingTopology>) {
    for index in (1..values.len()).rev() {
        let other = rng.uniform_below((index + 1) as u64) as usize;
        values.swap(index, other);
    }
}

fn matching(
    width: usize,
    used_targets: &[Vec<u32>],
    allow_overlap: bool,
    rng: &mut Stream<ScalarOrderingTopology>,
) -> Vec<u32> {
    loop {
        let mut permutation: Vec<u32> = (0..width as u32).collect();
        shuffle(&mut permutation, rng);
        if allow_overlap
            || permutation
                .iter()
                .enumerate()
                .all(|(source, target)| !used_targets[source].contains(target))
        {
            return permutation;
        }
    }
}

/// Estimate the second singular value of D_l^-1/2 A D_r^-1/2.  The trivial
/// degree-weighted singular vector is projected out after every Gram iteration.
fn normalized_second_singular(
    width: usize,
    edges: &[(usize, usize)],
    rng: &mut Stream<ScalarOrderingMeasurement>,
) -> f64 {
    let mut left_degree = vec![0.0f64; width];
    let mut right_degree = vec![0.0f64; width];
    for &(left, right) in edges {
        left_degree[left] += 1.0;
        right_degree[right] += 1.0;
    }
    let trivial: Vec<f64> = right_degree.iter().map(|degree| degree.sqrt()).collect();
    let trivial_norm2: f64 = trivial.iter().map(|value| value * value).sum();
    let project = |vector: &mut [f64]| {
        if trivial_norm2 == 0.0 {
            return;
        }
        let coefficient = vector
            .iter()
            .zip(&trivial)
            .map(|(value, basis)| value * basis)
            .sum::<f64>()
            / trivial_norm2;
        for (value, basis) in vector.iter_mut().zip(&trivial) {
            *value -= coefficient * basis;
        }
    };
    let normalize = |vector: &mut [f64]| {
        let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
        if norm > 0.0 {
            for value in vector {
                *value /= norm;
            }
        }
        norm
    };
    let apply_gram = |input: &[f64], output: &mut [f64]| {
        let mut middle = vec![0.0f64; width];
        output.fill(0.0);
        for &(left, right) in edges {
            let scale = (left_degree[left] * right_degree[right]).sqrt();
            if scale > 0.0 {
                middle[left] += input[right] / scale;
            }
        }
        for &(left, right) in edges {
            let scale = (left_degree[left] * right_degree[right]).sqrt();
            if scale > 0.0 {
                output[right] += middle[left] / scale;
            }
        }
    };

    let mut vector: Vec<f64> = (0..width)
        .map(|_| 2.0 * rng.next_f32() as f64 - 1.0)
        .collect();
    project(&mut vector);
    if normalize(&mut vector) == 0.0 {
        return 0.0;
    }
    let mut next = vec![0.0f64; width];
    for _ in 0..160 {
        apply_gram(&vector, &mut next);
        project(&mut next);
        if normalize(&mut next) == 0.0 {
            return 0.0;
        }
        std::mem::swap(&mut vector, &mut next);
    }
    apply_gram(&vector, &mut next);
    vector
        .iter()
        .zip(&next)
        .map(|(left, right)| left * right)
        .sum::<f64>()
        .max(0.0)
        .sqrt()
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
    let stages = integer("--stages", 33);
    let width = integer("--width", 257);
    let path_covers = arguments
        .windows(2)
        .find(|pair| pair[0] == "--path-covers")
        .or_else(|| {
            arguments
                .windows(2)
                .find(|pair| pair[0] == "--strand-families")
        })
        .map(|pair| pair[1].parse().expect("invalid path-cover count"))
        .unwrap_or(1usize);
    let crosslinks_per_cut = integer("--crosslinks-per-cut", 0);
    let allow_overlap = arguments
        .iter()
        .any(|argument| argument == "--allow-overlap");
    let tile_widths_text = arguments
        .windows(2)
        .find(|pair| pair[0] == "--tile-widths")
        .map(|pair| pair[1].as_str())
        .unwrap_or("4,7,8,16,17,31,32,61,64,67");
    let tile_widths: Vec<usize> = tile_widths_text
        .split(',')
        .map(|text| text.parse().expect("invalid tile width"))
        .collect();
    assert!(stages >= 2 && width > 0 && path_covers > 0 && path_covers <= width);
    assert!(tile_widths.iter().all(|&tile| tile > 0));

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
    let mut rng = root.stream::<ScalarOrderingTopology>(0);
    let mut measurement_rng = root.stream::<ScalarOrderingMeasurement>(0);
    let node_count = stages * width;
    assert!(node_count <= u32::MAX as usize);
    let mut edges =
        Vec::<(u32, u32)>::with_capacity((stages - 1) * (path_covers * width + crosslinks_per_cut));
    let mut cut_edges = vec![Vec::<(usize, usize)>::new(); stages - 1];
    for stage in 0..stages - 1 {
        let mut used_targets = vec![Vec::<u32>::with_capacity(path_covers); width];
        for _ in 0..path_covers {
            let permutation = matching(width, &used_targets, allow_overlap, &mut rng);
            for source in 0..width {
                used_targets[source].push(permutation[source]);
                cut_edges[stage].push((source, permutation[source] as usize));
                edges.push((
                    (stage * width + source) as u32,
                    ((stage + 1) * width + permutation[source] as usize) as u32,
                ));
            }
        }
        for _ in 0..crosslinks_per_cut {
            let source = rng.uniform_below(width as u64) as usize;
            let target = rng.uniform_below(width as u64) as usize;
            cut_edges[stage].push((source, target));
            edges.push((
                (stage * width + source) as u32,
                ((stage + 1) * width + target) as u32,
            ));
        }
    }
    let namespaces = (0..stages)
        .flat_map(|stage| std::iter::repeat_n(stage as u32, width))
        .collect();
    let graph = Graph::from_namespaced_edges(node_count, edges, namespaces);
    println!("STRAND_ORDER_PROBE schema=3 experiment_seed={} seed_origin={} stages={} width={} path_covers={} strands_per_cover={} total_strands={} matching_overlap={} simple_regular_per_cut={} crosslinks_per_cut={}",
        root.to_hex(), seed_origin, stages, width, path_covers, width,
        path_covers * width, if allow_overlap { "allowed" } else { "forbidden" },
        !allow_overlap, crosslinks_per_cut);
    let mut lambda2: Vec<f64> = cut_edges
        .iter()
        .map(|cut| normalized_second_singular(width, cut, &mut measurement_rng))
        .collect();
    lambda2.sort_by(|left, right| left.partial_cmp(right).unwrap());
    let mean_lambda2 = lambda2.iter().sum::<f64>() / lambda2.len() as f64;
    println!("STRAND_EXPANSION normalized_lambda2_mean={:.6} normalized_lambda2_min={:.6} normalized_lambda2_max={:.6} spectral_gap_mean={:.6} spectral_gap_worst={:.6}",
        mean_lambda2, lambda2[0], lambda2[lambda2.len() - 1],
        1.0 - mean_lambda2, 1.0 - lambda2[lambda2.len() - 1]);
    print_report(&graph, &tile_widths);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_estimator_distinguishes_matching_from_complete_bipartite() {
        let root = ExperimentSeed::from_u64(0x5ca1_ab1e);
        let matching: Vec<(usize, usize)> = (0..7).map(|index| (index, index)).collect();
        let complete: Vec<(usize, usize)> = (0..7)
            .flat_map(|left| (0..7).map(move |right| (left, right)))
            .collect();
        let matching_lambda2 = normalized_second_singular(
            7,
            &matching,
            &mut root.stream::<ScalarOrderingMeasurement>(0),
        );
        let complete_lambda2 = normalized_second_singular(
            7,
            &complete,
            &mut root.stream::<ScalarOrderingMeasurement>(1),
        );
        assert!((matching_lambda2 - 1.0).abs() < 1e-10);
        assert!(complete_lambda2 < 1e-10);
    }
}
