use sparsest_ninja_model_trainer::sampling::{
    domain::TokenAttentionTopology, ExperimentSeed, Stream,
};

type Incoming = Vec<Vec<Vec<usize>>>;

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
    layers: usize,
    tokens: usize,
    path_covers: usize,
    allow_overlap: bool,
    rng: &mut Stream<TokenAttentionTopology>,
) -> Incoming {
    let mut result = vec![vec![Vec::with_capacity(path_covers); tokens]; layers];
    for layer in &mut result {
        for _ in 0..path_covers {
            let source_for_target = matching(tokens, layer, allow_overlap, rng);
            for target in 0..tokens {
                layer[target].push(source_for_target[target]);
            }
        }
        for sources in layer {
            sources.sort_unstable();
            sources.dedup();
        }
    }
    result
}

fn local_support(layers: usize, tokens: usize, radius: usize) -> Incoming {
    (0..layers)
        .map(|_| {
            (0..tokens)
                .map(|target| {
                    let first = target.saturating_sub(radius);
                    let end = (target + radius + 1).min(tokens);
                    (first..end).collect()
                })
                .collect()
        })
        .collect()
}

fn support_union(left: &Incoming, right: &Incoming) -> Incoming {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(left_layer, right_layer)| {
            assert_eq!(left_layer.len(), right_layer.len());
            left_layer
                .iter()
                .zip(right_layer)
                .map(|(left_sources, right_sources)| {
                    let mut sources = Vec::with_capacity(left_sources.len() + right_sources.len());
                    sources.extend(left_sources);
                    sources.extend(right_sources);
                    sources.sort_unstable();
                    sources.dedup();
                    sources
                })
                .collect()
        })
        .collect()
}

fn set_bit(words: &mut [u64], index: usize) {
    words[index / 64] |= 1u64 << (index % 64);
}

fn report(name: &str, support: &Incoming, tokens: usize) {
    let word_count = tokens.div_ceil(64);
    let mut receptive = vec![vec![0u64; word_count]; tokens];
    for (token, set) in receptive.iter_mut().enumerate() {
        set_bit(set, token);
    }
    println!(
        "TOKEN_RECEPTIVE pattern={name} depth=0 min=1 mean=1.000 max=1 coverage_mean={:.9}",
        1.0 / tokens as f64
    );
    let mut total_edges = 0usize;
    for (depth, layer) in support.iter().enumerate() {
        let mut next = vec![vec![0u64; word_count]; tokens];
        for (target, sources) in layer.iter().enumerate() {
            total_edges += sources.len();
            for &source in sources {
                for word in 0..word_count {
                    next[target][word] |= receptive[source][word];
                }
            }
        }
        receptive = next;
        let counts: Vec<usize> = receptive
            .iter()
            .map(|set| set.iter().map(|word| word.count_ones() as usize).sum())
            .collect();
        let min = *counts.iter().min().unwrap();
        let max = *counts.iter().max().unwrap();
        let mean = counts.iter().sum::<usize>() as f64 / tokens as f64;
        println!(
            "TOKEN_RECEPTIVE pattern={name} depth={} min={} mean={:.3} max={} coverage_mean={:.9}",
            depth + 1,
            min,
            mean,
            max,
            mean / tokens as f64
        );
    }
    let dense_edges = support.len() * tokens * tokens;
    println!("TOKEN_SUPPORT pattern={name} layers={} tokens={} score_edges={} dense_edges={} dense_fraction={:.9} dense_reduction={:.3}",
        support.len(), tokens, total_edges, dense_edges,
        total_edges as f64 / dense_edges as f64,
        dense_edges as f64 / total_edges.max(1) as f64);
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
    let layers = integer("--layers", 8);
    let path_covers = arguments
        .windows(2)
        .find(|pair| pair[0] == "--path-covers")
        .or_else(|| arguments.windows(2).find(|pair| pair[0] == "--families"))
        .map(|pair| pair[1].parse().expect("invalid path-cover count"))
        .unwrap_or(4usize);
    let local_radius = integer("--local-radius", 4);
    let allow_overlap = arguments
        .iter()
        .any(|argument| argument == "--allow-overlap");
    assert!(tokens > 1 && layers > 0 && path_covers > 0 && path_covers <= tokens);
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
    let mut rng = root.stream::<TokenAttentionTopology>(0);
    let expander = expander_support(layers, tokens, path_covers, allow_overlap, &mut rng);
    let local = local_support(layers, tokens, local_radius);
    let combined = support_union(&local, &expander);
    println!("TOKEN_EXPANDER_SMOKE schema=3 experiment_seed={} seed_origin={} tokens={} layers={} path_covers={} strands_per_cover={} total_strands={} matching_overlap={} simple_regular_per_cut={} local_radius={}",
        root.to_hex(), seed_origin, tokens, layers, path_covers, tokens,
        path_covers * tokens, if allow_overlap { "allowed" } else { "forbidden" },
        !allow_overlap, local_radius);
    report("local", &local, tokens);
    report("expander", &expander, tokens);
    report("local_expander", &combined, tokens);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_disjoint_path_covers_supply_strict_degree_per_target() {
        let root = ExperimentSeed::from_u64(0x70ce_5eed);
        let support = expander_support(
            3,
            17,
            4,
            false,
            &mut root.stream::<TokenAttentionTopology>(0),
        );
        for layer in support {
            assert!(layer.iter().all(|sources| sources.len() == 4));
            let edge_count: usize = layer.iter().map(Vec::len).sum();
            assert_eq!(edge_count, 4 * 17);
        }
    }

    #[test]
    fn local_support_does_not_wrap_sequence_boundaries() {
        let support = local_support(1, 17, 2);
        assert_eq!(support[0][0], vec![0, 1, 2]);
        assert_eq!(support[0][16], vec![14, 15, 16]);
    }
}
