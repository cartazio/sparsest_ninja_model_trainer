use sparsest_ninja_model_trainer::bidi_tree::{
    train_probe, ExperimentSeed, Mechanism, ProbeConfig, ProbeTask, PARAM_NAMES,
};

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let integer = |name: &str, default: usize| {
        arguments
            .windows(2)
            .find(|pair| pair[0] == name)
            .map(|pair| pair[1].parse().expect("invalid integer argument"))
            .unwrap_or(default)
    };
    let float = |name: &str, default: f32| {
        arguments
            .windows(2)
            .find(|pair| pair[0] == name)
            .map(|pair| pair[1].parse().expect("invalid float argument"))
            .unwrap_or(default)
    };
    let flag = |name: &str| arguments.iter().any(|argument| argument == name);
    let mechanism = Mechanism {
        downward_revision: !flag("--upward-only"),
        sibling_product: !flag("--no-product"),
    };
    let supplied_seed = arguments
        .windows(2)
        .find(|pair| pair[0] == "--seed")
        .map(|pair| ExperimentSeed::from_hex(&pair[1]).expect("invalid --seed value"));
    let (seed, seed_origin) = match supplied_seed {
        Some(seed) => (seed, "recorded-reuse"),
        None => (
            ExperimentSeed::from_system_entropy().expect("operating system CSPRNG unavailable"),
            "system-csprng",
        ),
    };
    let config = ProbeConfig {
        sequence_len: integer("--sequence-len", 17),
        steps: integer("--steps", 1_500),
        batch: integer("--batch", 16),
        learning_rate: float("--learning-rate", 0.015),
        seed,
        mechanism,
        task: if flag("--endpoint-product") {
            ProbeTask::EndpointProduct
        } else {
            ProbeTask::LaterClue
        },
    };
    let report = train_probe(config);

    println!("BIDI_TREE_PROBE\tschema\texperiment_seed\tseed_origin\ttask\tsequence_len\tsteps\tbatch\tdownward_revision\tsibling_product\tinitial_loss\tfinal_loss\tpositive_output\tnegative_output\tcounterfactual_separation\tpositive_early_latent\tnegative_early_latent\tearly_latent_revision");
    println!(
        "BIDI_TREE_PROBE\t2\t{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}",
        config.seed.to_hex(),
        seed_origin,
        config.task,
        config.sequence_len,
        config.steps,
        config.batch,
        config.mechanism.downward_revision,
        config.mechanism.sibling_product,
        report.initial_loss,
        report.final_loss,
        report.positive_output,
        report.negative_output,
        report.counterfactual_separation(),
        report.positive_early_latent,
        report.negative_early_latent,
        report.early_latent_revision(),
    );
    for (name, value) in PARAM_NAMES.iter().zip(report.parameters.values) {
        println!("BIDI_TREE_PARAM\t1\t{name}\t{value:.9e}");
    }
}
