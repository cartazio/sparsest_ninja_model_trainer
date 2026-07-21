//! Bidirectional interval-tree reinterpretation probe.
//!
//! Leaves are immutable observations. The upward sweep builds shared interval
//! facts with an explicit left-times-right channel. The downward sweep turns a
//! parent view into child-specific context, so later evidence can revise an
//! earlier latent without modifying the earlier observation.

use rand_chacha::{
    rand_core::{RngCore, SeedableRng},
    ChaCha20Rng,
};

const PARAM_COUNT: usize = 11;
const UP_LEFT: usize = 0;
const UP_RIGHT: usize = 1;
const UP_PRODUCT: usize = 2;
const UP_BIAS: usize = 3;
const DOWN_PARENT: usize = 4;
const DOWN_JOINT: usize = 5;
const DOWN_SIBLING: usize = 6;
const DOWN_BIAS: usize = 7;
const REVISION_GATE: usize = 8;
const READOUT: usize = 9;
const READOUT_BIAS: usize = 10;

pub const PARAM_NAMES: [&str; PARAM_COUNT] = [
    "up_left",
    "up_right",
    "up_product",
    "up_bias",
    "down_parent",
    "down_joint",
    "down_sibling",
    "down_bias",
    "revision_gate",
    "readout",
    "readout_bias",
];

#[derive(Clone, Debug)]
pub struct CellParams {
    pub values: [f32; PARAM_COUNT],
}

impl CellParams {
    fn seeded(seed: ExperimentSeed) -> Self {
        let mut values = [0.0; PARAM_COUNT];
        for (index, value) in values.iter_mut().enumerate() {
            let mut rng = ProbeRng::for_object(seed, PARAMETER_DOMAIN, index as u64);
            *value = 0.12 * rng.next_normal();
        }
        values[UP_LEFT] += 0.55;
        values[UP_RIGHT] += 0.55;
        values[DOWN_PARENT] += 0.65;
        values[DOWN_SIBLING] += 0.20;
        values[REVISION_GATE] = 0.0;
        values[READOUT] = 0.8;
        Self { values }
    }
}

/// One replayable experiment root, sampled directly from the operating-system
/// CSPRNG. ChaCha20 expands this root into domain-separated object streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExperimentSeed(pub [u8; 32]);

impl ExperimentSeed {
    pub fn from_system_entropy() -> Result<Self, getrandom::Error> {
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes)?;
        Ok(Self(bytes))
    }

    pub fn to_hex(self) -> String {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut encoded = String::with_capacity(64);
        for byte in self.0 {
            encoded.push(DIGITS[usize::from(byte >> 4)] as char);
            encoded.push(DIGITS[usize::from(byte & 0x0f)] as char);
        }
        encoded
    }

    pub fn from_hex(encoded: &str) -> Result<Self, &'static str> {
        if encoded.len() != 64 {
            return Err("an experiment seed must contain 64 hexadecimal digits");
        }
        let mut bytes = [0u8; 32];
        for (index, pair) in encoded.as_bytes().chunks_exact(2).enumerate() {
            let high = hex_digit(pair[0])?;
            let low = hex_digit(pair[1])?;
            bytes[index] = (high << 4) | low;
        }
        Ok(Self(bytes))
    }
}

fn hex_digit(digit: u8) -> Result<u8, &'static str> {
    match digit {
        b'0'..=b'9' => Ok(digit - b'0'),
        b'a'..=b'f' => Ok(digit - b'a' + 10),
        b'A'..=b'F' => Ok(digit - b'A' + 10),
        _ => Err("an experiment seed contains a non-hexadecimal digit"),
    }
}

const PARAMETER_DOMAIN: u8 = 1;
const TRAINING_EXAMPLE_DOMAIN: u8 = 2;
const INITIAL_EVALUATION_DOMAIN: u8 = 3;
const FINAL_EVALUATION_DOMAIN: u8 = 4;

struct ProbeRng {
    chacha: ChaCha20Rng,
    spare_normal: Option<f32>,
}

impl ProbeRng {
    fn for_object(seed: ExperimentSeed, domain: u8, logical_index: u64) -> Self {
        assert!(
            logical_index < (1u64 << 56),
            "logical random-object index exceeds its stream domain"
        );
        let mut chacha = ChaCha20Rng::from_seed(seed.0);
        chacha.set_stream((u64::from(domain) << 56) | logical_index);
        Self {
            chacha,
            spare_normal: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.chacha.next_u64()
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }

    fn next_normal(&mut self) -> f32 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let radius = (-2.0 * self.next_f32().max(1e-9).ln()).sqrt();
        let angle = 2.0 * std::f32::consts::PI * self.next_f32();
        self.spare_normal = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Mechanism {
    pub downward_revision: bool,
    pub sibling_product: bool,
}

impl Mechanism {
    pub const BIDIRECTIONAL: Self = Self {
        downward_revision: true,
        sibling_product: true,
    };

    pub const UPWARD_ONLY: Self = Self {
        downward_revision: false,
        sibling_product: true,
    };
}

#[derive(Clone, Debug)]
pub struct IntervalState {
    pub start: usize,
    pub end: usize,
    pub left: Option<usize>,
    pub right: Option<usize>,
    pub upward: f32,
    pub downward: Option<f32>,
    pub revised: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct Evaluation {
    pub output: f32,
    pub states: Vec<IntervalState>,
    pub leaf_states: Vec<usize>,
    pub root: usize,
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    parent: usize,
    derivative: f32,
}

#[derive(Clone, Debug)]
struct AdNode {
    value: f32,
    parents: [Option<Edge>; 2],
}

#[derive(Clone, Debug, Default)]
struct ReverseGraph {
    nodes: Vec<AdNode>,
}

impl ReverseGraph {
    fn leaf(&mut self, value: f32) -> usize {
        self.push(value, None, None)
    }

    fn push(&mut self, value: f32, first: Option<Edge>, second: Option<Edge>) -> usize {
        let index = self.nodes.len();
        self.nodes.push(AdNode {
            value,
            parents: [first, second],
        });
        index
    }

    fn value(&self, node: usize) -> f32 {
        self.nodes[node].value
    }

    fn add(&mut self, left: usize, right: usize) -> usize {
        self.push(
            self.value(left) + self.value(right),
            Some(Edge {
                parent: left,
                derivative: 1.0,
            }),
            Some(Edge {
                parent: right,
                derivative: 1.0,
            }),
        )
    }

    fn mul(&mut self, left: usize, right: usize) -> usize {
        self.push(
            self.value(left) * self.value(right),
            Some(Edge {
                parent: left,
                derivative: self.value(right),
            }),
            Some(Edge {
                parent: right,
                derivative: self.value(left),
            }),
        )
    }

    fn tanh(&mut self, input: usize) -> usize {
        let value = self.value(input).tanh();
        self.push(
            value,
            Some(Edge {
                parent: input,
                derivative: 1.0 - value * value,
            }),
            None,
        )
    }

    fn sigmoid(&mut self, input: usize) -> usize {
        let value = 1.0 / (1.0 + (-self.value(input)).exp());
        self.push(
            value,
            Some(Edge {
                parent: input,
                derivative: value * (1.0 - value),
            }),
            None,
        )
    }

    fn backward(&self, root: usize) -> Vec<f32> {
        let mut gradient = vec![0.0; self.nodes.len()];
        gradient[root] = 1.0;
        for node in (0..self.nodes.len()).rev() {
            let incoming = gradient[node];
            for edge in self.nodes[node].parents.into_iter().flatten() {
                gradient[edge.parent] += incoming * edge.derivative;
            }
        }
        gradient
    }
}

#[derive(Clone, Debug)]
struct GraphInterval {
    start: usize,
    end: usize,
    left: Option<usize>,
    right: Option<usize>,
    upward: usize,
    downward: Option<usize>,
    revised: Option<usize>,
}

#[derive(Clone, Debug)]
struct GraphEvaluation {
    graph: ReverseGraph,
    params: [usize; PARAM_COUNT],
    intervals: Vec<GraphInterval>,
    leaves: Vec<usize>,
    root: usize,
    output: usize,
}

fn weighted(graph: &mut ReverseGraph, weight: usize, value: usize) -> usize {
    graph.mul(weight, value)
}

fn upward_cell(
    graph: &mut ReverseGraph,
    params: &[usize; PARAM_COUNT],
    left: usize,
    right: usize,
    sibling_product: bool,
) -> usize {
    let left_term = weighted(graph, params[UP_LEFT], left);
    let right_term = weighted(graph, params[UP_RIGHT], right);
    let mut preactivation = graph.add(left_term, right_term);
    if sibling_product {
        let product = graph.mul(left, right);
        let product_term = weighted(graph, params[UP_PRODUCT], product);
        preactivation = graph.add(preactivation, product_term);
    }
    preactivation = graph.add(preactivation, params[UP_BIAS]);
    graph.tanh(preactivation)
}

fn downward_cell(
    graph: &mut ReverseGraph,
    params: &[usize; PARAM_COUNT],
    parent_context: usize,
    joint_state: usize,
    sibling_state: usize,
) -> usize {
    let parent_term = weighted(graph, params[DOWN_PARENT], parent_context);
    let joint_term = weighted(graph, params[DOWN_JOINT], joint_state);
    let sibling_term = weighted(graph, params[DOWN_SIBLING], sibling_state);
    let parent_and_joint = graph.add(parent_term, joint_term);
    let with_sibling = graph.add(parent_and_joint, sibling_term);
    let preactivation = graph.add(with_sibling, params[DOWN_BIAS]);
    graph.tanh(preactivation)
}

fn build_graph(
    parameters: &CellParams,
    observations: &[f32],
    mechanism: Mechanism,
) -> GraphEvaluation {
    assert!(!observations.is_empty(), "an interval tree needs a leaf");
    let mut graph = ReverseGraph::default();
    let params = std::array::from_fn(|index| graph.leaf(parameters.values[index]));
    let mut intervals = Vec::with_capacity(2 * observations.len() - 1);
    let mut leaves = Vec::with_capacity(observations.len());
    let mut level = Vec::with_capacity(observations.len());

    for (position, &observation) in observations.iter().enumerate() {
        let upward = graph.leaf(observation);
        let interval = intervals.len();
        intervals.push(GraphInterval {
            start: position,
            end: position + 1,
            left: None,
            right: None,
            upward,
            downward: None,
            revised: None,
        });
        leaves.push(interval);
        level.push(interval);
    }

    while level.len() > 1 {
        let mut parent_level = Vec::with_capacity(level.len().div_ceil(2));
        let mut pairs = level.chunks_exact(2);
        for pair in &mut pairs {
            let left = pair[0];
            let right = pair[1];
            let upward = upward_cell(
                &mut graph,
                &params,
                intervals[left].upward,
                intervals[right].upward,
                mechanism.sibling_product,
            );
            let parent = intervals.len();
            intervals.push(GraphInterval {
                start: intervals[left].start,
                end: intervals[right].end,
                left: Some(left),
                right: Some(right),
                upward,
                downward: None,
                revised: None,
            });
            parent_level.push(parent);
        }
        if let Some(&unpaired) = pairs.remainder().first() {
            parent_level.push(unpaired);
        }
        level = parent_level;
    }

    let root = level[0];
    let gate = graph.sigmoid(params[REVISION_GATE]);
    if mechanism.downward_revision {
        intervals[root].downward = Some(intervals[root].upward);
        let mut stack = vec![root];
        while let Some(parent) = stack.pop() {
            let (Some(left), Some(right)) = (intervals[parent].left, intervals[parent].right)
            else {
                continue;
            };
            let parent_context = intervals[parent]
                .downward
                .expect("a visited parent has downward context");
            let left_context = downward_cell(
                &mut graph,
                &params,
                parent_context,
                intervals[parent].upward,
                intervals[right].upward,
            );
            let right_context = downward_cell(
                &mut graph,
                &params,
                parent_context,
                intervals[parent].upward,
                intervals[left].upward,
            );
            intervals[left].downward = Some(left_context);
            intervals[right].downward = Some(right_context);
            stack.push(right);
            stack.push(left);
        }
    }

    for &leaf in &leaves {
        let upward = intervals[leaf].upward;
        let revised = if let Some(context) = intervals[leaf].downward {
            let gated_context = graph.mul(gate, context);
            let update = graph.add(upward, gated_context);
            graph.tanh(update)
        } else {
            upward
        };
        intervals[leaf].revised = Some(revised);
    }

    let first_leaf = intervals[leaves[0]]
        .revised
        .expect("every leaf obtains a readout state");
    let scaled = graph.mul(params[READOUT], first_leaf);
    let output = graph.add(scaled, params[READOUT_BIAS]);
    GraphEvaluation {
        graph,
        params,
        intervals,
        leaves,
        root,
        output,
    }
}

pub fn evaluate(parameters: &CellParams, observations: &[f32], mechanism: Mechanism) -> Evaluation {
    let evaluation = build_graph(parameters, observations, mechanism);
    let states = evaluation
        .intervals
        .iter()
        .map(|interval| IntervalState {
            start: interval.start,
            end: interval.end,
            left: interval.left,
            right: interval.right,
            upward: evaluation.graph.value(interval.upward),
            downward: interval.downward.map(|node| evaluation.graph.value(node)),
            revised: interval.revised.map(|node| evaluation.graph.value(node)),
        })
        .collect();
    Evaluation {
        output: evaluation.graph.value(evaluation.output),
        states,
        leaf_states: evaluation.leaves,
        root: evaluation.root,
    }
}

fn loss_and_gradient(
    parameters: &CellParams,
    observations: &[f32],
    target: f32,
    mechanism: Mechanism,
) -> (f32, [f32; PARAM_COUNT]) {
    let mut evaluation = build_graph(parameters, observations, mechanism);
    let target_node = evaluation.graph.leaf(target);
    let minus_one = evaluation.graph.leaf(-1.0);
    let negative_target = evaluation.graph.mul(minus_one, target_node);
    let error = evaluation.graph.add(evaluation.output, negative_target);
    let loss = evaluation.graph.mul(error, error);
    let gradient = evaluation.graph.backward(loss);
    (
        evaluation.graph.value(loss),
        std::array::from_fn(|index| gradient[evaluation.params[index]]),
    )
}

#[derive(Clone, Copy, Debug)]
pub struct ProbeConfig {
    pub sequence_len: usize,
    pub steps: usize,
    pub batch: usize,
    pub learning_rate: f32,
    pub seed: ExperimentSeed,
    pub mechanism: Mechanism,
    pub task: ProbeTask,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeTask {
    /// The first observation is ambiguous; the final observation supplies its
    /// target interpretation.
    LaterClue,
    /// The revised first state must represent the product of independent signs
    /// at the two endpoints.
    EndpointProduct,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self {
            sequence_len: 17,
            steps: 1_500,
            batch: 16,
            learning_rate: 0.015,
            seed: ExperimentSeed::from_system_entropy()
                .expect("operating system CSPRNG unavailable"),
            mechanism: Mechanism::BIDIRECTIONAL,
            task: ProbeTask::LaterClue,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProbeReport {
    pub parameters: CellParams,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub positive_output: f32,
    pub negative_output: f32,
    pub positive_early_latent: f32,
    pub negative_early_latent: f32,
}

impl ProbeReport {
    pub fn counterfactual_separation(&self) -> f32 {
        (self.positive_output - self.negative_output).abs()
    }

    pub fn early_latent_revision(&self) -> f32 {
        (self.positive_early_latent - self.negative_early_latent).abs()
    }
}

fn sample(
    sequence_len: usize,
    task: ProbeTask,
    seed: ExperimentSeed,
    domain: u8,
    example_index: usize,
) -> (Vec<f32>, f32) {
    assert!(
        sequence_len >= 2,
        "the probe needs earlier and later positions"
    );
    let mut rng = ProbeRng::for_object(
        seed,
        domain,
        u64::try_from(example_index).expect("logical example index does not fit u64"),
    );
    let left = if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 };
    let right = if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 };
    let mut observations = vec![0.0; sequence_len];
    if task == ProbeTask::LaterClue {
        for value in &mut observations[1..sequence_len - 1] {
            *value = 0.08 * rng.next_normal();
        }
    }
    let target = match task {
        ProbeTask::LaterClue => right,
        ProbeTask::EndpointProduct => {
            observations[0] = left;
            left * right
        }
    };
    observations[sequence_len - 1] = right;
    (observations, target)
}

fn mean_loss(parameters: &CellParams, config: ProbeConfig, domain: u8, count: usize) -> f32 {
    let mut total = 0.0;
    for example_index in 0..count {
        let (observations, target) = sample(
            config.sequence_len,
            config.task,
            config.seed,
            domain,
            example_index,
        );
        let output = evaluate(parameters, &observations, config.mechanism).output;
        total += (output - target).powi(2);
    }
    total / count as f32
}

pub fn train_probe(config: ProbeConfig) -> ProbeReport {
    assert!(config.batch > 0);
    let mut parameters = CellParams::seeded(config.seed);
    let initial_loss = mean_loss(&parameters, config, INITIAL_EVALUATION_DOMAIN, 128);
    let mut first_moment = [0.0f32; PARAM_COUNT];
    let mut second_moment = [0.0f32; PARAM_COUNT];

    for step in 1..=config.steps {
        let mut batch_gradient = [0.0f32; PARAM_COUNT];
        for batch_index in 0..config.batch {
            let example_index = (step - 1)
                .checked_mul(config.batch)
                .and_then(|base| base.checked_add(batch_index))
                .expect("training example index overflow");
            let (observations, target) = sample(
                config.sequence_len,
                config.task,
                config.seed,
                TRAINING_EXAMPLE_DOMAIN,
                example_index,
            );
            let (_, gradient) =
                loss_and_gradient(&parameters, &observations, target, config.mechanism);
            for index in 0..PARAM_COUNT {
                batch_gradient[index] += gradient[index] / config.batch as f32;
            }
        }
        let correction_one = 1.0 - 0.9f32.powi(step as i32);
        let correction_two = 1.0 - 0.999f32.powi(step as i32);
        for index in 0..PARAM_COUNT {
            first_moment[index] = 0.9 * first_moment[index] + 0.1 * batch_gradient[index];
            second_moment[index] =
                0.999 * second_moment[index] + 0.001 * batch_gradient[index].powi(2);
            let mean = first_moment[index] / correction_one;
            let variance = second_moment[index] / correction_two;
            parameters.values[index] -= config.learning_rate * mean / (variance.sqrt() + 1.0e-8);
        }
    }

    let final_loss = mean_loss(&parameters, config, FINAL_EVALUATION_DOMAIN, 256);
    let mut positive = vec![0.0; config.sequence_len];
    if config.task == ProbeTask::EndpointProduct {
        positive[0] = 1.0;
    }
    positive[config.sequence_len - 1] = 1.0;
    let mut negative = positive.clone();
    negative[config.sequence_len - 1] = -1.0;
    let positive_eval = evaluate(&parameters, &positive, config.mechanism);
    let negative_eval = evaluate(&parameters, &negative, config.mechanism);
    let positive_leaf = positive_eval.leaf_states[0];
    let negative_leaf = negative_eval.leaf_states[0];
    ProbeReport {
        parameters,
        initial_loss,
        final_loss,
        positive_output: positive_eval.output,
        negative_output: negative_eval.output,
        positive_early_latent: positive_eval.states[positive_leaf]
            .revised
            .expect("leaf readout exists"),
        negative_early_latent: negative_eval.states[negative_leaf]
            .revised
            .expect("leaf readout exists"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experiment_seed_hex_round_trips() {
        let seed = ExperimentSeed(std::array::from_fn(|index| index as u8));
        assert_eq!(ExperimentSeed::from_hex(&seed.to_hex()), Ok(seed));
    }

    #[test]
    fn object_streams_isolate_control_flow_divergence() {
        let seed = ExperimentSeed([0x5a; 32]);
        let mut long_object = ProbeRng::for_object(seed, TRAINING_EXAMPLE_DOMAIN, 7);
        for _ in 0..1_000 {
            long_object.next_u64();
        }
        let mut after_long = ProbeRng::for_object(seed, TRAINING_EXAMPLE_DOMAIN, 8);

        let mut short_object = ProbeRng::for_object(seed, TRAINING_EXAMPLE_DOMAIN, 7);
        short_object.next_u64();
        let mut after_short = ProbeRng::for_object(seed, TRAINING_EXAMPLE_DOMAIN, 8);

        assert_eq!(after_long.next_u64(), after_short.next_u64());
    }

    #[test]
    fn prime_length_tree_is_complete_without_padding_leaves() {
        let observations = vec![0.0; 17];
        let parameters = CellParams {
            values: [0.1; PARAM_COUNT],
        };
        let evaluation = evaluate(
            &parameters,
            &observations,
            Mechanism::BIDIRECTIONAL,
        );
        assert_eq!(evaluation.leaf_states.len(), 17);
        assert_eq!(evaluation.states.len(), 33);
        assert_eq!(
            (
                evaluation.states[evaluation.root].start,
                evaluation.states[evaluation.root].end,
            ),
            (0, 17)
        );
        for state in &evaluation.states[17..] {
            let left = state.left.expect("internal state has a left child");
            let right = state.right.expect("internal state has a right child");
            assert_eq!(evaluation.states[left].end, evaluation.states[right].start);
            assert_eq!(state.start, evaluation.states[left].start);
            assert_eq!(state.end, evaluation.states[right].end);
        }
    }

    #[test]
    fn later_evidence_changes_early_latent_only_through_downward_revision() {
        let parameters = CellParams {
            values: [0.3, 0.9, 0.0, 0.0, 0.9, 0.0, 0.1, 0.0, 2.0, 1.0, 0.0],
        };
        let mut positive = vec![0.0; 17];
        positive[16] = 1.0;
        let mut negative = positive.clone();
        negative[16] = -1.0;

        let positive_bidi = evaluate(&parameters, &positive, Mechanism::BIDIRECTIONAL);
        let negative_bidi = evaluate(&parameters, &negative, Mechanism::BIDIRECTIONAL);
        let first = positive_bidi.leaf_states[0];
        assert!(
            (positive_bidi.states[first].revised.unwrap()
                - negative_bidi.states[first].revised.unwrap())
            .abs()
                > 0.05
        );

        let positive_up = evaluate(&parameters, &positive, Mechanism::UPWARD_ONLY);
        let negative_up = evaluate(&parameters, &negative, Mechanism::UPWARD_ONLY);
        assert_eq!(
            positive_up.states[first].revised,
            negative_up.states[first].revised
        );
        assert_eq!(positive_up.output, negative_up.output);
    }
}
