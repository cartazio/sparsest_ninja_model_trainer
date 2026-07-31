use super::{
    AttentionWorkstream, Operation, RegionEdge, ScoreMask, TimingRegion, TokenRange,
    WorkstreamError,
};
use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Copy, Debug)]
pub struct AttentionInputs<'a> {
    /// Token-major `[token][head][qk_feature]`.
    pub query: &'a [f32],
    /// Token-major `[token][head][qk_feature]`.
    pub key: &'a [f32],
    /// Token-major `[token][head][value_lane]`.
    pub value: &'a [f32],
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttentionOutput {
    /// Requested-token-major `[requested_token][head][value_lane]`.
    pub values: Vec<f32>,
    /// Requested-token-major `[requested_token][head]`.
    pub logsumexp: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterpreterError {
    InvalidWorkstream(WorkstreamError),
    QueryInputLength { expected: usize, actual: usize },
    KeyInputLength { expected: usize, actual: usize },
    ValueInputLength { expected: usize, actual: usize },
    MissingScore,
    MissingSegmentStatistics,
    MissingRunningState,
    NonFiniteNormalization,
}

impl fmt::Display for InterpreterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for InterpreterError {}

impl From<WorkstreamError> for InterpreterError {
    fn from(value: WorkstreamError) -> Self {
        Self::InvalidWorkstream(value)
    }
}

#[derive(Clone, Copy, Debug)]
struct RunningState {
    maximum: f32,
    sum: f32,
}

impl AttentionWorkstream {
    /// Execute the semantic event stream against canonical token-major Q/K/V.
    ///
    /// This is a correctness interpreter, not a performance implementation.
    pub fn interpret_token_major(
        &self,
        inputs: AttentionInputs<'_>,
    ) -> Result<AttentionOutput, InterpreterError> {
        self.validate()?;
        validate_input_lengths(self, inputs)?;

        let spec = self.spec;
        let requested_tokens = spec.requested_queries.len() as usize;
        let heads = spec.heads.get() as usize;
        let value_lanes = spec.value_lanes.get() as usize;
        let mut output = AttentionOutput {
            values: vec![0.0; requested_tokens * heads * value_lanes],
            logsumexp: vec![0.0; requested_tokens * heads],
        };
        let mut scores = BTreeMap::<(u32, u32, u32, u32), f32>::new();
        let mut segment_statistics = BTreeMap::<(u32, u32, u32, u32), RunningState>::new();
        let mut segment_values = BTreeMap::<(u32, u32, u32, u32, u32), f32>::new();
        let mut running_statistics = BTreeMap::<(u32, u32, u32), RunningState>::new();
        let mut running_values = BTreeMap::<(u32, u32, u32, u32), f32>::new();
        let scale = 1.0 / (spec.qk_features.get() as f32).sqrt();

        for event in self.events.iter() {
            match event.operation {
                Operation::Boundary {
                    region: TimingRegion::ResidentKernel,
                    edge: RegionEdge::Begin | RegionEdge::End,
                } => {}
                Operation::QkTile {
                    head,
                    chunk,
                    query_panel,
                    source_tile,
                    mask: ScoreMask::Causal,
                    ..
                } => {
                    for query in indices(query_panel) {
                        for source in indices(source_tile) {
                            let score = if query < spec.kv_end.get() && source <= query {
                                dot_query_key(self, inputs, query, source, head.get()) * scale
                            } else {
                                f32::NEG_INFINITY
                            };
                            scores.insert((chunk.id.get(), head.get(), query, source), score);
                        }
                    }
                }
                Operation::SegmentSoftmax {
                    head,
                    chunk,
                    source_page,
                    mask: ScoreMask::Causal,
                } => {
                    for query in indices(chunk.physical_queries) {
                        let mut maximum = f32::NEG_INFINITY;
                        for source in indices(source_page) {
                            let score = *scores
                                .get(&(chunk.id.get(), head.get(), query, source))
                                .ok_or(InterpreterError::MissingScore)?;
                            maximum = maximum.max(score);
                        }
                        if !maximum.is_finite() {
                            segment_statistics.insert(
                                (chunk.id.get(), head.get(), query, source_page.start().get()),
                                RunningState { maximum, sum: 0.0 },
                            );
                            continue;
                        }
                        let mut sum = 0.0;
                        for source in indices(source_page) {
                            let score = scores
                                .get_mut(&(chunk.id.get(), head.get(), query, source))
                                .ok_or(InterpreterError::MissingScore)?;
                            *score = (*score - maximum).exp();
                            sum += *score;
                        }
                        segment_statistics.insert(
                            (chunk.id.get(), head.get(), query, source_page.start().get()),
                            RunningState { maximum, sum },
                        );
                    }
                }
                Operation::PvTile {
                    head,
                    chunk,
                    query_panel,
                    source_page,
                    source_tile,
                    value_lanes,
                    ..
                } => {
                    for query in indices(query_panel) {
                        for lane in value_lanes.start().get()..value_lanes.end().get() {
                            let mut partial = 0.0;
                            for source in indices(source_tile) {
                                let weight = *scores
                                    .get(&(chunk.id.get(), head.get(), query, source))
                                    .ok_or(InterpreterError::MissingScore)?;
                                partial +=
                                    weight * input_value(self, inputs, source, head.get(), lane);
                            }
                            *segment_values
                                .entry((
                                    chunk.id.get(),
                                    head.get(),
                                    query,
                                    source_page.start().get(),
                                    lane,
                                ))
                                .or_default() += partial;
                        }
                    }
                }
                Operation::MergeOnline {
                    head,
                    chunk,
                    source_page,
                } => {
                    for query in indices(chunk.physical_queries) {
                        let segment = *segment_statistics
                            .get(&(chunk.id.get(), head.get(), query, source_page.start().get()))
                            .ok_or(InterpreterError::MissingSegmentStatistics)?;
                        if segment.sum == 0.0 {
                            continue;
                        }
                        match running_statistics
                            .get(&(chunk.id.get(), head.get(), query))
                            .copied()
                        {
                            None => {
                                running_statistics
                                    .insert((chunk.id.get(), head.get(), query), segment);
                                for lane in 0..spec.value_lanes.get() {
                                    let value = *segment_values
                                        .get(&(
                                            chunk.id.get(),
                                            head.get(),
                                            query,
                                            source_page.start().get(),
                                            lane,
                                        ))
                                        .unwrap_or(&0.0);
                                    running_values
                                        .insert((chunk.id.get(), head.get(), query, lane), value);
                                }
                            }
                            Some(running) => {
                                let maximum = running.maximum.max(segment.maximum);
                                let left_scale = (running.maximum - maximum).exp();
                                let right_scale = (segment.maximum - maximum).exp();
                                running_statistics.insert(
                                    (chunk.id.get(), head.get(), query),
                                    RunningState {
                                        maximum,
                                        sum: running.sum * left_scale + segment.sum * right_scale,
                                    },
                                );
                                for lane in 0..spec.value_lanes.get() {
                                    let left = running_values
                                        .get(&(chunk.id.get(), head.get(), query, lane))
                                        .copied()
                                        .unwrap_or(0.0);
                                    let right = segment_values
                                        .get(&(
                                            chunk.id.get(),
                                            head.get(),
                                            query,
                                            source_page.start().get(),
                                            lane,
                                        ))
                                        .copied()
                                        .unwrap_or(0.0);
                                    running_values.insert(
                                        (chunk.id.get(), head.get(), query, lane),
                                        left * left_scale + right * right_scale,
                                    );
                                }
                            }
                        }
                    }
                }
                Operation::Normalize { head, chunk } => {
                    for query in indices(chunk.requested_queries) {
                        let running = *running_statistics
                            .get(&(chunk.id.get(), head.get(), query))
                            .ok_or(InterpreterError::MissingRunningState)?;
                        if !(running.sum > 0.0 && running.maximum.is_finite()) {
                            return Err(InterpreterError::NonFiniteNormalization);
                        }
                        let requested_query =
                            (query - spec.requested_queries.start().get()) as usize;
                        let lse_index = requested_query * heads + head.get() as usize;
                        output.logsumexp[lse_index] = running.maximum + running.sum.ln();
                        let inverse = running.sum.recip();
                        for lane in 0..spec.value_lanes.get() {
                            let destination = (lse_index * value_lanes) + lane as usize;
                            let numerator = running_values
                                .get(&(chunk.id.get(), head.get(), query, lane))
                                .copied()
                                .ok_or(InterpreterError::MissingRunningState)?;
                            output.values[destination] = numerator * inverse;
                        }
                    }
                }
            }
        }
        Ok(output)
    }
}

fn validate_input_lengths(
    workstream: &AttentionWorkstream,
    inputs: AttentionInputs<'_>,
) -> Result<(), InterpreterError> {
    let spec = workstream.spec;
    let tokens = spec.kv_end.get() as usize;
    let heads = spec.heads.get() as usize;
    let qk_features = spec.qk_features.get() as usize;
    let value_lanes = spec.value_lanes.get() as usize;
    let expected_qk = tokens * heads * qk_features;
    let expected_value = tokens * heads * value_lanes;
    if inputs.query.len() != expected_qk {
        return Err(InterpreterError::QueryInputLength {
            expected: expected_qk,
            actual: inputs.query.len(),
        });
    }
    if inputs.key.len() != expected_qk {
        return Err(InterpreterError::KeyInputLength {
            expected: expected_qk,
            actual: inputs.key.len(),
        });
    }
    if inputs.value.len() != expected_value {
        return Err(InterpreterError::ValueInputLength {
            expected: expected_value,
            actual: inputs.value.len(),
        });
    }
    Ok(())
}

fn dot_query_key(
    workstream: &AttentionWorkstream,
    inputs: AttentionInputs<'_>,
    query: u32,
    source: u32,
    head: u32,
) -> f32 {
    let spec = workstream.spec;
    let heads = spec.heads.get() as usize;
    let features = spec.qk_features.get() as usize;
    let query_base = (query as usize * heads + head as usize) * features;
    let key_base = (source as usize * heads + head as usize) * features;
    inputs.query[query_base..query_base + features]
        .iter()
        .zip(&inputs.key[key_base..key_base + features])
        .map(|(&left, &right)| left * right)
        .sum()
}

fn input_value(
    workstream: &AttentionWorkstream,
    inputs: AttentionInputs<'_>,
    source: u32,
    head: u32,
    lane: u32,
) -> f32 {
    let spec = workstream.spec;
    let heads = spec.heads.get() as usize;
    let lanes = spec.value_lanes.get() as usize;
    inputs.value[(source as usize * heads + head as usize) * lanes + lane as usize]
}

fn indices(range: TokenRange) -> std::ops::Range<u32> {
    range.start().get()..range.end().get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_workstream::{
        CausalDenseSpec, FeatureCount, HeadCount, PageSize, QueryTileSize, StaticPagedGeometry,
        TokenIndex, TokenRange, ValueLaneCount,
    };

    fn make_spec(tokens: u32, heads: u32, features: u32, values: u32) -> CausalDenseSpec {
        CausalDenseSpec::new(
            HeadCount::new(heads).unwrap(),
            TokenRange::new(TokenIndex::new(0), TokenIndex::new(tokens)).unwrap(),
            TokenIndex::new(tokens),
            FeatureCount::new(features).unwrap(),
            ValueLaneCount::new(values).unwrap(),
            StaticPagedGeometry::cpu_mr6_nr16(
                QueryTileSize::new(96).unwrap(),
                PageSize::new(29).unwrap(),
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn fixture(spec: CausalDenseSpec) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let qk_len = spec.kv_end.get() * spec.heads.get() * spec.qk_features.get();
        let value_len = spec.kv_end.get() * spec.heads.get() * spec.value_lanes.get();
        let query = (0..qk_len)
            .map(|index| ((index * 17 + 3) % 29) as f32 / 17.0 - 0.7)
            .collect();
        let key = (0..qk_len)
            .map(|index| ((index * 11 + 5) % 31) as f32 / 19.0 - 0.8)
            .collect();
        let value = (0..value_len)
            .map(|index| ((index * 7 + 2) % 23) as f32 / 13.0 - 0.6)
            .collect();
        (query, key, value)
    }

    #[test]
    fn interpreter_matches_independent_scalar_causal_oracle() {
        for tokens in [1, 5, 17, 29, 30, 97] {
            let spec = make_spec(tokens, 2, 7, 11);
            let workstream = AttentionWorkstream::generate(spec).unwrap();
            let (query, key, value) = fixture(spec);
            let actual = workstream
                .interpret_token_major(AttentionInputs {
                    query: &query,
                    key: &key,
                    value: &value,
                })
                .unwrap();
            let expected = scalar_causal(spec, &query, &key, &value);
            for (index, (&left, &right)) in actual.values.iter().zip(&expected.values).enumerate() {
                assert!(
                    (left - right).abs() < 2.0e-5,
                    "tokens={tokens} output[{index}] actual={left} expected={right}"
                );
            }
            for (index, (&left, &right)) in
                actual.logsumexp.iter().zip(&expected.logsumexp).enumerate()
            {
                assert!(
                    (left - right).abs() < 2.0e-5,
                    "tokens={tokens} lse[{index}] actual={left} expected={right}"
                );
            }
        }
    }

    fn scalar_causal(
        spec: CausalDenseSpec,
        query: &[f32],
        key: &[f32],
        value: &[f32],
    ) -> AttentionOutput {
        let tokens = spec.kv_end.get() as usize;
        let heads = spec.heads.get() as usize;
        let features = spec.qk_features.get() as usize;
        let lanes = spec.value_lanes.get() as usize;
        let scale = 1.0 / (features as f32).sqrt();
        let mut output = AttentionOutput {
            values: vec![0.0; tokens * heads * lanes],
            logsumexp: vec![0.0; tokens * heads],
        };
        for target in 0..tokens {
            for head in 0..heads {
                let mut scores = Vec::with_capacity(target + 1);
                for source in 0..=target {
                    let q = (target * heads + head) * features;
                    let k = (source * heads + head) * features;
                    let dot: f32 = query[q..q + features]
                        .iter()
                        .zip(&key[k..k + features])
                        .map(|(&left, &right)| left * right)
                        .sum();
                    scores.push(dot * scale);
                }
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let denominator: f32 = scores
                    .iter_mut()
                    .map(|score| {
                        *score = (*score - maximum).exp();
                        *score
                    })
                    .sum();
                let row = (target * heads + head) * lanes;
                for (source, weight) in scores.into_iter().enumerate() {
                    let v = (source * heads + head) * lanes;
                    for lane in 0..lanes {
                        output.values[row + lane] += weight * value[v + lane];
                    }
                }
                for lane in 0..lanes {
                    output.values[row + lane] /= denominator;
                }
                output.logsumexp[target * heads + head] = maximum + denominator.ln();
            }
        }
        output
    }
}
