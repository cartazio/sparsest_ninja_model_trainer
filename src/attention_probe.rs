//! Exact row-level attention diagnostics for compressibility experiments.
//! The probe is opt-in and observes an already-computed causal probability row.

pub const TOP_KS: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[derive(Clone, Debug)]
pub struct RowMetrics {
    pub entropy: f64,
    pub entropy_support: f64,
    pub participation_support: f64,
    pub max_probability: f64,
    pub coherence: f64,
    pub top_mass: [f64; TOP_KS.len()],
    pub octave_mass: Vec<f64>,
    pub haar_detail_energy: f64,
    pub haar_k90: usize,
    pub haar_k95: usize,
    pub haar_k99: usize,
}

#[derive(Clone, Copy, Debug)]
struct HaarDetail {
    first: usize,
    middle: usize,
    end: usize,
    coefficient: f64,
}

/// Exact rectilinear interval-tree basis. Each node uses weighted Helmert
/// contrasts among 2..=fanout adjacent real children. No padded child or cleanup
/// trailer exists, and every length-N tree has one DC plus N-1 details.
fn interval_tree(probabilities: &[f32], fanout: usize) -> (f64, Vec<HaarDetail>) {
    fn visit(
        probabilities: &[f32],
        first: usize,
        end: usize,
        fanout: usize,
        details: &mut Vec<HaarDetail>,
    ) -> f64 {
        if end - first == 1 {
            return probabilities[first] as f64;
        }
        let length = end - first;
        let children = fanout.min(length);
        let base = length / children;
        let extra = length % children;
        let extra_from = children - extra;
        let mut ranges = Vec::with_capacity(children);
        let mut cursor = first;
        for child in 0..children {
            let child_length = base + usize::from(child >= extra_from);
            ranges.push((cursor, cursor + child_length));
            cursor += child_length;
        }
        debug_assert_eq!(cursor, end);

        let means: Vec<f64> = ranges
            .iter()
            .map(|&(child_first, child_end)| {
                visit(probabilities, child_first, child_end, fanout, details)
            })
            .collect();
        let mut prefix_weight = (ranges[0].1 - ranges[0].0) as f64;
        let mut prefix_mean = means[0];
        for child in 1..children {
            let middle = ranges[child].0;
            let child_end = ranges[child].1;
            let child_weight = (child_end - middle) as f64;
            let total = prefix_weight + child_weight;
            details.push(HaarDetail {
                first,
                middle,
                end: child_end,
                coefficient: (prefix_weight * child_weight / total).sqrt()
                    * (prefix_mean - means[child]),
            });
            prefix_mean = (prefix_weight * prefix_mean + child_weight * means[child]) / total;
            prefix_weight = total;
        }
        prefix_mean
    }

    assert!(fanout >= 2, "interval-tree fanout must be at least two");
    let mut details = Vec::with_capacity(probabilities.len().saturating_sub(1));
    let mean = visit(probabilities, 0, probabilities.len(), fanout, &mut details);
    debug_assert_eq!(details.len(), probabilities.len() - 1);
    (mean, details)
}

const MIXED_E_TERNARY_FRACTION: f64 = 0.756_792_171_024_976_8;

fn mixed_e_fanout(first: usize, end: usize, depth: usize) -> usize {
    if end - first < 3 {
        return 2;
    }
    let mut value = (first as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (end as u64).wrapping_mul(0xd1b5_4a32_d192_ed03)
        ^ (depth as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^= value >> 31;
    let unit = value as f64 / (u64::MAX as f64 + 1.0);
    if unit < MIXED_E_TERNARY_FRACTION {
        3
    } else {
        2
    }
}

fn weighted_ranges(
    prefix_weight: &[f64],
    first: usize,
    end: usize,
    children: usize,
) -> Vec<(usize, usize)> {
    let total = prefix_weight[end] - prefix_weight[first];
    if total <= f64::EPSILON {
        let length = end - first;
        let base = length / children;
        let extra = length % children;
        let extra_from = children - extra;
        let mut cursor = first;
        return (0..children)
            .map(|child| {
                let child_length = base + usize::from(child >= extra_from);
                let range = (cursor, cursor + child_length);
                cursor += child_length;
                range
            })
            .collect();
    }

    let mut ranges = Vec::with_capacity(children);
    let mut cursor = first;
    for split in 1..children {
        let target = total * split as f64 / children as f64;
        let latest = end - (children - split);
        let mut best = cursor + 1;
        let mut best_error = f64::INFINITY;
        for candidate in (cursor + 1)..=latest {
            let cumulative = prefix_weight[candidate] - prefix_weight[first];
            let error = (cumulative - target).abs();
            if error < best_error {
                best = candidate;
                best_error = error;
            }
        }
        ranges.push((cursor, best));
        cursor = best;
    }
    ranges.push((cursor, end));
    ranges
}

/// Exact mixed 2/3 ordered basis whose interval cuts approximately equalize a
/// caller-supplied importance measure. Importance affects topology only; the
/// coefficients still encode the exact probability row.
fn weighted_mixed_interval_tree(
    probabilities: &[f32],
    importance: &[f64],
) -> (f64, Vec<HaarDetail>) {
    fn visit(
        probabilities: &[f32],
        prefix_weight: &[f64],
        first: usize,
        end: usize,
        depth: usize,
        details: &mut Vec<HaarDetail>,
    ) -> f64 {
        if end - first == 1 {
            return probabilities[first] as f64;
        }
        let children = mixed_e_fanout(first, end, depth).min(end - first);
        let ranges = weighted_ranges(prefix_weight, first, end, children);
        let means: Vec<f64> = ranges
            .iter()
            .map(|&(child_first, child_end)| {
                visit(
                    probabilities,
                    prefix_weight,
                    child_first,
                    child_end,
                    depth + 1,
                    details,
                )
            })
            .collect();
        let mut prefix_count = (ranges[0].1 - ranges[0].0) as f64;
        let mut prefix_mean = means[0];
        for child in 1..children {
            let middle = ranges[child].0;
            let child_end = ranges[child].1;
            let child_count = (child_end - middle) as f64;
            let total = prefix_count + child_count;
            details.push(HaarDetail {
                first,
                middle,
                end: child_end,
                coefficient: (prefix_count * child_count / total).sqrt()
                    * (prefix_mean - means[child]),
            });
            prefix_mean = (prefix_count * prefix_mean + child_count * means[child]) / total;
            prefix_count = total;
        }
        prefix_mean
    }

    assert_eq!(probabilities.len(), importance.len());
    assert!(importance
        .iter()
        .all(|weight| weight.is_finite() && *weight >= 0.0));
    let mut prefix_weight = Vec::with_capacity(importance.len() + 1);
    prefix_weight.push(0.0);
    for &weight in importance {
        prefix_weight.push(prefix_weight.last().unwrap() + weight);
    }
    let mut details = Vec::with_capacity(probabilities.len().saturating_sub(1));
    let mean = visit(
        probabilities,
        &prefix_weight,
        0,
        probabilities.len(),
        0,
        &mut details,
    );
    debug_assert_eq!(details.len(), probabilities.len() - 1);
    (mean, details)
}

fn haar_detail_coefficients(probabilities: &[f32]) -> Vec<f64> {
    interval_tree(probabilities, 2)
        .1
        .into_iter()
        .map(|detail| detail.coefficient)
        .collect()
}

fn project_probability(raw: &[f64], support: usize) -> (Vec<f32>, f64) {
    let negative_mass = raw[..support]
        .iter()
        .filter(|x| **x < 0.0)
        .map(|x| -*x)
        .sum::<f64>()
        .max(0.0);
    let sum: f64 = raw[..support].iter().map(|x| x.max(0.0)).sum();
    assert!(
        sum > 0.0,
        "attention reconstruction lost all nonnegative mass"
    );
    let probabilities = raw[..support]
        .iter()
        .map(|x| (x.max(0.0) / sum) as f32)
        .collect();
    (probabilities, negative_mass)
}

pub fn reconstruct_interval_tree(
    probabilities: &[f32],
    budget: usize,
    fanout: usize,
) -> (Vec<f32>, f64) {
    assert!(
        budget > 0,
        "attention reconstruction budget must be positive"
    );
    let (mean, details) = interval_tree(probabilities, fanout);
    reconstruct_from_tree(probabilities.len(), budget, mean, &details)
}

fn reconstruct_from_tree(
    support: usize,
    budget: usize,
    mean: f64,
    details: &[HaarDetail],
) -> (Vec<f32>, f64) {
    let keep_details = budget.saturating_sub(1).min(details.len());
    let mut detail_order: Vec<usize> = (0..details.len()).collect();
    detail_order.sort_by(|&a, &b| {
        details[b]
            .coefficient
            .abs()
            .partial_cmp(&details[a].coefficient.abs())
            .unwrap()
            .then_with(|| a.cmp(&b))
    });
    let mut raw = vec![mean; support];
    for &index in &detail_order[..keep_details] {
        let detail = details[index];
        let left = (detail.middle - detail.first) as f64;
        let right = (detail.end - detail.middle) as f64;
        let total = left + right;
        let left_delta = detail.coefficient * (right / (left * total)).sqrt();
        let right_delta = -detail.coefficient * (left / (right * total)).sqrt();
        for value in &mut raw[detail.first..detail.middle] {
            *value += left_delta;
        }
        for value in &mut raw[detail.middle..detail.end] {
            *value += right_delta;
        }
    }
    project_probability(&raw, support)
}

pub fn reconstruct_weighted_mixed_tree(
    probabilities: &[f32],
    budget: usize,
    importance: &[f64],
) -> (Vec<f32>, f64) {
    assert!(
        budget > 0,
        "attention reconstruction budget must be positive"
    );
    let (mean, details) = weighted_mixed_interval_tree(probabilities, importance);
    reconstruct_from_tree(probabilities.len(), budget, mean, &details)
}

pub fn reconstruct_haar(probabilities: &[f32], budget: usize) -> (Vec<f32>, f64) {
    reconstruct_interval_tree(probabilities, budget, 2)
}

/// Preserve exact attention inside the causal frontier microsegment and spend
/// the remaining scalar budget on the far field's interval-tree coordinates.
pub fn reconstruct_local_interval_tree(
    probabilities: &[f32],
    budget: usize,
    local_width: usize,
    fanout: usize,
) -> (Vec<f32>, f64) {
    assert!(local_width > 0, "local microsegment width must be positive");
    let local = local_width.min(probabilities.len());
    if local == probabilities.len() {
        return (probabilities.to_vec(), 0.0);
    }
    assert!(
        budget > local,
        "local-tree budget needs exact local values plus at least one far-field DC"
    );
    let far_end = probabilities.len() - local;
    let far_mass: f64 = probabilities[..far_end].iter().map(|&x| x as f64).sum();
    let far_normalized: Vec<f32> = probabilities[..far_end]
        .iter()
        .map(|&x| (x as f64 / far_mass) as f32)
        .collect();
    let (far, negative_mass) = reconstruct_interval_tree(&far_normalized, budget - local, fanout);
    let mut result = Vec::with_capacity(probabilities.len());
    result.extend(far.into_iter().map(|x| (x as f64 * far_mass) as f32));
    result.extend_from_slice(&probabilities[far_end..]);
    (result, negative_mass * far_mass)
}

fn retained_support(probabilities: &[f32], indices: &[usize]) -> Vec<f32> {
    let mut result = vec![0.0f32; probabilities.len()];
    let mass: f64 = indices
        .iter()
        .map(|&index| probabilities[index] as f64)
        .sum();
    assert!(mass > 0.0, "retained attention support has zero mass");
    for &index in indices {
        result[index] = (probabilities[index] as f64 / mass) as f32;
    }
    result
}

pub fn reconstruct_top_k(probabilities: &[f32], budget: usize) -> Vec<f32> {
    let keep = budget.min(probabilities.len()).max(1);
    let mut order: Vec<usize> = (0..probabilities.len()).collect();
    order.sort_by(|&a, &b| {
        probabilities[b]
            .partial_cmp(&probabilities[a])
            .unwrap()
            .then_with(|| a.cmp(&b))
    });
    retained_support(probabilities, &order[..keep])
}

pub fn reconstruct_local(probabilities: &[f32], budget: usize) -> Vec<f32> {
    let keep = budget.min(probabilities.len()).max(1);
    let first = probabilities.len() - keep;
    retained_support(
        probabilities,
        &(first..probabilities.len()).collect::<Vec<_>>(),
    )
}

pub fn reconstruct_random<F>(probabilities: &[f32], budget: usize, mut uniform_below: F) -> Vec<f32>
where
    F: FnMut(usize) -> usize,
{
    let keep = budget.min(probabilities.len()).max(1);
    let mut order: Vec<usize> = (0..probabilities.len()).collect();
    for i in 0..keep {
        let offset = uniform_below(probabilities.len() - i);
        assert!(
            offset < probabilities.len() - i,
            "random control draw is out of range"
        );
        order.swap(i, i + offset);
    }
    retained_support(probabilities, &order[..keep])
}

pub fn value_residual_importance(
    probabilities: &[f32],
    values: &[f32],
    value_width: usize,
) -> Vec<f64> {
    assert_eq!(values.len(), probabilities.len() * value_width);
    let mut output = vec![0.0f64; value_width];
    for (row, &probability) in values.chunks_exact(value_width).zip(probabilities) {
        for (out, &value) in output.iter_mut().zip(row) {
            *out += probability as f64 * value as f64;
        }
    }
    values
        .chunks_exact(value_width)
        .zip(probabilities)
        .map(|(row, &probability)| {
            let residual_norm = row
                .iter()
                .zip(&output)
                .map(|(&value, mean)| {
                    let difference = value as f64 - mean;
                    difference * difference
                })
                .sum::<f64>()
                .sqrt();
            probability as f64 * residual_norm
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct ReconstructionMetrics {
    pub probability_l1: f64,
    pub probability_relative_l2: f64,
    pub output_relative_l2: f64,
    pub score_gradient_relative_l2: f64,
}

fn relative_l2(reference: &[f64], approximation: &[f64]) -> f64 {
    let numerator: f64 = reference
        .iter()
        .zip(approximation)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let denominator: f64 = reference.iter().map(|x| x * x).sum();
    if denominator <= f64::EPSILON {
        numerator.sqrt()
    } else {
        (numerator / denominator).sqrt()
    }
}

pub fn compare_reconstruction(
    probabilities: &[f32],
    approximation: &[f32],
    values: &[f32],
    value_width: usize,
    upstream: &[f32],
) -> ReconstructionMetrics {
    assert_eq!(probabilities.len(), approximation.len());
    assert_eq!(values.len(), probabilities.len() * value_width);
    assert_eq!(upstream.len(), value_width);

    let probability_reference: Vec<f64> = probabilities.iter().map(|&x| x as f64).collect();
    let probability_approximation: Vec<f64> = approximation.iter().map(|&x| x as f64).collect();
    let probability_l1 = probability_reference
        .iter()
        .zip(&probability_approximation)
        .map(|(a, b)| (a - b).abs())
        .sum();

    let weighted_output = |weights: &[f32]| -> Vec<f64> {
        let mut output = vec![0.0f64; value_width];
        for (row, &weight) in values.chunks_exact(value_width).zip(weights) {
            for (out, &value) in output.iter_mut().zip(row) {
                *out += weight as f64 * value as f64;
            }
        }
        output
    };
    let exact_output = weighted_output(probabilities);
    let approximate_output = weighted_output(approximation);
    let upstream: Vec<f64> = upstream.iter().map(|&x| x as f64).collect();
    let exact_baseline: f64 = exact_output.iter().zip(&upstream).map(|(a, b)| a * b).sum();
    let approximate_baseline: f64 = approximate_output
        .iter()
        .zip(&upstream)
        .map(|(a, b)| a * b)
        .sum();
    let score_gradient = |weights: &[f32], baseline: f64| -> Vec<f64> {
        values
            .chunks_exact(value_width)
            .zip(weights)
            .map(|(row, &weight)| {
                let directional_value: f64 =
                    row.iter().zip(&upstream).map(|(&a, b)| a as f64 * b).sum();
                weight as f64 * (directional_value - baseline)
            })
            .collect()
    };
    let exact_gradient = score_gradient(probabilities, exact_baseline);
    let approximate_gradient = score_gradient(approximation, approximate_baseline);

    ReconstructionMetrics {
        probability_l1,
        probability_relative_l2: relative_l2(&probability_reference, &probability_approximation),
        output_relative_l2: relative_l2(&exact_output, &approximate_output),
        score_gradient_relative_l2: relative_l2(&exact_gradient, &approximate_gradient),
    }
}

pub fn reconstruction_header() -> &'static str {
    "ATTN_RECON\tschema\tlayer\thead\tquery\tfirst\tsupport\tmethod\tbudget\tnegative_mass_pre_projection\tprobability_l1\tprobability_relative_l2\toutput_relative_l2\tscore_gradient_relative_l2"
}

pub fn reconstruction_record(
    layer: usize,
    head: usize,
    query: usize,
    first: usize,
    method: &str,
    budget: usize,
    negative_mass: f64,
    metrics: ReconstructionMetrics,
) -> String {
    format!(
        "ATTN_RECON\t1\t{layer}\t{head}\t{query}\t{first}\t{}\t{method}\t{budget}\t{negative_mass:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}",
        query + 1 - first,
        metrics.probability_l1,
        metrics.probability_relative_l2,
        metrics.output_relative_l2,
        metrics.score_gradient_relative_l2,
    )
}

fn coefficients_for_energy(sorted_energy: &[f64], total: f64, fraction: f64) -> usize {
    if total <= f64::EPSILON {
        return 0;
    }
    let target = fraction * total;
    let mut cumulative = 0.0;
    for (index, &energy) in sorted_energy.iter().enumerate() {
        cumulative += energy;
        if cumulative >= target {
            return index + 1;
        }
    }
    sorted_energy.len()
}

pub fn analyze(probabilities: &[f32]) -> RowMetrics {
    assert!(
        !probabilities.is_empty(),
        "attention probe requires a nonempty row"
    );
    assert!(
        probabilities.iter().all(|p| p.is_finite() && *p >= 0.0),
        "attention probabilities must be finite and nonnegative"
    );

    let mut descending: Vec<f64> = probabilities.iter().map(|&p| p as f64).collect();
    descending.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let sum: f64 = descending.iter().sum();
    assert!(
        (sum - 1.0).abs() <= 2.0e-4,
        "attention probability row must sum to one (got {sum})"
    );

    let entropy = descending
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum();
    let sum_squares: f64 = descending.iter().map(|p| p * p).sum();
    let max_probability = descending[0];
    let mut top_mass = [0.0f64; TOP_KS.len()];
    let mut cumulative = 0.0;
    let mut next_k = 0usize;
    for (index, &p) in descending.iter().enumerate() {
        cumulative += p;
        while next_k < TOP_KS.len() && index + 1 == TOP_KS[next_k].min(descending.len()) {
            top_mass[next_k] = cumulative;
            next_k += 1;
        }
    }
    while next_k < TOP_KS.len() {
        top_mass[next_k] = cumulative;
        next_k += 1;
    }

    // Causal-distance bins: {0}, {1}, {2,3}, {4..7}, ... from newest to oldest.
    let mut octave_mass = vec![0.0f64; 1 + usize::BITS as usize];
    let newest = probabilities.len() - 1;
    for (position, &p) in probabilities.iter().enumerate() {
        let distance = newest - position;
        let bin = if distance == 0 {
            0
        } else {
            1 + (usize::BITS - 1 - distance.leading_zeros()) as usize
        };
        octave_mass[bin] += p as f64;
    }
    while octave_mass.last() == Some(&0.0) {
        octave_mass.pop();
    }

    let coefficients = haar_detail_coefficients(probabilities);
    let mut detail_energy: Vec<f64> = coefficients.iter().map(|c| c * c).collect();
    let haar_detail_energy: f64 = detail_energy.iter().sum();
    detail_energy.sort_by(|a, b| b.partial_cmp(a).unwrap());

    RowMetrics {
        entropy,
        entropy_support: entropy.exp(),
        participation_support: 1.0 / sum_squares,
        max_probability,
        coherence: probabilities.len() as f64 * max_probability,
        top_mass,
        octave_mass,
        haar_detail_energy,
        haar_k90: coefficients_for_energy(&detail_energy, haar_detail_energy, 0.90),
        haar_k95: coefficients_for_energy(&detail_energy, haar_detail_energy, 0.95),
        haar_k99: coefficients_for_energy(&detail_energy, haar_detail_energy, 0.99),
    }
}

pub fn header() -> &'static str {
    "ATTN_PROBE\tschema\tlayer\thead\tquery\tfirst\tsupport\tentropy\tentropy_support\tparticipation_support\tmax_p\tcoherence\ttop_mass_k1_k2_k4_k8_k16_k32_k64_k128\toctave_mass_d0_d1_d2_3_etc\thaar_detail_energy\thaar_k90\thaar_k95\thaar_k99"
}

pub fn record(
    layer: usize,
    head: usize,
    query: usize,
    first: usize,
    metrics: &RowMetrics,
) -> String {
    let top_mass = metrics
        .top_mass
        .iter()
        .map(|x| format!("{x:.9e}"))
        .collect::<Vec<_>>()
        .join(",");
    let octave_mass = metrics
        .octave_mass
        .iter()
        .map(|x| format!("{x:.9e}"))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "ATTN_PROBE\t1\t{layer}\t{head}\t{query}\t{first}\t{}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{}\t{}\t{:.9e}\t{}\t{}\t{}",
        query + 1 - first,
        metrics.entropy,
        metrics.entropy_support,
        metrics.participation_support,
        metrics.max_probability,
        metrics.coherence,
        top_mass,
        octave_mass,
        metrics.haar_detail_energy,
        metrics.haar_k90,
        metrics.haar_k95,
        metrics.haar_k99,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_power_of_two_row_has_no_haar_detail_energy() {
        let metrics = analyze(&[0.125; 8]);
        assert!((metrics.entropy_support - 8.0).abs() < 1.0e-12);
        assert!((metrics.participation_support - 8.0).abs() < 1.0e-12);
        assert!((metrics.coherence - 1.0).abs() < 1.0e-12);
        assert!(metrics.haar_detail_energy < 1.0e-30);
        assert_eq!(
            (metrics.haar_k90, metrics.haar_k95, metrics.haar_k99),
            (0, 0, 0)
        );
        assert!((metrics.octave_mass.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn recent_delta_is_maximally_coherent_and_top_one_compressible() {
        let metrics = analyze(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(metrics.entropy_support, 1.0);
        assert_eq!(metrics.participation_support, 1.0);
        assert_eq!(metrics.coherence, 8.0);
        assert_eq!(metrics.top_mass, [1.0; TOP_KS.len()]);
        assert_eq!(metrics.octave_mass[0], 1.0);
        assert!(metrics.haar_detail_energy > 0.0);
    }

    #[test]
    fn full_haar_budget_round_trips_prime_length_row_without_padding() {
        let probabilities = [0.05, 0.1, 0.15, 0.2, 0.5];
        let (reconstructed, negative_mass) = reconstruct_haar(&probabilities, 5);
        assert!(negative_mass < 1.0e-12);
        for (a, b) in probabilities.iter().zip(reconstructed) {
            assert!((*a - b).abs() < 1.0e-6, "{a} != {b}");
        }
    }

    #[test]
    fn every_fanout_round_trips_prime_length_without_padding() {
        let probabilities = [0.03, 0.07, 0.11, 0.13, 0.17, 0.19, 0.3];
        for fanout in [2, 3, 4, 7] {
            let (reconstructed, negative_mass) =
                reconstruct_interval_tree(&probabilities, probabilities.len(), fanout);
            assert!(negative_mass < 1.0e-12, "fanout={fanout}");
            for (a, b) in probabilities.iter().zip(reconstructed) {
                assert!((*a - b).abs() < 1.0e-6, "fanout={fanout}: {a} != {b}");
            }
        }
    }

    #[test]
    fn local_tree_preserves_microsegment_exactly() {
        let probabilities = [0.03, 0.07, 0.11, 0.13, 0.17, 0.19, 0.3];
        let (reconstructed, _) = reconstruct_local_interval_tree(&probabilities, 5, 3, 3);
        assert_eq!(&reconstructed[4..], &probabilities[4..]);
        assert!((reconstructed.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn weighted_mixed_tree_round_trips_prime_length_for_distinct_importance() {
        let probabilities = [0.03, 0.07, 0.11, 0.13, 0.17, 0.19, 0.3];
        for importance in [
            vec![1.0; probabilities.len()],
            probabilities.iter().map(|&x| x as f64).collect(),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 9.0, 0.0],
        ] {
            let (reconstructed, negative_mass) =
                reconstruct_weighted_mixed_tree(&probabilities, probabilities.len(), &importance);
            assert!(negative_mass < 1.0e-12);
            for (a, b) in probabilities.iter().zip(reconstructed) {
                assert!((*a - b).abs() < 1.0e-6, "{a} != {b}");
            }
        }
    }

    #[test]
    fn value_residual_importance_is_nonnegative_and_shape_correct() {
        let importance =
            value_residual_importance(&[0.2, 0.3, 0.5], &[1.0, 2.0, -1.0, 0.5, 3.0, -2.0], 2);
        assert_eq!(importance.len(), 3);
        assert!(importance
            .iter()
            .all(|weight| weight.is_finite() && *weight >= 0.0));
    }

    #[test]
    fn support_controls_are_normalized_and_distinct() {
        let probabilities = [0.05, 0.1, 0.15, 0.2, 0.5];
        let top = reconstruct_top_k(&probabilities, 2);
        let local = reconstruct_local(&probabilities, 2);
        let mut draws = [0usize, 2].into_iter();
        let random = reconstruct_random(&probabilities, 2, |_| draws.next().unwrap());
        for reconstruction in [&top, &local, &random] {
            assert!((reconstruction.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);
            assert_eq!(reconstruction.iter().filter(|x| **x > 0.0).count(), 2);
        }
        assert_ne!(top, random);
    }

    #[test]
    fn exact_reconstruction_has_zero_value_and_gradient_error() {
        let probabilities = [0.2, 0.3, 0.5];
        let values = [1.0, 2.0, -1.0, 0.5, 3.0, -2.0];
        let metrics =
            compare_reconstruction(&probabilities, &probabilities, &values, 2, &[0.25, -0.75]);
        assert_eq!(metrics.probability_l1, 0.0);
        assert_eq!(metrics.probability_relative_l2, 0.0);
        assert_eq!(metrics.output_relative_l2, 0.0);
        assert_eq!(metrics.score_gradient_relative_l2, 0.0);
    }
}
