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

fn haar_detail_coefficients(probabilities: &[f32]) -> Vec<f64> {
    let padded = probabilities.len().next_power_of_two();
    let mut work = vec![0.0f64; padded];
    for (dst, &src) in work.iter_mut().zip(probabilities) {
        *dst = src as f64;
    }
    let mut scratch = vec![0.0f64; padded];
    let inv_sqrt_two = 1.0 / 2.0f64.sqrt();
    let mut width = padded;
    while width > 1 {
        let half = width / 2;
        for i in 0..half {
            let a = work[2 * i];
            let b = work[2 * i + 1];
            scratch[i] = (a + b) * inv_sqrt_two;
            scratch[half + i] = (a - b) * inv_sqrt_two;
        }
        work[..width].copy_from_slice(&scratch[..width]);
        width = half;
    }
    work[1..].to_vec()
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
}
