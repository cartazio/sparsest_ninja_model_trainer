//! Random engines and experiment-root derivation beneath sampling semantics.

use crate::keccak::sha3_256;
use std::marker::PhantomData;

const DERIVATION_PROTOCOL: &[u8] = b"nightroad/rng/sha3-256/l64x128mix/v1";

/// A replayable experiment root. New experiments obtain this from system entropy;
/// recorded roots may be reused deliberately for exact replay or paired arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExperimentSeed(pub [u8; 32]);

impl ExperimentSeed {
    pub fn from_system_entropy() -> Result<Self, getrandom::Error> {
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes)?;
        Ok(Self(bytes))
    }

    /// Deterministic compatibility constructor for tests and recorded legacy seeds.
    /// This is not a source of fresh experimental entropy.
    pub fn from_u64(seed: u64) -> Self {
        let mut preimage = Vec::with_capacity(DERIVATION_PROTOCOL.len() + 8);
        preimage.extend_from_slice(DERIVATION_PROTOCOL);
        preimage.extend_from_slice(&seed.to_le_bytes());
        Self(sha3_256(&preimage))
    }

    pub fn stream<D: DomainTag>(self, logical_object: u64) -> Stream<D> {
        let words = derive_words(self, D::LABEL, logical_object);
        Stream {
            engine: L64X128Mix::from_words(words),
            domain: PhantomData,
        }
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
            bytes[index] = (hex_digit(pair[0])? << 4) | hex_digit(pair[1])?;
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

fn derive_words(root: ExperimentSeed, domain: &[u8], logical_object: u64) -> [u64; 4] {
    let mut preimage = Vec::with_capacity(
        DERIVATION_PROTOCOL.len() + root.0.len() + size_of::<u64>() * 2 + domain.len(),
    );
    preimage.extend_from_slice(DERIVATION_PROTOCOL);
    preimage.extend_from_slice(&root.0);
    preimage.extend_from_slice(&(domain.len() as u64).to_le_bytes());
    preimage.extend_from_slice(domain);
    preimage.extend_from_slice(&logical_object.to_le_bytes());
    let digest = sha3_256(&preimage);
    std::array::from_fn(|index| {
        u64::from_le_bytes(digest[index * 8..(index + 1) * 8].try_into().unwrap())
    })
}

mod sealed {
    pub trait Sealed {}
}

/// Compile-time tag for a disjoint random-consumer domain.
pub trait DomainTag: sealed::Sealed {
    const LABEL: &'static [u8];
}

pub mod domain {
    pub struct AttentionProbeControl;
    pub struct ProbeParameters;
    pub struct ProbeTrainingExamples;
    pub struct ProbeInitialEvaluation;
    pub struct ProbeFinalEvaluation;
    pub struct ScalarOrderingTopology;
    pub struct ScalarOrderingMeasurement;
    pub struct TokenAttentionTopology;
    pub struct TokenAttentionValues;
}

macro_rules! domain_tag {
    ($type:ty, $label:literal) => {
        impl sealed::Sealed for $type {}
        impl DomainTag for $type {
            const LABEL: &'static [u8] = $label;
        }
    };
}

domain_tag!(
    domain::AttentionProbeControl,
    b"attention-probe/random-support-control"
);
domain_tag!(domain::ProbeParameters, b"probe/parameters");
domain_tag!(domain::ProbeTrainingExamples, b"probe/training-examples");
domain_tag!(domain::ProbeInitialEvaluation, b"probe/initial-evaluation");
domain_tag!(domain::ProbeFinalEvaluation, b"probe/final-evaluation");
domain_tag!(domain::ScalarOrderingTopology, b"scalar-ordering/topology");
domain_tag!(
    domain::ScalarOrderingMeasurement,
    b"scalar-ordering/measurement"
);
domain_tag!(domain::TokenAttentionTopology, b"token-attention/topology");
domain_tag!(domain::TokenAttentionValues, b"token-attention/values");

/// A typed leaf stream. Sequential draws are local to one logical object.
pub struct Stream<D: DomainTag> {
    engine: L64X128Mix,
    domain: PhantomData<D>,
}

impl<D: DomainTag> Stream<D> {
    pub fn next_u64(&mut self) -> u64 {
        self.engine.next_u64()
    }

    pub fn next_f32(&mut self) -> f32 {
        self.engine.next_f32()
    }

    pub fn next_normal(&mut self) -> f32 {
        self.engine.next_normal()
    }

    pub fn uniform_below(&mut self, bound: u64) -> u64 {
        self.engine.uniform_below(bound)
    }
}

/// L64X128Mix: a 64-bit LCG plus xoroshiro128, combined through Doug Lea's
/// strong 64-bit mixer. Not cryptographic; intended for scientific hot draws.
#[derive(Clone, Debug)]
pub struct L64X128Mix {
    addend: u64,
    lcg: u64,
    x0: u64,
    x1: u64,
    spare_normal: Option<f32>,
}

impl L64X128Mix {
    pub fn from_words(words: [u64; 4]) -> Self {
        let mut result = Self {
            addend: words[0] | 1,
            lcg: words[1],
            x0: words[2],
            x1: words[3],
            spare_normal: None,
        };
        if result.x0 | result.x1 == 0 {
            result.x0 = lea64(result.lcg);
            result.x1 = lea64(result.lcg.wrapping_add(0x9e37_79b9_7f4a_7c15));
        }
        result
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let old_x0 = self.x0;
        let result = lea64(self.lcg.wrapping_add(old_x0));
        self.lcg = self
            .lcg
            .wrapping_mul(0xd134_2543_de82_ef95)
            .wrapping_add(self.addend);
        let x1 = self.x1 ^ old_x0;
        self.x0 = old_x0.rotate_left(24) ^ x1 ^ (x1 << 16);
        self.x1 = x1.rotate_left(37);
        result
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    pub fn next_normal(&mut self) -> f32 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let radius = (-2.0 * self.next_f32().max(1e-9).ln()).sqrt();
        let angle = 2.0 * std::f32::consts::PI * self.next_f32();
        self.spare_normal = Some(radius * angle.sin());
        radius * angle.cos()
    }

    pub fn uniform_below(&mut self, bound: u64) -> u64 {
        assert!(bound > 0, "a random bound must be positive");
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let value = self.next_u64();
            if value >= threshold {
                return value % bound;
            }
        }
    }
}

#[inline]
fn lea64(mut value: u64) -> u64 {
    value = (value ^ (value >> 32)).wrapping_mul(0xdaba_0b6e_b093_22e3);
    value = (value ^ (value >> 32)).wrapping_mul(0xdaba_0b6e_b093_22e3);
    value ^ (value >> 32)
}

/// Legacy SplitMix64 state used by the trainer until its checkpoint schema is migrated.
pub struct Rng {
    s: u64,
    spare: Option<f32>,
}

#[cfg(test)]
mod modern_tests {
    use super::*;

    #[test]
    fn l64x128mix_matches_jdk_and_apache_reference_vector() {
        let mut rng = L64X128Mix::from_words([
            0xa2fc_3db3_faf2_0b60,
            0x0ca1_7f84_4355_c30b,
            0x9663_93c3_c699_b9c4,
            0x26d0_b369_e961_d05d,
        ]);
        let expected = [
            0x431e_95bf_ddd8_68f1,
            0x11d4_1649_fc25_0a2b,
            0x3861_07fb_4229_f3c6,
            0x5880_9538_283e_c2be,
        ];
        for value in expected {
            assert_eq!(rng.next_u64(), value);
        }
    }

    #[test]
    fn experiment_seed_hex_round_trips() {
        let seed = ExperimentSeed(std::array::from_fn(|index| index as u8));
        assert_eq!(ExperimentSeed::from_hex(&seed.to_hex()), Ok(seed));
    }

    #[test]
    fn typed_domains_and_objects_are_isolated() {
        let root = ExperimentSeed([0x5a; 32]);
        let mut parameters = root.stream::<domain::ProbeParameters>(7);
        let mut training = root.stream::<domain::ProbeTrainingExamples>(7);
        let mut next_training = root.stream::<domain::ProbeTrainingExamples>(8);
        assert_ne!(parameters.next_u64(), training.next_u64());
        assert_ne!(training.next_u64(), next_training.next_u64());
    }

    #[test]
    fn bounded_draws_stay_in_range() {
        let mut rng = L64X128Mix::from_words([1, 2, 3, 4]);
        for bound in [1, 2, 3, 17, 257, u32::MAX as u64 + 17] {
            for _ in 0..1_000 {
                assert!(rng.uniform_below(bound) < bound);
            }
        }
    }
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng {
            s: seed ^ 0x9E3779B97F4A7C15,
            spare: None,
        }
    }
    pub fn state(&self) -> u64 {
        self.s
    }
    pub fn from_state(st: u64) -> Self {
        Rng { s: st, spare: None }
    }
    pub fn set_state(&mut self, s: u64) {
        self.s = s;
        self.spare = None;
    }
    /// Box–Muller pending-spare persistence — required for bit-exact resume.
    pub fn spare_state(&self) -> (u64, u32) {
        match self.spare {
            Some(f) => (1, f.to_bits()),
            None => (0, 0),
        }
    }
    pub fn restore_spare(&mut self, st: (u64, u32)) {
        self.spare = if st.0 == 1 {
            Some(f32::from_bits(st.1))
        } else {
            None
        };
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // uniform in [0,1)
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        if let Some(x) = self.spare.take() {
            return x;
        }
        let u1 = self.next_f32().max(1e-9);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * a.sin());
        r * a.cos()
    }
}
