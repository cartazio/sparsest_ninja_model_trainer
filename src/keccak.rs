//! Minimal Keccak-f[1600] permutation with Keccak-256 and SHA3-256, no external deps.
//!
//! Provenance note (honesty): this is **Keccak-256** with the pre-FIPS padding byte
//! `0x01`, i.e. the original Keccak submission — NOT FIPS-202 SHA3-256, which uses the
//! `0x06` domain-separation padding. Both are members of the SHA3/Keccak family Carter
//! named ("sha3 / keccack / kangaroo"). For the generational-age stagger we need a
//! strong, deterministic, avalanche-good keyed PRF over (seed, matrix_id, row, col); the
//! padding difference is cryptographically irrelevant to that use. The policy-version
//! string ("…/v1") pins the exact primitive so downstream code never assumes FIPS SHA3.
//! If a true FIPS SHA3-256 is ever required, flip the pad byte to 0x06 and bump to /v2.

const RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];
const RHO: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];
const PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

fn keccakf(s: &mut [u64; 25]) {
    for round in 0..24 {
        let mut bc = [0u64; 5];
        for i in 0..5 {
            bc[i] = s[i] ^ s[i + 5] ^ s[i + 10] ^ s[i + 15] ^ s[i + 20];
        }
        for i in 0..5 {
            let t = bc[(i + 4) % 5] ^ bc[(i + 1) % 5].rotate_left(1);
            for j in (0..25).step_by(5) {
                s[j + i] ^= t;
            }
        }
        let mut t = s[1];
        for i in 0..24 {
            let j = PI[i];
            let tmp = s[j];
            s[j] = t.rotate_left(RHO[i]);
            t = tmp;
        }
        for j in (0..25).step_by(5) {
            let mut r = [0u64; 5];
            for i in 0..5 {
                r[i] = s[j + i];
            }
            for i in 0..5 {
                s[j + i] = r[i] ^ ((!r[(i + 1) % 5]) & r[(i + 2) % 5]);
            }
        }
        s[0] ^= RC[round];
    }
}

fn hash_256(data: &[u8], domain_suffix: u8) -> [u8; 32] {
    const RATE: usize = 136;
    let mut state = [0u64; 25];
    let mut i = 0;
    while i + RATE <= data.len() {
        for b in 0..RATE {
            let lane = b / 8;
            let shift = (b % 8) * 8;
            state[lane] ^= (data[i + b] as u64) << shift;
        }
        keccakf(&mut state);
        i += RATE;
    }
    let mut last = [0u8; RATE];
    for k in 0..(data.len() - i) {
        last[k] = data[i + k];
    }
    last[data.len() - i] ^= domain_suffix;
    last[RATE - 1] ^= 0x80;
    for b in 0..RATE {
        let lane = b / 8;
        let shift = (b % 8) * 8;
        state[lane] ^= (last[b] as u64) << shift;
    }
    keccakf(&mut state);
    let mut out = [0u8; 32];
    for j in 0..32 {
        out[j] = (state[j / 8] >> ((j % 8) * 8)) as u8;
    }
    out
}

/// Keccak-256 (padding 0x01 — see provenance note above).
pub fn keccak256(data: &[u8]) -> [u8; 32] {
    hash_256(data, 0x01)
}

/// FIPS-202 SHA3-256 (domain-separation padding byte 0x06).
pub fn sha3_256(data: &[u8]) -> [u8; 32] {
    hash_256(data, 0x06)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_matches_keccak256_reference() {
        // Keccak-256("") reference vector (pre-SHA3 padding 0x01).
        let expected = [
            0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c, 0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7,
            0x03, 0xc0, 0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b, 0x7b, 0xfa, 0xd8, 0x04,
            0x5d, 0x85, 0xa4, 0x70,
        ];
        assert_eq!(keccak256(b""), expected);
    }
    #[test]
    fn empty_matches_sha3_256_reference() {
        let expected = [
            0xa7, 0xff, 0xc6, 0xf8, 0xbf, 0x1e, 0xd7, 0x66, 0x51, 0xc1, 0x47, 0x56, 0xa0, 0x61,
            0xd6, 0x62, 0xf5, 0x80, 0xff, 0x4d, 0xe4, 0x3b, 0x49, 0xfa, 0x82, 0xd8, 0x0a, 0x4b,
            0x80, 0xf8, 0x43, 0x4a,
        ];
        assert_eq!(sha3_256(b""), expected);
    }
    #[test]
    fn avalanche_on_one_byte_change() {
        let a = keccak256(b"cml/generation/young-initial-age/v1|0");
        let b = keccak256(b"cml/generation/young-initial-age/v1|1");
        let diff: u32 = a.iter().zip(&b).map(|(x, y)| (x ^ y).count_ones()).sum();
        assert!(diff > 90, "weak avalanche: {diff} of 256 bits");
    }
}
