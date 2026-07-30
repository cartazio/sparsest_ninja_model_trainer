//! Exact token-attention supports.

use crate::sampling::{domain::TokenAttentionTopology, ExperimentSeed, Stream};

pub const PRIME_CHUNK_CYCLE: [usize; 5] = [29, 37, 53, 71, 89];

/// Type witness for one statically specialized prime-block calculation.
pub struct Prime<const P: usize>;

pub trait PrimeWidth {
    const WIDTH: usize;
}

impl<const P: usize> PrimeWidth for Prime<P> {
    const WIDTH: usize = P;
}

pub type P29 = Prime<29>;
pub type P37 = Prime<37>;
pub type P53 = Prime<53>;
pub type P71 = Prime<71>;
pub type P89 = Prime<89>;

/// Closed singleton code for eliminating a runtime layer number into one of
/// the five monomorphized prime-width calculations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrimeCode {
    P29,
    P37,
    P53,
    P71,
    P89,
}

impl PrimeCode {
    pub const fn for_layer(logical_layer: usize) -> Self {
        match logical_layer % 5 {
            0 => Self::P29,
            1 => Self::P37,
            2 => Self::P53,
            3 => Self::P71,
            4 => Self::P89,
            _ => unreachable!(),
        }
    }

    pub const fn width(self) -> usize {
        match self {
            Self::P29 => 29,
            Self::P37 => 37,
            Self::P53 => 53,
            Self::P71 => 71,
            Self::P89 => 89,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RegularSupport {
    pub incoming: Vec<Vec<usize>>,
    pub proposed_switches: usize,
    pub accepted_switches: usize,
}

pub fn prime_chunk_width(logical_layer: usize) -> usize {
    PrimeCode::for_layer(logical_layer).width()
}

pub fn parse_prime_chunk_cycle(text: &str) -> Result<[usize; 5], String> {
    let values: Vec<usize> = text
        .split(',')
        .map(|item| {
            item.trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid prime chunk width {item:?}"))
        })
        .collect::<Result<_, _>>()?;
    let cycle: [usize; 5] = values.try_into().map_err(|values: Vec<usize>| {
        format!("prime chunk cycle needs 5 widths, got {}", values.len())
    })?;
    for &width in &cycle {
        if width < 2
            || (2..)
                .take_while(|divisor| divisor * divisor <= width)
                .any(|divisor| width % divisor == 0)
        {
            return Err(format!("prime chunk width {width} is not prime"));
        }
    }
    Ok(cycle)
}

pub fn padded_chunk_extent(tokens: usize, chunk_width: usize) -> usize {
    assert!(tokens > 0, "attention support needs at least one token");
    assert!(chunk_width > 0, "attention chunk width must be positive");
    tokens.div_ceil(chunk_width) * chunk_width
}

/// Dense non-triangular attention inside consecutive fixed-width chunks.
///
/// The physical extent is [`padded_chunk_extent`]. The support contains only
/// logical token indices, so the short trailing chunk behaves exactly as if
/// padding keys were masked before softmax without allocating dummy tokens.
pub fn dense_chunk_support(tokens: usize, chunk_width: usize) -> RegularSupport {
    let _physical_extent = padded_chunk_extent(tokens, chunk_width);
    let incoming = (0..tokens)
        .map(|target| {
            let first = target / chunk_width * chunk_width;
            let end = (first + chunk_width).min(tokens);
            (first..end).collect()
        })
        .collect();
    RegularSupport {
        incoming,
        proposed_switches: 0,
        accepted_switches: 0,
    }
}

/// Lower-triangular attention inside consecutive fixed-width chunks.
///
/// Query `q` sees exactly the revealed keys from its chunk start through `q`.
/// No edge crosses a chunk boundary and no future key is present.
pub fn causal_chunk_support(tokens: usize, chunk_width: usize) -> RegularSupport {
    let _physical_extent = padded_chunk_extent(tokens, chunk_width);
    let incoming = (0..tokens)
        .map(|target| {
            let first = target / chunk_width * chunk_width;
            (first..=target).collect()
        })
        .collect();
    RegularSupport {
        incoming,
        proposed_switches: 0,
        accepted_switches: 0,
    }
}

fn shuffle(values: &mut [usize], rng: &mut Stream<TokenAttentionTopology>) {
    for index in (1..values.len()).rev() {
        let other = rng.uniform_below((index + 1) as u64) as usize;
        values.swap(index, other);
    }
}

/// Build a simple directed `degree`-regular matrix as an edge-disjoint union of
/// colored perfect matchings. Degree-preserving endpoint switches mix each cover while
/// retaining its complete-strand identity and rejecting collisions with other covers.
pub fn strict_regular_path_covers(
    tokens: usize,
    degree: usize,
    switches_per_edge: usize,
    root: ExperimentSeed,
    logical_layer: u64,
) -> RegularSupport {
    assert!(tokens > 0, "attention support needs at least one token");
    assert!(
        degree > 0 && degree <= tokens,
        "attention degree {degree} must be in 1..={tokens}"
    );
    let mut rng = root.stream::<TokenAttentionTopology>(logical_layer);
    let mut targets: Vec<usize> = (0..tokens).collect();
    let mut sources: Vec<usize> = (0..tokens).collect();
    let mut shifts: Vec<usize> = (0..tokens).collect();
    shuffle(&mut targets, &mut rng);
    shuffle(&mut sources, &mut rng);
    shuffle(&mut shifts, &mut rng);

    // covers[cover][target] = source. Distinct cyclic shifts give an exact simple
    // regular union before the switch chain starts.
    let mut covers = vec![vec![0usize; tokens]; degree];
    for cover in 0..degree {
        let shift = shifts[cover];
        for ordinal in 0..tokens {
            covers[cover][targets[ordinal]] = sources[(ordinal + shift) % tokens];
        }
    }

    let proposed_switches = switches_per_edge
        .saturating_mul(tokens)
        .saturating_mul(degree);
    let mut accepted_switches = 0usize;
    for _ in 0..proposed_switches {
        let cover = rng.uniform_below(degree as u64) as usize;
        let left = rng.uniform_below(tokens as u64) as usize;
        let mut right = rng.uniform_below((tokens - 1).max(1) as u64) as usize;
        if tokens == 1 {
            break;
        }
        if right >= left {
            right += 1;
        }
        let left_source = covers[cover][left];
        let right_source = covers[cover][right];
        let collides = (0..degree).any(|other| {
            other != cover
                && (covers[other][left] == right_source || covers[other][right] == left_source)
        });
        if collides {
            continue;
        }
        covers[cover][left] = right_source;
        covers[cover][right] = left_source;
        accepted_switches += 1;
    }

    let mut incoming = vec![Vec::with_capacity(degree); tokens];
    for cover in &covers {
        for target in 0..tokens {
            incoming[target].push(cover[target]);
        }
    }
    for row in &mut incoming {
        row.sort_unstable();
        debug_assert_eq!(row.len(), degree);
        debug_assert!(row.windows(2).all(|pair| pair[0] != pair[1]));
    }
    RegularSupport {
        incoming,
        proposed_switches,
        accepted_switches,
    }
}

pub fn add_local_radius(incoming: &mut [Vec<usize>], radius: usize) {
    if radius == 0 {
        return;
    }
    let tokens = incoming.len();
    for (target, row) in incoming.iter_mut().enumerate() {
        let first = target.saturating_sub(radius);
        let end = (target + radius + 1).min(tokens);
        row.extend(first..end);
        row.sort_unstable();
        row.dedup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colored_switch_chain_preserves_exact_regular_simple_support() {
        let support = strict_regular_path_covers(257, 10, 8, ExperimentSeed([0x51; 32]), 3);
        assert_eq!(support.incoming.len(), 257);
        assert!(support.accepted_switches > 0);
        let mut outgoing_degree = vec![0usize; 257];
        for row in &support.incoming {
            assert_eq!(row.len(), 10);
            assert!(row.windows(2).all(|pair| pair[0] < pair[1]));
            for &source in row {
                outgoing_degree[source] += 1;
            }
        }
        assert!(outgoing_degree.into_iter().all(|degree| degree == 10));
    }

    #[test]
    fn layer_domain_replays_locally_and_separates_layers() {
        let root = ExperimentSeed([0xa7; 32]);
        let a = strict_regular_path_covers(17, 4, 2, root, 8);
        let replay = strict_regular_path_covers(17, 4, 2, root, 8);
        let other = strict_regular_path_covers(17, 4, 2, root, 9);
        assert_eq!(a.incoming, replay.incoming);
        assert_ne!(a.incoming, other.incoming);
    }

    #[test]
    fn prime_chunk_cycle_repeats_the_closed_static_family() {
        let widths: Vec<usize> = (0..12).map(prime_chunk_width).collect();
        assert_eq!(widths, [29, 37, 53, 71, 89, 29, 37, 53, 71, 89, 29, 37]);
    }

    #[test]
    fn runtime_prime_cycle_parser_requires_exactly_five_primes() {
        assert_eq!(
            parse_prime_chunk_cycle("29,47,59,79,89").unwrap(),
            [29, 47, 59, 79, 89]
        );
        assert!(parse_prime_chunk_cycle("29,47,59,79").is_err());
        assert!(parse_prime_chunk_cycle("29,47,60,79,89").is_err());
    }

    #[test]
    fn dense_chunks_mask_the_padded_trailer() {
        let support = dense_chunk_support(17, 7);
        assert_eq!(padded_chunk_extent(17, 7), 21);
        assert_eq!(support.incoming[0], (0..7).collect::<Vec<_>>());
        assert_eq!(support.incoming[6], (0..7).collect::<Vec<_>>());
        assert_eq!(support.incoming[7], (7..14).collect::<Vec<_>>());
        assert_eq!(support.incoming[13], (7..14).collect::<Vec<_>>());
        assert_eq!(support.incoming[14], (14..17).collect::<Vec<_>>());
        assert_eq!(support.incoming[16], (14..17).collect::<Vec<_>>());
        assert!(support.incoming.iter().flatten().all(|source| *source < 17));
    }

    #[test]
    fn dense_chunks_are_square_and_cross_chunk_edges_are_absent() {
        let support = dense_chunk_support(15, 7);
        for target in 0..7 {
            assert_eq!(support.incoming[target], (0..7).collect::<Vec<_>>());
        }
        for target in 7..14 {
            assert_eq!(support.incoming[target], (7..14).collect::<Vec<_>>());
        }
        assert_eq!(support.incoming[14], vec![14]);
    }

    #[test]
    fn causal_chunks_contain_no_future_or_cross_chunk_edges() {
        let support = causal_chunk_support(17, 7);
        for target in 0..17 {
            let first = target / 7 * 7;
            assert_eq!(
                support.incoming[target],
                (first..=target).collect::<Vec<_>>()
            );
            assert!(
                support.incoming[target]
                    .iter()
                    .all(|source| *source <= target),
                "target {target} received a future edge"
            );
        }
    }
}
