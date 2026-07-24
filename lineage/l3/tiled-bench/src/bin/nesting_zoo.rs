// The orientation-alternation zoo: every Row/Col assignment through nesting
// depths 1-3 (+selected depth-4), composed with the canonical
// numerical_layout::Nest, measured as LAYOUTS on real memory.
//
// Matrix: 4096x4096 f32 (64 MB; > L2, < L3).
// Depth extents: 4096 -> 512 -> 64 -> 8 per axis.
//
// Per nesting, three locality signatures:
//   pack: flat row-major source gathered into the nested layout's order
//   rowS: logical row-major sweep translated through to_address per element
//   colS: logical col-major sweep, same
// (Enumeration-order sweeps are identical across nests by construction —
// address order IS storage order — so mismatched-traversal cost is the
// discriminator.)

use numerical_layout::{Dense, DenseOrder, Layout, Nest};
use std::time::Instant;

const N: usize = 4096;

fn dn(order: char, extent: usize) -> Dense<2> {
    match order {
        'R' => Dense::row([extent, extent]),
        'C' => Dense::column([extent, extent]),
        _ => unreachable!(),
    }
}

// Build depth-2: outer grid of tiles. spec = two chars, e.g. "RC".
fn nest2(spec: &str) -> Nest<Dense<2>, Dense<2>, 2> {
    let b: Vec<char> = spec.chars().collect();
    let inner = dn(b[1], 64); // 64x64 tiles
    let outer = dn(b[0], N / 64);
    Nest::new(outer, inner.block_extent(), inner).unwrap()
}

// Depth-3: 4096 = 8 super x 8 mid x 64 inner.
fn nest3(spec: &str) -> Nest<Dense<2>, Nest<Dense<2>, Dense<2>, 2>, 2> {
    let b: Vec<char> = spec.chars().collect();
    let inner = dn(b[2], 64);
    let mid = Nest::new(dn(b[1], 8), inner.block_extent(), inner).unwrap(); // 512x512 block
    let outer = dn(b[0], 8);
    Nest::new(outer, mid.block_extent(), mid).unwrap()
}

// Depth-4: 4096 = 8 x 8 x 8 x 8.
fn nest4(spec: &str) -> Nest<Dense<2>, Nest<Dense<2>, Nest<Dense<2>, Dense<2>, 2>, 2>, 2> {
    let b: Vec<char> = spec.chars().collect();
    let l3 = dn(b[3], 8);
    let l2 = Nest::new(dn(b[2], 8), l3.block_extent(), l3).unwrap();
    let l1 = Nest::new(dn(b[1], 8), l2.block_extent(), l2).unwrap();
    Nest::new(dn(b[0], 8), l1.block_extent(), l1).unwrap()
}

fn measure<L: Layout<2>>(name: &str, layout: &L, src: &[f32]) {
    let total = N * N;
    // pack: gather src (flat row-major) into layout order
    let mut packed = vec![0f32; total];
    let t0 = Instant::now();
    for y in 0..N {
        for x in 0..N {
            let a = layout.to_address([x, y]).unwrap();
            let ord = layout.address_rank(&a).unwrap();
            packed[ord] = src[y * N + x];
        }
    }
    let pack_ms = t0.elapsed().as_secs_f64() * 1e3;

    // row-logical sweep
    let t0 = Instant::now();
    let mut sum = 0f64;
    for y in 0..N {
        for x in 0..N {
            let a = layout.to_address([x, y]).unwrap();
            sum += packed[layout.address_rank(&a).unwrap()] as f64;
        }
    }
    let row_ms = t0.elapsed().as_secs_f64() * 1e3;

    // col-logical sweep
    let t0 = Instant::now();
    let mut sum2 = 0f64;
    for x in 0..N {
        for y in 0..N {
            let a = layout.to_address([x, y]).unwrap();
            sum2 += packed[layout.address_rank(&a).unwrap()] as f64;
        }
    }
    let col_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert!((sum - sum2).abs() < 1.0);
    std::hint::black_box((sum, sum2));

    println!("{name:8} | pack {pack_ms:7.1} ms | rowS {row_ms:7.1} ms | colS {col_ms:7.1} ms | asym {:5.2}", col_ms.max(row_ms) / col_ms.min(row_ms));
}

fn main() {
    let section = std::env::args().nth(1).unwrap_or_else(|| "12".into());
    let mut sd = 1u64;
    let src: Vec<f32> = (0..N * N)
        .map(|_| {
            sd = sd.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((sd >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect();

    println!("# {N}x{N} f32, depth extents 4096/512/64/8. asym = worst/best sweep ratio");
    if section.contains('1') {
        println!("# depth 1");
        measure("R", &dn('R', N), &src);
        measure("C", &dn('C', N), &src);
    }
    if section.contains('2') {
        println!("# depth 2 (tile 64)");
        for s in ["RR", "RC", "CR", "CC"] {
            measure(s, &nest2(s), &src);
        }
    }
    if section.contains('3') {
        println!("# depth 3 (512/64), first half");
        for s in ["RRR", "RRC", "RCR", "RCC"] {
            measure(s, &nest3(s), &src);
        }
    }
    if section.contains('5') {
        println!("# depth 3 (512/64), second half");
        for s in ["CRR", "CRC", "CCR", "CCC"] {
            measure(s, &nest3(s), &src);
        }
    }
    if section.contains('4') {
        println!("# depth 4 (512/64/8), selected");
        for s in ["RRRR", "RCRC", "CRCR", "CCCC"] {
            measure(s, &nest4(s), &src);
        }
    }
}
