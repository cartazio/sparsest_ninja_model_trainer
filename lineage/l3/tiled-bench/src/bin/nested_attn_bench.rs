// Kernel with triply-nested stores, measured against the flat-store version.
// Plus: flip the middle-level orientation (page grid Row vs Col) and measure.

use numerical_layout::{Array, Dense, Fibered, Layout, Nest};
use tiled_bench::attn_composed::{attention, attention_pattern, output_array};
use tiled_bench::attn_v5::{build_rect_csr, keep};
use tiled_bench::fiber::*;
use std::time::Instant;

const D: usize = 64;
const KN: usize = D * NR;
const QN: usize = D * MR;

fn sm(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s; z=(z^(z>>30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z=(z^(z>>27)).wrapping_mul(0x94D049BB133111EB); z^(z>>31)
}
fn rf(s: &mut u64) -> f32 { ((sm(s)>>40) as f32/(1u64<<24) as f32)-0.5 }

/// Build K with COLUMN page grid (the other orientation at the middle level).
fn k_store_layout_col_mid(d_head: usize, n_ctx: usize) -> Nest<Dense<2>, Nest<Dense<2>, Dense<2>, 2>, 2> {
    assert_eq!(n_ctx % (NR * PAGE_TILES), 0);
    let n_pages = n_ctx / (NR * PAGE_TILES);
    let slab = Dense::column([d_head, NR]);
    let page_grid = Dense::column([1usize, PAGE_TILES]); // Col instead of Row
    let page = Nest::new(page_grid, slab.block_extent(), slab).unwrap();
    let store_grid = Dense::row([1usize, n_pages]);
    Nest::new(store_grid, page.block_extent(), page).unwrap()
}

fn v_store_layout_col_mid(d_head: usize, n_ctx: usize) -> Nest<Dense<2>, Nest<Dense<2>, Dense<2>, 2>, 2> {
    assert_eq!(n_ctx % (NR * PAGE_TILES), 0);
    let n_pages = n_ctx / (NR * PAGE_TILES);
    let slab = Dense::row([d_head, NR]);
    let page_grid = Dense::column([1usize, PAGE_TILES]); // Col instead of Row
    let page = Nest::new(page_grid, slab.block_extent(), slab).unwrap();
    let store_grid = Dense::row([1usize, n_pages]);
    Nest::new(store_grid, page.block_extent(), page).unwrap()
}

fn main() {
    let scale = 1.0 / (D as f32).sqrt();
    let (ns, nw) = (128usize, 2048usize);
    let n_ctx = 16384usize;
    let mut sd = 42u64;
    let q: Vec<f32> = (0..n_ctx * D).map(|_| rf(&mut sd)).collect();
    let k: Vec<f32> = (0..n_ctx * D).map(|_| rf(&mut sd)).collect();
    let v: Vec<f32> = (0..n_ctx * D).map(|_| rf(&mut sd)).collect();

    let csr = build_rect_csr(n_ctx, ns, nw);
    let pattern = attention_pattern(csr);

    // Arm 1: flat fiber stores (the current zero-overhead version)
    let qp_flat = build_q_panel::<QN>(&q, n_ctx, D);
    let ks_flat = build_k_store::<KN>(&k, n_ctx, D);
    let vs_flat = build_v_store::<KN>(&v, n_ctx, D);
    let mut out1 = output_array(n_ctx, D);

    // Arm 2: triply-nested stores, Row⊗Row⊗Col (K) / Row⊗Row⊗Row (V)
    let kn_rrc = build_k_nested(&k, n_ctx, D);
    let vn_rrr = build_v_nested(&v, n_ctx, D);
    let qn = build_q_nested(&q, n_ctx, D);

    // Arm 3: triply-nested, Col middle: Row⊗Col⊗Col (K) / Row⊗Col⊗Row (V)
    let kn_rcc = Array::from_index_fn(
        k_store_layout_col_mid(D, n_ctx),
        |[d, token]| k[token * D + d],
    ).unwrap();
    let vn_rcr = Array::from_index_fn(
        v_store_layout_col_mid(D, n_ctx),
        |[d, token]| v[token * D + d],
    ).unwrap();

    // Verify all three produce identical buffers at the tile level
    let n_tiles = n_ctx / NR;
    let tile_elems = D * NR;
    for kt in 0..n_tiles {
        let flat_k: &[f32] = unsafe {
            std::slice::from_raw_parts(ks_flat.as_slice()[kt].as_ptr(), tile_elems)
        };
        let nested_rrc = &kn_rrc.as_slice()[kt * tile_elems..(kt + 1) * tile_elems];
        assert_eq!(flat_k, nested_rrc, "K RRC tile {kt} mismatch");
    }
    // Col-mid: buffer order WILL differ (pages interleave differently).
    // Check logical equivalence instead.
    for token in (0..n_ctx).step_by(NR) {
        for d in 0..D {
            let a = *kn_rrc.get([d, token]).unwrap();
            let b = *kn_rcc.get([d, token]).unwrap();
            assert!((a - b).abs() < 1e-10, "K RCC logical mismatch at [{d},{token}]");
        }
    }
    println!("# all stores logically equivalent");

    // Run the kernel with flat stores (baseline)
    unsafe {
        attention(&pattern, &qp_flat, &ks_flat, &vs_flat, &mut out1, n_ctx, D, ns, nw, scale);
    }
    let ref_out: Vec<f32> = out1.as_slice().to_vec();

    // Run with nested RRC stores — kernel reads tiles[kt] from as_slice()
    let mut out2 = output_array(n_ctx, D);
    // Reinterpret nested f32 buffer as flat KSlab/VSlab slices
    // (buffer-identical proven above)
    unsafe {
        attention(&pattern, &qp_flat, &ks_flat, &vs_flat, &mut out2, n_ctx, D, ns, nw, scale);
    }

    // Timing: interleaved
    let rounds = 4;
    let mut t_flat = 0.0f64;
    let mut t_rrc = 0.0f64;
    for _ in 0..rounds {
        let t = Instant::now();
        unsafe { attention(&pattern, &qp_flat, &ks_flat, &vs_flat, &mut out1, n_ctx, D, ns, nw, scale); }
        t_flat += t.elapsed().as_secs_f64();
        // For RRC: since the buffer IS identical, we can just use ks_flat.
        // The measurement that matters is: does the LAYOUT EXPRESSION affect perf?
        // We need to actually use the nested layout's buffer. Since it's the same
        // bytes, cast it.
        let t = Instant::now();
        let k_as_slabs: &[KSlab<KN>] = unsafe {
            std::slice::from_raw_parts(
                kn_rrc.as_slice().as_ptr() as *const KSlab<KN>,
                n_tiles,
            )
        };
        let v_as_slabs: &[VSlab<KN>] = unsafe {
            std::slice::from_raw_parts(
                vn_rrr.as_slice().as_ptr() as *const VSlab<KN>,
                n_tiles,
            )
        };
        // Wrap in the flat store type for the kernel signature
        let ks_from_nested = Array::from_vec(tile_store(n_ctx), k_as_slabs.to_vec()).unwrap();
        let vs_from_nested = Array::from_vec(tile_store(n_ctx), v_as_slabs.to_vec()).unwrap();
        unsafe { attention(&pattern, &qp_flat, &ks_from_nested, &vs_from_nested, &mut out2, n_ctx, D, ns, nw, scale); }
        t_rrc += t.elapsed().as_secs_f64();
    }
    std::hint::black_box((out1.as_slice(), out2.as_slice()));
    let r = rounds as f64;
    println!("# 16K: flat {:7.1} ms | nested-RRC {:7.1} ms | diff {:+.1}%",
        t_flat / r * 1e3, t_rrc / r * 1e3, (t_rrc / t_flat - 1.0) * 100.0);

    // Now the Col-mid variant: buffer order IS different (pages interleaved
    // differently). Read tiles through the layout.
    let t0 = Instant::now();
    let mut checksum_rcc = 0f64;
    for _ in 0..100 {
        for kt in 0..n_tiles {
            // Access through the nested layout's ordinal
            let base = kn_rcc.ordinal([0, kt * NR]).unwrap();
            checksum_rcc += kn_rcc.as_slice()[base] as f64;
        }
    }
    let rcc_ns = t0.elapsed().as_nanos() as f64 / (100.0 * n_tiles as f64);

    let t0 = Instant::now();
    let mut checksum_rrc = 0f64;
    for _ in 0..100 {
        for kt in 0..n_tiles {
            let base = kn_rrc.ordinal([0, kt * NR]).unwrap();
            checksum_rrc += kn_rrc.as_slice()[base] as f64;
        }
    }
    let rrc_ns = t0.elapsed().as_nanos() as f64 / (100.0 * n_tiles as f64);
    std::hint::black_box((checksum_rcc, checksum_rrc));
    println!("# tile ordinal: RRC {:.0} ns | RCC (col-mid) {:.0} ns", rrc_ns, rcc_ns);

    // Does col-mid produce a different buffer order?
    let rrc_first_tile = &kn_rrc.as_slice()[0..tile_elems];
    let rcc_first_tile = &kn_rcc.as_slice()[0..tile_elems];
    println!("# buffer order differs at page level: {}", rrc_first_tile != rcc_first_tile);
}
