// The K store built as a LAYOUT VALUE and an Array, with tile offsets
// obtained from the layout rather than hand arithmetic.
//
//   tile  = Dense::column([d_head, NR])            -- B-format slab [d][key]
//   page  = Nest(Dense::row([1, PAGE_TILES]), tile) -- PAGE_TILES tiles
//   store = PagedRowTile(vec![page; n_pages])       -- paged KV cache
//
// Logical shape [d_head, n_ctx]. The kernel asks the Array for the flat
// offset of each tile; nothing in the kernel computes an offset itself.

use numerical_layout::{Array, Dense, Layout, Nest, PagedRowTile};
use std::time::Instant;

const NR: usize = 16;
const PAGE_TILES: usize = 4;

type Tile = Dense<2>;
type Page = Nest<Dense<2>, Tile, 2>;
type Store = PagedRowTile<Page, 2>;

fn build_store_layout(n_ctx: usize, d_head: usize) -> Store {
    let tile = Dense::column([d_head, NR]);
    let page = Nest::new(Dense::row([1, PAGE_TILES]), tile.block_extent(), tile).expect("page");
    let n_pages = n_ctx / (NR * PAGE_TILES);
    PagedRowTile::new(vec![page; n_pages]).expect("store")
}

fn main() {
    let d_head = 64usize;
    let n_ctx = 4096usize;

    let layout = build_store_layout(n_ctx, d_head);
    println!("# store logical shape {:?} (expect [{d_head}, {n_ctx}])", layout.logical_shape());

    // Fill through the layout: value = d*100000 + token, so we can verify
    // that logical (d, token) lands where the layout says.
    let t0 = Instant::now();
    let array = Array::<Store, f32, 2>::from_index_fn(layout, |[d, tok]| {
        (d * 100000 + tok) as f32
    })
    .expect("array");
    let fill_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("# filled {} elements through the layout in {fill_ms:.0} ms", array.as_slice().len());

    // Verify a few logical reads.
    for &(d, tok) in &[(0usize, 0usize), (5, 17), (63, 4095), (32, 1000)] {
        let got = *array.get([d, tok]).expect("manifest");
        let want = (d * 100000 + tok) as f32;
        assert_eq!(got, want, "logical ({d},{tok})");
    }
    println!("# logical reads verified through to_address");

    // The kernel's question: flat offset of key-tile kt's slab.
    // Layout answer: ordinal of logical index [0, kt*NR].
    let n_tiles = n_ctx / NR;
    let t0 = Instant::now();
    let mut offsets = Vec::with_capacity(n_tiles);
    for kt in 0..n_tiles {
        offsets.push(array.ordinal([0, kt * NR]).expect("tile base"));
    }
    let addr_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "# {n_tiles} tile base offsets from the layout in {addr_ms:.1} ms ({:.2} us/tile)",
        addr_ms * 1000.0 / n_tiles as f64
    );

    // Hand arithmetic for comparison (what the kernel did before).
    let page_elems = PAGE_TILES * d_head * NR;
    let mut mismatches = 0usize;
    for kt in 0..n_tiles {
        let hand = (kt / PAGE_TILES) * page_elems + (kt % PAGE_TILES) * d_head * NR;
        if hand != offsets[kt] {
            mismatches += 1;
            if mismatches <= 3 {
                println!("  tile {kt}: layout {} vs hand {hand}", offsets[kt]);
            }
        }
    }
    println!("# layout vs hand-rolled offsets: {mismatches} mismatches of {n_tiles}");

    // And the slab contents: does the layout's slab hold [d][key] B-format?
    let base = offsets[3];
    let slab = &array.as_slice()[base..base + d_head * NR];
    // B-format means slab[d * NR + c] == logical (d, tile3_start + c)
    let mut bad = 0;
    for d in 0..d_head {
        for c in 0..NR {
            let want = (d * 100000 + 3 * NR + c) as f32;
            if slab[d * NR + c] != want {
                bad += 1;
            }
        }
    }
    println!("# slab is B-format [d][key]: {} bad of {} elements", bad, d_head * NR);
}
