// Does the fiber tower's layout produce exactly the buffer the microkernel
// wants, and what does asking it cost?

use numerical_layout::{Array, Layout};
use tiled_bench::kv_fiber::{kv_store, v_store, NR, PAGE_TILES};
use tiled_bench::attn_v5::{pack_k};
use std::time::Instant;

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s; z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31)
}
fn rf(s: &mut u64) -> f32 { ((splitmix(s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }

fn main() {
    let d_head = 64usize;
    let n_ctx = 2048usize;
    let mut s = 7u64;
    let k: Vec<f32> = (0..n_ctx * d_head).map(|_| rf(&mut s)).collect();
    let v: Vec<f32> = (0..n_ctx * d_head).map(|_| rf(&mut s)).collect();

    // Fill the K array THROUGH the layout: logical [d, token].
    let kstore = kv_store(d_head, n_ctx);
    println!("# KvStore logical shape {:?}, pages {}", kstore.logical_shape(), n_ctx / (NR * PAGE_TILES));
    let karr = Array::<_, f32, 2>::from_index_fn(kstore, |[d, t]| k[t * d_head + d])
        .expect("K array");
    let vstore = v_store(d_head, n_ctx);
    let varr = Array::<_, f32, 2>::from_index_fn(vstore, |[d, t]| v[t * d_head + d])
        .expect("V array");

    // Compare against the hand-rolled packs used by v5.
    let hand_k = pack_k(&k, n_ctx, d_head);
    let same_k = karr.as_slice() == hand_k.as_slice();
    println!("# K buffer from layout == hand pack_k : {same_k}");

    // V: layout row-major slab should equal the flat row-major V (tiles of
    // NR rows x d_head, laid out in token order) — i.e. identical to `v`.
    let same_v = varr.as_slice() == v.as_slice();
    println!("# V buffer from layout == flat row-major V : {same_v}");

    // Tile slab offsets: ask the layout.
    let n_tiles = n_ctx / NR;
    let mut bad = 0usize;
    for kt in 0..n_tiles {
        let off = karr.ordinal([0, kt * NR]).expect("tile base");
        if off != kt * d_head * NR { bad += 1; }
    }
    println!("# tile base offsets from layout match hand arithmetic: {}", bad == 0);

    // Cost of asking, per tile.
    let t0 = Instant::now();
    let mut acc = 0usize;
    for _ in 0..64 {
        for kt in 0..n_tiles { acc += karr.ordinal([0, kt * NR]).unwrap(); }
    }
    let per_call_ns = t0.elapsed().as_secs_f64() * 1e9 / (64.0 * n_tiles as f64);
    std::hint::black_box(acc);
    println!("# layout ordinal() per tile: {per_call_ns:.0} ns");

    // Hoisted table: one pass, then the kernel reads the table.
    let t0 = Instant::now();
    let table: Vec<usize> = (0..n_tiles).map(|kt| karr.ordinal([0, kt * NR]).unwrap()).collect();
    let build_us = t0.elapsed().as_secs_f64() * 1e6;
    println!("# hoisted offset table for {n_tiles} tiles: {build_us:.0} us total ({:.0} ns/tile)", build_us * 1000.0 / n_tiles as f64);
    std::hint::black_box(table);
}
