// rdtsc profile: where does the composed kernel spend time vs v5?
use numerical_layout::{Array, Csr, Dense, Fibered, Layout, Nest};
use tiled_bench::attn_composed::{attention_pattern, output_array};
use tiled_bench::attn_v5::{build_rect_csr, keep, pack_k, pack_q, sparse_attention_v5};
use tiled_bench::fiber::{build_k_store, build_q_panel, build_v_store, KSlab, QSliver, VSlab, MR, NR};
use std::arch::x86_64::_rdtsc;

const D: usize = 64;
const KN: usize = D * NR;
const QN: usize = D * MR;

fn sm(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s; z=(z^(z>>30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z=(z^(z>>27)).wrapping_mul(0x94D049BB133111EB); z^(z>>31)
}
fn rf(s: &mut u64) -> f32 { ((sm(s)>>40) as f32/(1u64<<24) as f32)-0.5 }

fn main() {
    let n = 16384usize;
    let (ns, nw) = (128usize, 2048usize);
    let scale = 1.0/(D as f32).sqrt();
    let mut sd = 42u64;
    let q: Vec<f32> = (0..n*D).map(|_| rf(&mut sd)).collect();
    let k: Vec<f32> = (0..n*D).map(|_| rf(&mut sd)).collect();
    let v: Vec<f32> = (0..n*D).map(|_| rf(&mut sd)).collect();

    let csr = build_rect_csr(n, ns, nw);
    let pattern = attention_pattern(csr);
    let base = Fibered::base(&pattern);
    let qp = build_q_panel::<QN>(&q, n, D);
    let ks = build_k_store::<KN>(&k, n, D);
    let vs = build_v_store::<KN>(&v, n, D);

    let q_strips = n.div_ceil(MR);
    let mut tiles = 0usize;
    let (mut t_seek, mut t_idx, mut t_kget, mut t_vget, mut t_next) = (0u64,0u64,0u64,0u64,0u64);
    let (mut t_kaddr, mut t_kord, mut t_vaddr, mut t_vord) = (0u64, 0u64, 0u64, 0u64);

    // warm caches
    for qs in 0..q_strips {
        let mut cur = base.seek_ge_from([0, qs], None).map(|(_,a)| a);
        while let Some(ref addr) = cur {
            let [kt, row] = base.to_index(addr);
            if row != qs { break; }
            let _ = ks.get([0, kt]);
            let _ = vs.get([0, kt]);
            cur = base.next_addr(addr);
            tiles += 1;
        }
    }
    tiles = 0;

    for qs in 0..q_strips {
        let t0 = unsafe { _rdtsc() };
        let mut cur = base.seek_ge_from([0, qs], None).map(|(_,a)| a);
        t_seek += unsafe { _rdtsc() } - t0;

        while let Some(ref addr) = cur {
            let t1 = unsafe { _rdtsc() };
            let [kt, row] = base.to_index(addr);
            t_idx += unsafe { _rdtsc() } - t1;
            if row != qs { break; }

            // K store breakdown: to_address then address_rank
            let t2a = unsafe { _rdtsc() };
            let kaddr = ks.layout().to_address([0, kt]);
            t_kaddr += unsafe { _rdtsc() } - t2a;
            let t2b = unsafe { _rdtsc() };
            if let Some(ref a) = kaddr {
                let _ = ks.layout().address_rank(a);
            }
            t_kord += unsafe { _rdtsc() } - t2b;
            t_kget = t_kaddr + t_kord;

            // V store same
            let t3a = unsafe { _rdtsc() };
            let vaddr = vs.layout().to_address([0, kt]);
            t_vaddr += unsafe { _rdtsc() } - t3a;
            let t3b = unsafe { _rdtsc() };
            if let Some(ref a) = vaddr {
                let _ = vs.layout().address_rank(a);
            }
            t_vord += unsafe { _rdtsc() } - t3b;
            t_vget = t_vaddr + t_vord;

            let t4 = unsafe { _rdtsc() };
            cur = base.next_addr(addr);
            t_next += unsafe { _rdtsc() } - t4;

            tiles += 1;
        }
    }
    let total = t_seek + t_idx + t_kaddr + t_kord + t_vaddr + t_vord + t_next;
    let t = tiles as f64;
    println!("# traversal overhead breakdown, ctx=16K, {} tiles", tiles);
    println!("  seek_ge_from (per strip):  {:6.0} cyc/strip  ({:4.1}%)", t_seek as f64 / q_strips as f64, t_seek as f64/total as f64*100.0);
    println!("  to_index     (per tile):   {:6.1} cyc/tile   ({:4.1}%)", t_idx as f64/t, t_idx as f64/total as f64*100.0);
    println!("  k to_address (per tile):   {:6.1} cyc/tile   ({:4.1}%)", t_kaddr as f64/t, t_kaddr as f64/total as f64*100.0);
    println!("  k addr_as_u  (per tile):   {:6.1} cyc/tile   ({:4.1}%)", t_kord as f64/t, t_kord as f64/total as f64*100.0);
    println!("  v to_address (per tile):   {:6.1} cyc/tile   ({:4.1}%)", t_vaddr as f64/t, t_vaddr as f64/total as f64*100.0);
    println!("  v addr_as_u  (per tile):   {:6.1} cyc/tile   ({:4.1}%)", t_vord as f64/t, t_vord as f64/total as f64*100.0);
    println!("  next_addr    (per tile):   {:6.1} cyc/tile   ({:4.1}%)", t_next as f64/t, t_next as f64/total as f64*100.0);
    println!("  total traversal:           {:6.1} cyc/tile", total as f64/t);
    // v5's overhead per tile is ~0 (pointer add per slot)
    // kernel time per tile from v5_prof was ~1085 refcyc
    println!("  vs ~1085 cyc/tile compute budget -> traversal is {:.1}% of total",
        total as f64/t / (total as f64/t + 1085.0) * 100.0);
}
