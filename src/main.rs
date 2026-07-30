//! sparse_cml — never-materialise sparse CML1 byte-LM, bare-metal Rust.
//! W = U Vᵀ + S per layer (low-rank escape backbone + contribution-guided sparse spikes),
//! AD written as explicit split/merge duals (see layer.rs / AD_AS_DUALITY.md).

#[cfg(all(feature = "tracy", feature = "alloc-profile"))]
compile_error!("features `tracy` and `alloc-profile` both install a global allocator; choose one");

#[cfg(feature = "alloc-profile")]
mod alloc_profile;

#[cfg(feature = "alloc-profile")]
#[global_allocator]
static GLOBAL: alloc_profile::CountingAllocator = alloc_profile::CountingAllocator;

#[cfg(all(feature = "tracy", not(feature = "alloc-profile")))]
#[global_allocator]
static GLOBAL: tracy_client::ProfiledAllocator<std::alloc::System> =
    tracy_client::ProfiledAllocator::new(std::alloc::System, 0);

mod attention_probe;
mod autodiff;
mod ckpt;
mod cli;
mod control;
mod ctl;
mod dense_kernels;
mod execution_plan;
mod layer;
mod layout;
mod lowrank;
mod model_program;
mod sme2;
mod sparse;
mod tiled;
mod trainer_plan;
mod transformer;

pub use sparsest_ninja_model_trainer::{
    attention_support, budget, electrical, keccak, perf, sampling,
};

use ckpt::{read_header, read_string, rf32, rsc, wf32, write_header, write_string, wsc, KIND_MLP};
use layer::{embed_gather, relu, relu_bwd, Layer};
use memmap2::{Mmap, MmapOptions};
use sampling::Rng;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::time::Instant;

const V: usize = 256;

fn map_corpus(path: &str) -> Mmap {
    let file = File::open(path).unwrap_or_else(|_| panic!("{} missing", path));
    // SAFETY: the corpus is treated as immutable for the process lifetime. Corpus builders
    // publish by atomic rename, so the mapped inode is never modified underneath this map.
    unsafe { MmapOptions::new().map(&file) }
        .unwrap_or_else(|e| panic!("cannot mmap {}: {}", path, e))
}

struct Cfg {
    t: usize,
    de: usize,
    h: u32,
    live1: usize,
    live2: usize,
    rank: usize,
    lr: f32,
    steps: usize,
    churn_every: usize,
    regrow: usize,
    lam: f32,
    seed: u64,
    guided: bool,
    stride: usize,
    structured: bool,
}

/// In-place Fisher–Yates shuffle (for sans-replacement epoch sampling).
fn shuffle(v: &mut [u32], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        let j = rng.uniform_below(i as u64 + 1) as usize;
        v.swap(i, j);
    }
}

fn softmax_ce(logits: &mut [f32], target: usize) -> f32 {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for l in logits.iter() {
        s += (l - mx).exp();
    }
    let logz = mx + s.ln();
    let loss = logz - logits[target];
    for l in logits.iter_mut() {
        *l = (*l - logz).exp();
    }
    loss
}

/// The ONE forward. Used by train and val alike, so no branch (low-rank/sparse) can be
/// present in one path and missing in the other. Returns the intermediates the adjoint needs.
fn forward(
    l1: &mut Layer,
    l2: &mut Layer,
    emb: &[f32],
    ctx: &[u8],
    cfg: &Cfg,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let x = embed_gather(emb, ctx, cfg.de); // gather (dup)
    let hpre = l1.forward(&x); // MERGE: UVᵀx + Sx
    let h = relu(&hpre);
    let logits = l2.forward(&h); // MERGE
    (x, hpre, h, logits)
}

fn main() {
    #[cfg(feature = "tracy")]
    let _tracy_client = {
        let client = tracy_client::Client::start();
        client.set_thread_name("nightroad-main");
        client
    };
    #[cfg(feature = "tracy")]
    let _tracy_process = tracy_client::span!("nightroad process");

    let args = match cli::Args::parse(std::env::args()) {
        Ok(cli::ParseOutcome::Run(args)) => args,
        Ok(cli::ParseOutcome::Help) => {
            print!("{}", cli::help());
            return;
        }
        Err(error) => {
            eprintln!("error: {error}\n\n{}", cli::help());
            std::process::exit(2);
        }
    };
    let args = match args.value("--program").map(str::to_owned) {
        Some(name) => {
            let program = model_program::ExperimentProgram::load_named(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")),
                &name,
            )
            .unwrap_or_else(|error| panic!("cannot select program {name:?}: {error}"));
            let defaults = program
                .legacy_cli_defaults()
                .unwrap_or_else(|error| panic!("program {name:?} is not executable: {error}"));
            eprintln!("# program {name}: typed defaults selected; explicit CLI options override");
            args.with_defaults(defaults)
        }
        None => args,
    };
    args.print_aliases();
    let gf = |k: &str, d: f32| args.f32(k, d);
    let gi = |k: &str, d: i64| args.i64(k, d);
    let gu = |k: &str, d: u64| args.u64(k, d);
    let gs = |k: &str, d: &str| args.string(k, d);
    let data_path = gs("--data", "corpus.bin");
    if gi("--exactcheck", 0) != 0 {
        let mut worst = 0.0f32;
        for s in 0..8 {
            let e = autodiff::check_layer(s);
            println!("seed {} worst rel err {:.3e}", s, e);
            worst = worst.max(e);
        }
        println!(
            "EXACT reverse-mode AD vs hand grads: worst {:.3e}  ({})",
            worst,
            if worst < 1e-4 {
                "PASS — finite diff retired"
            } else {
                "FAIL"
            }
        );
        return;
    }
    if gi("--transformer", 0) != 0 {
        let data = map_corpus(&data_path);
        transformer::run(
            &data,
            gu("--seed", 0),
            gi("--steps", 2000) as usize,
            gi("--structured", 0) != 0,
            &args,
        );
        return;
    }
    let cfg = Cfg {
        t: gi("--t", 8) as usize,
        de: gi("--de", 24) as usize,
        h: gi("--h", 8192) as u32,
        live1: gi("--live1", 60000) as usize,
        live2: gi("--live2", 60000) as usize,
        rank: gi("--rank", 16) as usize,
        lr: gf("--lr", 3e-3),
        steps: gi("--steps", 3000) as usize,
        churn_every: gi("--churn_every", 50) as usize,
        regrow: gi("--regrow", 4000) as usize,
        lam: gf("--lam", 1e-3),
        seed: gu("--seed", 0),
        guided: gi("--guided", 1) != 0,
        stride: gi("--stride", 1) as usize,
        structured: gi("--structured", 0) != 0,
    };
    let din = cfg.t * cfg.de;
    let ambient = cfg.h as u64 * din as u64 + V as u64 * cfg.h as u64;

    let data = map_corpus(&data_path);
    assert!(data.len() <= u32::MAX as usize,
            "the legacy sans-replacement MLP sampler supports corpora up to 4 GiB; use --transformer for the large-corpus path");
    let n_train = (data.len() as f64 * 0.95) as usize;
    // sans-replacement epoch sampling: shuffled pool of train start positions
    let mut starts: Vec<u32> = (0..(n_train - cfg.t - 1))
        .step_by(cfg.stride.max(1))
        .map(|x| x as u32)
        .collect();
    let epoch_len = starts.len();

    let mut rng = Rng::new(cfg.seed);
    let mut emb: Vec<f32> = (0..V * cfg.de).map(|_| rng.next_normal() * 0.02).collect();
    let mut emb_m = vec![0f32; V * cfg.de];
    let mut emb_v = vec![0f32; V * cfg.de];

    let std1 = 0.02
        / (cfg.live1 as f32 / (cfg.h as f32 * din as f32))
            .max(1e-9)
            .sqrt();
    let std2 = 0.02
        / (cfg.live2 as f32 / (V as f32 * cfg.h as f32))
            .max(1e-9)
            .sqrt();
    let mut l1 = Layer::new(
        cfg.h,
        din as u32,
        cfg.live1,
        cfg.rank,
        std1,
        cfg.structured,
        &mut rng,
    );
    let mut l2 = Layer::new(
        V as u32,
        cfg.h,
        cfg.live2,
        cfg.rank,
        std2,
        cfg.structured,
        &mut rng,
    );

    let live = || cfg.live1 + cfg.live2;
    println!(
        "# sparse_cml  ambient {:.3e}  live {}  ({:.1} bps, {:.1}x)  rank {}",
        ambient as f64,
        live(),
        1e4 * live() as f64 / ambient as f64,
        ambient as f64 / live() as f64,
        cfg.rank
    );
    println!(
        "# provenance git_commit={} source_sha3_256={}",
        env!("GIT_COMMIT"),
        env!("SOURCE_SHA3_256")
    );
    println!("step\twall\ttask\tval\tlive\tbps");

    let ckpt_path = gs("--ckpt", "");
    if !ckpt_path.is_empty() {
        if let Some(parent) = std::path::Path::new(&ckpt_path)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent).unwrap_or_else(|error| {
                panic!(
                    "cannot create checkpoint directory {}: {error}",
                    parent.display()
                )
            });
        }
    }
    let ckpt_every = gi("--ckpt_every", 2000) as usize;
    let mut dpos = Rng::new(cfg.seed ^ 0xDA7A);
    let mut shuf = Rng::new(cfg.seed ^ 0x5EED);
    let mut shuf_epoch_state = shuf.state(); // shuf state BEFORE the current epoch's shuffle
    starts.sort_unstable();
    shuffle(&mut starts, &mut shuf);
    let mut cursor = 0usize;
    let mut epoch = 0u32;
    let mut start_step = 0usize;
    let mut run_task = 0.0f64;

    // resume: reproduce the exact sampler permutation from the saved epoch RNG state
    if !ckpt_path.is_empty() && std::path::Path::new(&ckpt_path).exists() {
        let mut f = BufReader::new(File::open(&ckpt_path).unwrap());
        let version = read_header(&mut f, KIND_MLP).expect("MLP checkpoint header");
        let checkpoint_commit =
            read_string(&mut f, 64, "Git commit").expect("checkpoint Git commit");
        let checkpoint_source =
            read_string(&mut f, 64, "source SHA3-256").expect("checkpoint source SHA3-256");
        assert_eq!(
            checkpoint_source,
            env!("SOURCE_SHA3_256"),
            "checkpoint source differs: checkpoint {checkpoint_source}, running {}",
            env!("SOURCE_SHA3_256")
        );
        start_step = rsc(&mut f) as usize;
        epoch = rsc(&mut f) as u32;
        cursor = rsc(&mut f) as usize;
        shuf_epoch_state = rsc(&mut f);
        dpos.set_state(rsc(&mut f));
        rng.set_state(rsc(&mut f));
        let rng_spare = (rsc(&mut f), rsc(&mut f) as u32);
        rng.restore_spare(rng_spare);
        run_task = f64::from_bits(rsc(&mut f));
        emb = rf32(&mut f);
        emb_m = rf32(&mut f);
        emb_v = rf32(&mut f);
        l1.load_into(&mut f);
        l2.load_into(&mut f);
        shuf.set_state(shuf_epoch_state);
        starts.sort_unstable();
        shuffle(&mut starts, &mut shuf); // regenerate current-epoch permutation exactly
        eprintln!(
            "# resumed {} checkpoint {} from git {} at step {} epoch {}",
            version, ckpt_path, checkpoint_commit, start_step, epoch
        );
    }

    let save = |step: usize,
                epoch: u32,
                cursor: usize,
                shuf_epoch_state: u64,
                dpos: &Rng,
                rng: &Rng,
                run_task: f64,
                emb: &[f32],
                emb_m: &[f32],
                emb_v: &[f32],
                l1: &Layer,
                l2: &Layer,
                path: &str| {
        let tmp = format!("{}.tmp", path);
        {
            let mut w = BufWriter::new(File::create(&tmp).unwrap());
            write_header(&mut w, KIND_MLP);
            write_string(&mut w, env!("GIT_COMMIT"));
            write_string(&mut w, env!("SOURCE_SHA3_256"));
            wsc(&mut w, step as u64);
            wsc(&mut w, epoch as u64);
            wsc(&mut w, cursor as u64);
            wsc(&mut w, shuf_epoch_state);
            wsc(&mut w, dpos.state());
            wsc(&mut w, rng.state());
            let spare = rng.spare_state();
            wsc(&mut w, spare.0);
            wsc(&mut w, spare.1 as u64);
            wsc(&mut w, run_task.to_bits());
            wf32(&mut w, emb);
            wf32(&mut w, emb_m);
            wf32(&mut w, emb_v);
            l1.save(&mut w);
            l2.save(&mut w);
        }
        std::fs::rename(&tmp, path).unwrap(); // atomic
    };

    println!(
        "# corpus {} ({:.2}M bytes)  epoch = {} windows (stride {})",
        data_path,
        data.len() as f64 / 1e6,
        epoch_len,
        cfg.stride
    );
    let t0 = Instant::now();
    let (b1, b2, ae) = (0.9f32, 0.999f32, 1e-8f32);

    for step in (start_step + 1)..=cfg.steps {
        // sans-replacement draw; reshuffle at epoch boundary
        if cursor >= starts.len() {
            shuf_epoch_state = shuf.state();
            starts.sort_unstable();
            shuffle(&mut starts, &mut shuf);
            cursor = 0;
            epoch += 1;
        }
        let s = starts[cursor] as usize;
        cursor += 1;
        let ctx = &data[s..s + cfg.t];
        let target = data[s + cfg.t] as usize;

        l1.zero_grad();
        l2.zero_grad();
        let (x, hpre, h, mut logits) = forward(&mut l1, &mut l2, &emb, ctx, &cfg);
        let task = softmax_ce(&mut logits, target); // -> probs
        run_task += task as f64;

        // ---- adjoint: split/merge duals ----
        let mut dlogits = logits;
        dlogits[target] -= 1.0;
        let mut dh = l2.backward(&h, &dlogits); // dual of MERGE
        relu_bwd(&mut dh, &hpre);
        let dx = l1.backward(&x, &dh);

        // CML1 penalty gradient into the sparse parts before Adam. G1: uniform pressure
        // (nursery = young = tenured = 1.0) on this MLP path — nothing generational here.
        let uniform = sparse::GenerationPressure {
            nursery: 1.0,
            young: 1.0,
            tenured: 1.0,
        };
        l1.s.add_penalty_grad(cfg.lam, uniform, 1e-4, 1e3, 1e-4, 1.0, 0.0);
        l2.s.add_penalty_grad(cfg.lam, uniform, 1e-4, 1e3, 1e-4, 1.0, 0.0);
        l1.s.write_ring();
        l2.s.write_ring();

        let t = step as i32;
        l1.adam(cfg.lr, b1, b2, ae, t);
        l2.adam(cfg.lr, b1, b2, ae, t);

        // embed scatter-merge (dual of gather) + Adam on touched rows
        for t_ in 0..cfg.t {
            let e = ctx[t_] as usize * cfg.de;
            for j in 0..cfg.de {
                let g = dx[t_ * cfg.de + j];
                emb_m[e + j] = b1 * emb_m[e + j] + (1.0 - b1) * g;
                emb_v[e + j] = b2 * emb_v[e + j] + (1.0 - b2) * g * g;
                emb[e + j] -= cfg.lr * (emb_m[e + j] / (1.0 - b1.powi(t)))
                    / ((emb_v[e + j] / (1.0 - b2.powi(t))).sqrt() + ae);
            }
        }

        if step % cfg.churn_every == 0 {
            l1.s.regrow_prune(cfg.live1, cfg.regrow, 1e-4, cfg.guided, &mut rng);
            l2.s.regrow_prune(cfg.live2, cfg.regrow, 1e-4, cfg.guided, &mut rng);
        }

        let periodic_report_due = step % 200 == 0;
        if periodic_report_due || step == cfg.steps {
            // A final-only report is a view, not a state transition: extending a completed
            // run from its checkpoint must match a run that never stopped here.
            let final_only_dpos_state = (!periodic_report_due).then(|| dpos.state());
            let mut vl = 0.0f64;
            let nb = 32;
            for _ in 0..nb {
                let vs = n_train
                    + dpos.uniform_below((data.len() - n_train - cfg.t - 1) as u64) as usize;
                let vctx = &data[vs..vs + cfg.t];
                let vt = data[vs + cfg.t] as usize;
                let (_, _, _, mut lg) = forward(&mut l1, &mut l2, &emb, vctx, &cfg); // SAME forward
                vl += softmax_ce(&mut lg, vt) as f64;
            }
            println!(
                "{}\t{:.1}\t{:.4}\t{:.4}\t{}\t{:.1}",
                step,
                t0.elapsed().as_secs_f32(),
                run_task / 200.0,
                vl / nb as f64,
                live(),
                1e4 * live() as f64 / ambient as f64
            );
            if periodic_report_due {
                run_task = 0.0;
            } else if let Some(state) = final_only_dpos_state {
                dpos.set_state(state);
            }
        }

        if !ckpt_path.is_empty() && (step % ckpt_every == 0 || step == cfg.steps) {
            save(
                step,
                epoch,
                cursor,
                shuf_epoch_state,
                &dpos,
                &rng,
                run_task,
                &emb,
                &emb_m,
                &emb_v,
                &l1,
                &l2,
                &ckpt_path,
            );
        }
    }
    println!("# done {:.1}s", t0.elapsed().as_secs_f32());
}
