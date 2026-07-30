//! A transformer stack (mini_qwen reference), every nn.Linear replaced by
//! the never-materialize sparse operator Layer = U Vᵀ + S. B=1, hand-AD.
//! Block (pre-norm): a = x + Attn(RMSNorm(x)); y = a + SwiGLU(RMSNorm(a)).
//! RoPE on q,k. Causal next-byte and bidirectional final-next-byte objectives share the
//! same hand-written adjoint. Tied embedding (input gather + output projection).

use crate::dense_kernels::{FloatBuffer, TokenMatrix, TokenMatrixWriter};
use crate::layer::{Layer, LinearFanout, LinearFanoutAdjoint, SequenceKernel};
use crate::sampling::Rng;
use numerical_layout::{Dense, Layout};
use sparsest_ninja_model_trainer::prime_attention_8::{
    PrimeAdjoint8, PrimeAttention8, PrimeBackwardWorkspace8, PrimeOutput8, PrimeTape8,
};
use std::mem::MaybeUninit;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttentionImpl {
    Materialized,
    Online,
    DenseBidirectional,
    PrimeChunksRolling,
    PrimeChunksCausal,
    Expander {
        degree: usize,
        local_radius: usize,
        switches_per_edge: usize,
    },
}

impl AttentionImpl {
    fn final_next_byte(self) -> bool {
        matches!(
            self,
            Self::DenseBidirectional | Self::PrimeChunksRolling | Self::Expander { .. }
        )
    }

    fn rolling_prefixes(self) -> bool {
        matches!(self, Self::PrimeChunksRolling)
    }

    fn optimizer_objectives_per_window(self, tokens: usize) -> usize {
        if self.rolling_prefixes() || !self.final_next_byte() {
            tokens
        } else {
            1
        }
    }

    fn uses_prime_chunks(self) -> bool {
        matches!(self, Self::PrimeChunksRolling | Self::PrimeChunksCausal)
    }

    fn prime_chunks_causal(self) -> bool {
        matches!(self, Self::PrimeChunksCausal)
    }

    fn save_identity(self, writer: &mut impl std::io::Write) {
        use crate::ckpt::wsc;
        let (tag, parameters) = match self {
            Self::Materialized => (0, [0, 0, 0]),
            Self::Online => (1, [0, 0, 0]),
            Self::DenseBidirectional => (2, [0, 0, 0]),
            Self::PrimeChunksRolling => (3, [0, 0, 0]),
            Self::PrimeChunksCausal => (5, [0, 0, 0]),
            Self::Expander {
                degree,
                local_radius,
                switches_per_edge,
            } => (
                4,
                [degree as u64, local_radius as u64, switches_per_edge as u64],
            ),
        };
        wsc(writer, tag);
        for parameter in parameters {
            wsc(writer, parameter);
        }
    }

    fn load_identity(reader: &mut impl std::io::Read) -> Result<Self, String> {
        use crate::ckpt::rsc;
        let tag = rsc(reader);
        let parameters = [rsc(reader), rsc(reader), rsc(reader)];
        match tag {
            0 => Ok(Self::Materialized),
            1 => Ok(Self::Online),
            2 => Ok(Self::DenseBidirectional),
            3 => Ok(Self::PrimeChunksRolling),
            5 => Ok(Self::PrimeChunksCausal),
            4 => Ok(Self::Expander {
                degree: parameters[0] as usize,
                local_radius: parameters[1] as usize,
                switches_per_edge: parameters[2] as usize,
            }),
            _ => Err(format!("unknown checkpoint attention tag {tag}")),
        }
    }
}

fn prime_kernel_name(cfg: &Cfg, static_enabled: bool) -> &'static str {
    if !cfg.attention_impl.uses_prime_chunks() {
        return "not-prime";
    }
    if !static_enabled {
        return "sgemm-reference";
    }
    if cfg.n_head != cfg.n_kv_head || cfg.d_head % 8 != 0 {
        return "sgemm-fallback";
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return "static-mr8x8-avx2-fma+packed-reverse";
    }
    "static-mr8x8-scalar-fallback+packed-reverse"
}

fn save_sequence_kernel_identity(kernel: SequenceKernel, writer: &mut impl std::io::Write) {
    crate::ckpt::wsc(
        writer,
        match kernel {
            SequenceKernel::Scalar => 0,
            SequenceKernel::Panel => 1,
        },
    );
}

fn load_sequence_kernel_identity(
    reader: &mut impl std::io::Read,
) -> Result<SequenceKernel, String> {
    match crate::ckpt::rsc(reader) {
        0 => Ok(SequenceKernel::Scalar),
        1 => Ok(SequenceKernel::Panel),
        tag => Err(format!("unknown checkpoint sequence-kernel tag {tag}")),
    }
}

#[derive(Clone, Copy)]
pub struct Cfg {
    pub d_model: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub d_head: usize,
    pub d_ff: usize,
    pub seq_len: usize,
    pub vocab: usize,
    pub live: usize,
    pub rank: usize,
    pub structured: bool,
    pub rope_theta: f32,
    pub gemma4: bool,
    pub perf_events: bool,
    pub attention_impl: AttentionImpl,
    pub prime_chunk_cycle: [usize; 5],
    pub sequence_kernel: SequenceKernel,
}

fn silu(z: f32) -> f32 {
    z / (1.0 + (-z).exp())
}
fn dsilu(z: f32) -> f32 {
    let s = 1.0 / (1.0 + (-z).exp());
    s * (1.0 + z * (1.0 - s))
}
fn gelu_tanh(x: f32) -> f32 {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
}
fn dgelu_tanh(x: f32) -> f32 {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    let u = k * (x + 0.044_715 * x * x * x);
    let th = u.tanh();
    0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * k * (1.0 + 3.0 * 0.044_715 * x * x)
}

#[derive(Clone, Copy, Debug)]
struct AttnSpec {
    n_head: usize,
    n_kv_head: usize,
    d_head: usize,
    window: Option<usize>,
    rope_theta: f32,
    rotary_dim: usize,
    shared_kv_projection: bool,
}

/// Ragged query rows packed into one affine buffer per head. Row boundaries
/// are shared across heads; the dense layout supplies the exact head stride.
struct AttentionWeights {
    layout: Dense<2>,
    row_offsets: Vec<usize>,
    data: FloatBuffer,
}

enum StaticPrimeCache {
    P29(PrimeAttention8<29>, PrimeTape8<29>),
    P37(PrimeAttention8<37>, PrimeTape8<37>),
    P53(PrimeAttention8<53>, PrimeTape8<53>),
    P71(PrimeAttention8<71>, PrimeTape8<71>),
    P89(PrimeAttention8<89>, PrimeTape8<89>),
}

impl StaticPrimeCache {
    fn forward(
        width: usize,
        tokens: usize,
        heads: usize,
        lanes: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        scale: f32,
        causal: bool,
    ) -> (Self, Vec<f32>) {
        macro_rules! run {
            ($prime:literal, $variant:ident) => {{
                let attention =
                    PrimeAttention8::<$prime>::from_token_major(tokens, heads, lanes, q, k, v);
                let (output, tape) = if causal {
                    attention.forward_causal(scale)
                } else {
                    attention.forward(scale)
                };
                (Self::$variant(attention, tape), output.to_token_major())
            }};
        }
        match width {
            29 => run!(29, P29),
            37 => run!(37, P37),
            53 => run!(53, P53),
            71 => run!(71, P71),
            89 => run!(89, P89),
            _ => panic!("static prime kernel has no const specialization for P={width}"),
        }
    }

    fn probability_row(&self, query: usize, head: usize) -> &[f32] {
        match self {
            Self::P29(_, tape) => tape.probability_row(query, head),
            Self::P37(_, tape) => tape.probability_row(query, head),
            Self::P53(_, tape) => tape.probability_row(query, head),
            Self::P71(_, tape) => tape.probability_row(query, head),
            Self::P89(_, tape) => tape.probability_row(query, head),
        }
    }

    fn logsumexp(&self, query: usize, head: usize) -> f32 {
        match self {
            Self::P29(_, tape) => tape.logsumexp(query, head),
            Self::P37(_, tape) => tape.logsumexp(query, head),
            Self::P53(_, tape) => tape.logsumexp(query, head),
            Self::P71(_, tape) => tape.logsumexp(query, head),
            Self::P89(_, tape) => tape.logsumexp(query, head),
        }
    }

    fn backward(&self, output_adjoint: &[f32], scale: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        macro_rules! run {
            ($attention:expr, $tape:expr, $prime:literal) => {{
                let packed_output = PrimeOutput8::<$prime>::from_token_major(
                    $attention.tokens(),
                    $attention.heads(),
                    $attention.lanes(),
                    output_adjoint,
                );
                let mut workspace = PrimeBackwardWorkspace8::<$prime>::new($attention);
                let mut adjoint = PrimeAdjoint8::<$prime>::zeros($attention);
                $attention.backward_into(
                    $tape,
                    &packed_output,
                    scale,
                    &mut workspace,
                    &mut adjoint,
                );
                adjoint.to_token_major($attention)
            }};
        }
        match self {
            Self::P29(attention, tape) => run!(attention, tape, 29),
            Self::P37(attention, tape) => run!(attention, tape, 37),
            Self::P53(attention, tape) => run!(attention, tape, 53),
            Self::P71(attention, tape) => run!(attention, tape, 71),
            Self::P89(attention, tape) => run!(attention, tape, 89),
        }
    }
}

impl AttentionWeights {
    fn zeros(heads: usize, row_lengths: impl IntoIterator<Item = usize>) -> Self {
        let mut row_offsets = vec![0];
        for length in row_lengths {
            row_offsets.push(row_offsets.last().copied().unwrap() + length);
        }
        let values_per_head = *row_offsets.last().unwrap();
        let layout = Dense::row([values_per_head, heads]);
        Self {
            data: FloatBuffer::zeros(layout.len()),
            layout,
            row_offsets,
        }
    }

    fn row(&self, head: usize, query: usize) -> &[f32] {
        let lo = self.row_offsets[query];
        let hi = self.row_offsets[query + 1];
        let start = self
            .layout
            .to_address([lo, head])
            .expect("valid attention row");
        &self.data.as_slice()[start..start + hi - lo]
    }

    fn row_mut(&mut self, head: usize, query: usize) -> &mut [f32] {
        let lo = self.row_offsets[query];
        let hi = self.row_offsets[query + 1];
        let start = self
            .layout
            .to_address([lo, head])
            .expect("valid attention row");
        &mut self.data.as_mut_slice()[start..start + hi - lo]
    }
}

fn layer_spec(cfg: &Cfg, layer: usize) -> AttnSpec {
    if cfg.gemma4 {
        let full = crate::budget::gemma4_31b::is_full_attention(layer);
        AttnSpec {
            n_head: 32,
            n_kv_head: if full { 4 } else { 16 },
            d_head: if full { 512 } else { 256 },
            window: if full { None } else { Some(1_024) },
            rope_theta: if full { 1_000_000.0 } else { 10_000.0 },
            rotary_dim: if full { 128 } else { 256 },
            shared_kv_projection: full,
        }
    } else {
        AttnSpec {
            n_head: cfg.n_head,
            n_kv_head: cfg.n_kv_head,
            d_head: cfg.d_head,
            window: None,
            rope_theta: cfg.rope_theta,
            rotary_dim: cfg.d_head,
            shared_kv_projection: false,
        }
    }
}

/// RMSNorm with dense weight + Adam.
struct Rms {
    w: Vec<f32>,
    g: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    eps: f32,
}
impl Rms {
    fn new(d: usize) -> Self {
        Rms {
            w: vec![1.0; d],
            g: vec![0.0; d],
            m: vec![0.0; d],
            v: vec![0.0; d],
            eps: 1e-6,
        }
    }
    fn zero_grad(&mut self) {
        for x in self.g.iter_mut() {
            *x = 0.0;
        }
    }
    fn save(&self, w: &mut impl std::io::Write) {
        crate::ckpt::wf32(w, &self.w);
        crate::ckpt::wf32(w, &self.m);
        crate::ckpt::wf32(w, &self.v);
    }
    fn load(&mut self, r: &mut impl std::io::Read) {
        self.w = crate::ckpt::rf32(r);
        self.m = crate::ckpt::rf32(r);
        self.v = crate::ckpt::rf32(r);
        self.g = vec![0.0; self.w.len()];
    }
    fn scale_grad(&mut self, f: f32) {
        for x in self.g.iter_mut() {
            *x *= f;
        }
    }
    fn forward_into(&self, x: &[f32], output: &mut [f32]) -> f32 {
        let d = x.len();
        assert_eq!(output.len(), d);
        let s = x.iter().map(|v| v * v).sum::<f32>() / d as f32 + self.eps;
        let r = s.powf(-0.5);
        for ((output, &xi), &wi) in output.iter_mut().zip(x).zip(&self.w) {
            *output = wi * xi * r;
        }
        r
    }
    fn forward_write(&self, x: &[f32], output: &mut [MaybeUninit<f32>]) -> f32 {
        let d = x.len();
        assert_eq!(output.len(), d);
        let s = x.iter().map(|v| v * v).sum::<f32>() / d as f32 + self.eps;
        let r = s.powf(-0.5);
        for ((output, &xi), &wi) in output.iter_mut().zip(x).zip(&self.w) {
            output.write(wi * xi * r);
        }
        r
    }
    fn forward_residual_write(
        &self,
        x: &[f32],
        residual: &[f32],
        output: &mut [MaybeUninit<f32>],
    ) -> f32 {
        let d = x.len();
        assert_eq!(residual.len(), d);
        assert_eq!(output.len(), d);
        let s = x.iter().map(|v| v * v).sum::<f32>() / d as f32 + self.eps;
        let r = s.powf(-0.5);
        for (((output, &xi), &wi), &residual) in output.iter_mut().zip(x).zip(&self.w).zip(residual)
        {
            output.write(wi * xi * r + residual);
        }
        r
    }
    /// Adds dx into `output`; accumulates parameter adjoints.
    fn backward_add(&mut self, x: &[f32], r: f32, dy: &[f32], output: &mut [f32]) {
        let d = x.len();
        assert_eq!(dy.len(), d);
        assert_eq!(output.len(), d);
        let mut c = 0.0f32;
        for i in 0..d {
            self.g[i] += dy[i] * x[i] * r;
            c += self.w[i] * x[i] * dy[i];
        }
        let r3 = r * r * r;
        for i in 0..d {
            output[i] += self.w[i] * r * dy[i] - x[i] * r3 * c / d as f32;
        }
    }
    /// Writes a fresh `dx`; accumulates parameter adjoints.
    fn backward_write(&mut self, x: &[f32], r: f32, dy: &[f32], output: &mut [MaybeUninit<f32>]) {
        let d = x.len();
        assert_eq!(dy.len(), d);
        assert_eq!(output.len(), d);
        let mut c = 0.0f32;
        for i in 0..d {
            self.g[i] += dy[i] * x[i] * r;
            c += self.w[i] * x[i] * dy[i];
        }
        let r3 = r * r * r;
        for i in 0..d {
            output[i].write(self.w[i] * r * dy[i] - x[i] * r3 * c / d as f32);
        }
    }
    fn adam(&mut self, lr: f32, b1: f32, b2: f32, eps: f32, t: i32) {
        let (bc1, bc2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        for i in 0..self.w.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * self.g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * self.g[i] * self.g[i];
            self.w[i] -= lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + eps);
        }
    }
}

fn unit_rms_forward_write(x: &[f32], eps: f32, output: &mut [MaybeUninit<f32>]) -> f32 {
    assert_eq!(output.len(), x.len());
    let r = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).powf(-0.5);
    for (output, &value) in output.iter_mut().zip(x) {
        output.write(value * r);
    }
    r
}

fn unit_rms_backward_write(x: &[f32], r: f32, dy: &[f32], output: &mut [MaybeUninit<f32>]) {
    assert_eq!(x.len(), dy.len());
    assert_eq!(output.len(), x.len());
    let d = x.len();
    let c = x.iter().zip(dy).map(|(&xi, &gi)| xi * gi).sum::<f32>();
    let r3 = r * r * r;
    for i in 0..d {
        output[i].write(r * dy[i] - x[i] * r3 * c / d as f32);
    }
}

struct Block {
    spec: AttnSpec,
    attention_support: Option<crate::attention_support::RegularSupport>,
    n1: Rms,
    q_norm: Rms,
    k_norm: Rms,
    post_attn: Rms,
    wq: Layer,
    wk: Layer,
    wv: Option<Layer>,
    wo: Layer,
    n2: Rms,
    post_ff: Rms,
    wg: Layer,
    wu: Layer,
    wd: Layer,
}

impl Block {
    /// Stable projection slots: q=0, k=1, v=2, o=3, gate=4, up=5, down=6.
    /// Full-attention Gemma-4 blocks deliberately have no slot-2 matrix.
    fn each_layer_mut<F: FnMut(u64, &mut Layer)>(&mut self, mut f: F) {
        f(0, &mut self.wq);
        f(1, &mut self.wk);
        if let Some(wv) = self.wv.as_mut() {
            f(2, wv);
        }
        f(3, &mut self.wo);
        f(4, &mut self.wg);
        f(5, &mut self.wu);
        f(6, &mut self.wd);
    }
    fn each_layer<F: FnMut(u64, &Layer)>(&self, mut f: F) {
        f(0, &self.wq);
        f(1, &self.wk);
        if let Some(wv) = self.wv.as_ref() {
            f(2, wv);
        }
        f(3, &self.wo);
        f(4, &self.wg);
        f(5, &self.wu);
        f(6, &self.wd);
    }
}

pub struct Model {
    pub cfg: Cfg,
    emb: Vec<f32>,
    emb_g: Vec<f32>,
    emb_m: Vec<f32>,
    emb_v: Vec<f32>,
    blocks: Vec<Block>,
    norm_f: Rms,
    perf: crate::perf::Profiler,
    attention_probe: Option<AttentionProbeSpec>,
    attention_probe_emitted: bool,
    prime_static_enabled: bool,
}

#[derive(Clone, Debug)]
struct AttentionProbeSpec {
    layer: Option<usize>,
    head: Option<usize>,
    query: Option<usize>,
    reconstruction_budgets: Vec<usize>,
    control_seed: Option<crate::sampling::ExperimentSeed>,
}

#[derive(Clone, Copy, Debug)]
struct G8EdgeMeta {
    matrix_id: u64,
    row_tile: u32,
    col_tile: u32,
}

#[derive(Clone, Copy, Debug)]
struct G8Candidate {
    meta: G8EdgeMeta,
    u: usize,
    v: usize,
    conductance: f64,
}

// cross-path, log(resolved |dphi|), raw |dphi|, conductance, tile id
type QuietCandidateScore = (bool, f64, f64, f64, (u32, u32));

fn rank_quiet_cross_candidates(xs: &mut [QuietCandidateScore]) {
    xs.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.4.cmp(&b.4))
    });
}

#[derive(Clone, Copy, Debug, Default)]
pub struct G8Stats {
    pub nodes: usize,
    pub edges: usize,
    pub paths: usize,
    pub selected_projection_tiles: usize,
    pub leverage_candidate_tiles: usize,
    pub selected_leverage_tiles: usize,
    pub bridge_candidate_tiles: usize,
    pub selected_bridge_tiles: usize,
    pub quiet_candidate_tiles: usize,
    pub quiet_cross_candidate_tiles: usize,
    pub selected_quiet_tiles: usize,
    pub selected_quiet_cross_tiles: usize,
    pub quiet_cross_candidate_mean_dphi: f64,
    pub selected_quiet_cross_mean_dphi: f64,
    pub quiet_cross_candidate_geomean_dphi: f64,
    pub selected_quiet_cross_geomean_dphi: f64,
    pub quiet_dphi_resolution_floor: f64,
    pub clipped_conductance_edges: usize,
    pub factor_steps: usize,
    pub factor_milliseconds: f64,
    pub solve_iterations: usize,
    pub sketch_solve_iterations: usize,
    pub relative_residual: f64,
    pub reverse_current_fraction: f64,
}

fn ceil_tiles(n: usize, tile: u32) -> usize {
    n.div_ceil(tile as usize)
}

fn append_g8_projection(
    edges: &mut Vec<crate::electrical::Edge>,
    meta: &mut Vec<Option<G8EdgeMeta>>,
    matrix_id: u64,
    tiles: &[(u32, u32, f64)],
    input_base: usize,
    output_base: usize,
    output_map: &std::collections::BTreeMap<u32, usize>,
    row_scale_num: usize,
    row_scale_den: usize,
) {
    for &(rt, ct, conductance) in tiles {
        let mapped_rt = (rt as usize * row_scale_num / row_scale_den.max(1)) as u32;
        let Some(&ro) = output_map.get(&mapped_rt) else {
            continue;
        };
        edges.push(crate::electrical::Edge {
            u: input_base + ct as usize,
            v: output_base + ro,
            conductance: conductance.max(1.0e-18),
        });
        meta.push(Some(G8EdgeMeta {
            matrix_id,
            row_tile: rt,
            col_tile: ct,
        }));
    }
}

fn append_g8_candidates(
    out: &mut Vec<G8Candidate>,
    matrix_id: u64,
    candidates: &[(u32, u32, f64)],
    input_base: usize,
    output_base: usize,
    output_map: &std::collections::BTreeMap<u32, usize>,
    row_scale_num: usize,
    row_scale_den: usize,
) {
    for &(rt, ct, conductance) in candidates {
        let mapped_rt = (rt as usize * row_scale_num / row_scale_den.max(1)) as u32;
        if let Some(&ro) = output_map.get(&mapped_rt) {
            out.push(G8Candidate {
                meta: G8EdgeMeta {
                    matrix_id,
                    row_tile: rt,
                    col_tile: ct,
                },
                u: input_base + ct as usize,
                v: output_base + ro,
                conductance: conductance.max(1.0e-18),
            });
        }
    }
}

impl Model {
    pub fn new(cfg: Cfg, seed: u64, young_promote_after: u16, rng: &mut Rng) -> Self {
        assert!(cfg.n_layer > 0);
        if cfg.gemma4 {
            assert_eq!(cfg.d_model, crate::budget::gemma4_31b::D_MODEL);
            assert_eq!(cfg.d_ff, crate::budget::gemma4_31b::D_FF);
            assert_eq!(cfg.n_layer, crate::budget::gemma4_31b::N_LAYER);
        } else {
            assert!(cfg.n_head > 0 && cfg.n_kv_head > 0);
            assert_eq!(
                cfg.n_head % cfg.n_kv_head,
                0,
                "query heads must group evenly over KV heads"
            );
            assert_eq!(
                cfg.n_head * cfg.d_head,
                cfg.d_model,
                "mini attention width must equal d_model"
            );
            assert_eq!(cfg.d_head % 2, 0, "RoPE head width must be even");
        }
        let d = cfg.d_model;
        let emb: Vec<f32> = (0..cfg.vocab * d)
            .map(|_| rng.next_normal() * 0.02)
            .collect();
        let mut capacities = Vec::with_capacity(cfg.n_layer * 7);
        for bi in 0..cfg.n_layer {
            let spec = layer_spec(&cfg, bi);
            let hd = spec.n_head * spec.d_head;
            let kv_hd = spec.n_kv_head * spec.d_head;
            capacities.extend([hd * d, kv_hd * d]);
            if !spec.shared_kv_projection {
                capacities.push(kv_hd * d);
            }
            capacities.extend([d * hd, cfg.d_ff * d, cfg.d_ff * d, d * cfg.d_ff]);
        }
        let minimums = vec![1usize; capacities.len()];
        let mut live_by_matrix = crate::budget::apportion_exact(&capacities, &minimums, cfg.live)
            .expect("invalid global sparse-coordinate budget")
            .into_iter();
        // `matrix_id` must be stable + distinct per projection so the coordinate-keyed age
        // stagger is reproducible and uncorrelated across matrices.
        let mut mk = |rows: usize, cols: usize, matrix_id: u64, rng: &mut Rng| {
            let eff_live = live_by_matrix
                .next()
                .expect("one budget allocation per matrix");
            let std = 0.02
                / (eff_live as f32 / (rows as f32 * cols as f32))
                    .max(1e-9)
                    .sqrt();
            let mut l = Layer::new(
                rows as u32,
                cols as u32,
                eff_live,
                cfg.rank,
                std,
                cfg.structured,
                rng,
            );
            l.stagger_young(seed, matrix_id, young_promote_after);
            l
        };
        const PROJ_PER_BLOCK: u64 = 7; // stable slots: q k v o gate up down
        let mut blocks = Vec::new();
        for bi in 0..cfg.n_layer {
            let spec = layer_spec(&cfg, bi);
            let hd = spec.n_head * spec.d_head;
            let kv_hd = spec.n_kv_head * spec.d_head;
            let base = bi as u64 * PROJ_PER_BLOCK;
            let wq = mk(hd, d, base, rng);
            let wk = mk(kv_hd, d, base + 1, rng);
            let wv = if spec.shared_kv_projection {
                None
            } else {
                Some(mk(kv_hd, d, base + 2, rng))
            };
            let wo = mk(d, hd, base + 3, rng);
            let wg = mk(cfg.d_ff, d, base + 4, rng);
            let wu = mk(cfg.d_ff, d, base + 5, rng);
            let wd = mk(d, cfg.d_ff, base + 6, rng);
            let attention_support = match cfg.attention_impl {
                AttentionImpl::DenseBidirectional => {
                    Some(crate::attention_support::RegularSupport {
                        incoming: vec![(0..cfg.seq_len).collect(); cfg.seq_len],
                        proposed_switches: 0,
                        accepted_switches: 0,
                    })
                }
                AttentionImpl::PrimeChunksRolling => {
                    Some(crate::attention_support::dense_chunk_support(
                        cfg.seq_len,
                        cfg.prime_chunk_cycle[bi % cfg.prime_chunk_cycle.len()],
                    ))
                }
                AttentionImpl::PrimeChunksCausal => {
                    Some(crate::attention_support::causal_chunk_support(
                        cfg.seq_len,
                        cfg.prime_chunk_cycle[bi % cfg.prime_chunk_cycle.len()],
                    ))
                }
                AttentionImpl::Expander {
                    degree,
                    local_radius,
                    switches_per_edge,
                } => {
                    let mut support = crate::attention_support::strict_regular_path_covers(
                        cfg.seq_len,
                        degree,
                        switches_per_edge,
                        crate::sampling::ExperimentSeed::from_u64(seed),
                        bi as u64,
                    );
                    crate::attention_support::add_local_radius(&mut support.incoming, local_radius);
                    Some(support)
                }
                _ => None,
            };
            blocks.push(Block {
                spec,
                attention_support,
                n1: Rms::new(d),
                q_norm: Rms::new(spec.d_head),
                k_norm: Rms::new(spec.d_head),
                post_attn: Rms::new(d),
                wq,
                wk,
                wv,
                wo,
                n2: Rms::new(d),
                post_ff: Rms::new(d),
                wg,
                wu,
                wd,
            });
        }
        debug_assert!(live_by_matrix.next().is_none());
        let emb_n = emb.len();
        Model {
            cfg,
            emb,
            emb_g: vec![0.0; emb_n],
            emb_m: vec![0.0; emb_n],
            emb_v: vec![0.0; emb_n],
            blocks,
            norm_f: Rms::new(d),
            perf: crate::perf::Profiler::new(cfg.perf_events),
            attention_probe: None,
            attention_probe_emitted: false,
            prime_static_enabled: true,
        }
    }

    fn configure_attention_probe(
        &mut self,
        layer: Option<usize>,
        head: Option<usize>,
        query: Option<usize>,
        reconstruction_budgets: Vec<usize>,
        control_seed: Option<crate::sampling::ExperimentSeed>,
    ) {
        if let Some(layer) = layer {
            assert!(
                layer < self.cfg.n_layer,
                "attention probe layer {layer} is out of range"
            );
        }
        if let Some(head) = head {
            assert!(
                head < self.cfg.n_head,
                "attention probe head {head} is out of range"
            );
        }
        if let Some(query) = query {
            assert!(
                query < self.cfg.seq_len,
                "attention probe query {query} is out of range"
            );
        }
        self.attention_probe = Some(AttentionProbeSpec {
            layer,
            head,
            query,
            reconstruction_budgets,
            control_seed,
        });
        self.attention_probe_emitted = false;
    }

    fn rope(v: &mut [f32], t: usize, spec: AttnSpec) {
        let dh = spec.d_head;
        let half = spec.rotary_dim / 2;
        for h in 0..(v.len() / dh) {
            let b = h * dh;
            for m in 0..half {
                // Proportional RoPE keeps the FULL head width in the exponent even when
                // only a prefix rotates (Gemma-4 full attention: 128/512 dimensions).
                let freq = 1.0 / spec.rope_theta.powf((2 * m) as f32 / dh as f32);
                let (c, s) = ((t as f32 * freq).cos(), (t as f32 * freq).sin());
                let (x1, x2) = (v[b + m], v[b + m + half]);
                v[b + m] = x1 * c - x2 * s;
                v[b + m + half] = x2 * c + x1 * s;
            }
        }
    }
    fn rope_bwd(dv: &mut [f32], t: usize, spec: AttnSpec) {
        let dh = spec.d_head;
        let half = spec.rotary_dim / 2;
        for h in 0..(dv.len() / dh) {
            let b = h * dh;
            for m in 0..half {
                let freq = 1.0 / spec.rope_theta.powf((2 * m) as f32 / dh as f32);
                let (c, s) = ((t as f32 * freq).cos(), (t as f32 * freq).sin());
                let (d1, d2) = (dv[b + m], dv[b + m + half]);
                dv[b + m] = d1 * c + d2 * s;
                dv[b + m + half] = -d1 * s + d2 * c;
            }
        }
    }

    pub fn zero_grad(&mut self) {
        for g in self.emb_g.iter_mut() {
            *g = 0.0;
        }
        self.norm_f.zero_grad();
        for bl in self.blocks.iter_mut() {
            bl.n1.zero_grad();
            bl.n2.zero_grad();
            bl.post_attn.zero_grad();
            bl.post_ff.zero_grad();
            bl.q_norm.zero_grad();
            bl.k_norm.zero_grad();
            bl.wq.zero_grad();
            bl.wk.zero_grad();
            if let Some(wv) = bl.wv.as_mut() {
                wv.zero_grad();
            }
            bl.wo.zero_grad();
            bl.wg.zero_grad();
            bl.wu.zero_grad();
            bl.wd.zero_grad();
        }
    }

    pub fn set_side_energy_tracking(&mut self, enabled: bool) {
        for block in &mut self.blocks {
            block.wq.set_side_energy_tracking(enabled);
            block.wk.set_side_energy_tracking(enabled);
            if let Some(wv) = &mut block.wv {
                wv.set_side_energy_tracking(enabled);
            }
            block.wo.set_side_energy_tracking(enabled);
            block.wg.set_side_energy_tracking(enabled);
            block.wu.set_side_energy_tracking(enabled);
            block.wd.set_side_energy_tracking(enabled);
        }
    }

    /// Minibatch hooks. Snapshot sparse grads before each example; fold g_b² after each;
    /// finalize normalizes ALL grads by B (Σg→mean g) and sparse energy by B (Σg²→mean g²).
    pub fn mb_snapshot(&mut self) {
        for bl in self.blocks.iter_mut() {
            bl.wq.mb_snapshot();
            bl.wk.mb_snapshot();
            if let Some(wv) = bl.wv.as_mut() {
                wv.mb_snapshot();
            }
            bl.wo.mb_snapshot();
            bl.wg.mb_snapshot();
            bl.wu.mb_snapshot();
            bl.wd.mb_snapshot();
        }
    }
    pub fn mb_accum(&mut self) {
        for bl in self.blocks.iter_mut() {
            bl.wq.mb_accum();
            bl.wk.mb_accum();
            if let Some(wv) = bl.wv.as_mut() {
                wv.mb_accum();
            }
            bl.wo.mb_accum();
            bl.wg.mb_accum();
            bl.wu.mb_accum();
            bl.wd.mb_accum();
        }
    }
    pub fn mb_finalize(&mut self, b: f32) {
        let inv = 1.0 / b;
        for g in self.emb_g.iter_mut() {
            *g *= inv;
        }
        self.norm_f.scale_grad(inv);
        for bl in self.blocks.iter_mut() {
            bl.n1.scale_grad(inv);
            bl.n2.scale_grad(inv);
            bl.post_attn.scale_grad(inv);
            bl.post_ff.scale_grad(inv);
            bl.q_norm.scale_grad(inv);
            bl.k_norm.scale_grad(inv);
            bl.wq.mb_finalize(b);
            bl.wk.mb_finalize(b);
            if let Some(wv) = bl.wv.as_mut() {
                wv.mb_finalize(b);
            }
            bl.wo.mb_finalize(b);
            bl.wg.mb_finalize(b);
            bl.wu.mb_finalize(b);
            bl.wd.mb_finalize(b);
        }
    }
    pub fn mb_finalize_grad_only(&mut self, b: f32) {
        let inv = 1.0 / b;
        for g in self.emb_g.iter_mut() {
            *g *= inv;
        }
        self.norm_f.scale_grad(inv);
        for bl in self.blocks.iter_mut() {
            bl.n1.scale_grad(inv);
            bl.n2.scale_grad(inv);
            bl.post_attn.scale_grad(inv);
            bl.post_ff.scale_grad(inv);
            bl.q_norm.scale_grad(inv);
            bl.k_norm.scale_grad(inv);
            bl.wq.mb_finalize_grad_only(b);
            bl.wk.mb_finalize_grad_only(b);
            if let Some(wv) = bl.wv.as_mut() {
                wv.mb_finalize_grad_only(b);
            }
            bl.wo.mb_finalize_grad_only(b);
            bl.wg.mb_finalize_grad_only(b);
            bl.wu.mb_finalize_grad_only(b);
            bl.wd.mb_finalize_grad_only(b);
        }
    }

    /// Full forward+backward for one sequence; returns mean cross-entropy loss and fills grads.
    pub fn loss_and_grad(&mut self, tokens: &[usize], targets: &[usize], grad: bool) -> f32 {
        assert!(
            !tokens.is_empty() && tokens.len() <= self.cfg.seq_len,
            "runtime token length {} must be in 1..={} for the configured attention capacity",
            tokens.len(),
            self.cfg.seq_len,
        );
        assert_eq!(
            targets.len(),
            tokens.len(),
            "one target slot is required per input token; final-answer objectives ignore the known-context slots"
        );
        self.loss_and_grad_inner(tokens, targets, grad)
    }

    /// Literal autoregressive reveal order for dense prime chunks.
    ///
    /// Prefix `1..=i` is the complete physical input for prediction `i+1`; no padding or
    /// unrevealed token is present in the attention problem. Gradients accumulate over
    /// prefixes. Sparse contribution energy records each prefix prediction separately.
    pub fn rolling_prefix_loss_and_grad(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        grad: bool,
        track_contributions: bool,
    ) -> f32 {
        assert!(
            self.cfg.attention_impl.rolling_prefixes(),
            "rolling-prefix evaluation is reserved for prefix-trained attention"
        );
        assert_eq!(tokens.len(), targets.len());
        assert!(!tokens.is_empty() && tokens.len() <= self.cfg.seq_len);
        let mut loss = 0.0f32;
        for end in 1..=tokens.len() {
            if grad && track_contributions {
                self.mb_snapshot();
            }
            loss += self.loss_and_grad(&tokens[..end], &targets[..end], grad);
            if grad && track_contributions {
                self.mb_accum();
            }
        }
        loss / tokens.len() as f32
    }

    pub fn mean_objective_loss(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        if self.cfg.attention_impl.rolling_prefixes() {
            self.rolling_prefix_loss_and_grad(tokens, targets, false, false)
        } else {
            let objectives = if self.cfg.attention_impl.final_next_byte() {
                1
            } else {
                tokens.len()
            };
            self.loss_and_grad(tokens, targets, false) / objectives as f32
        }
    }

    fn loss_and_grad_inner(&mut self, tokens: &[usize], targets: &[usize], grad: bool) -> f32 {
        #[cfg(feature = "alloc-profile")]
        let alloc_forward = crate::alloc_profile::Snapshot::now();
        self.perf.start("end_to_end");
        let t_len = tokens.len();
        let d = self.cfg.d_model;
        let active_attention_probe = if self.attention_probe_emitted {
            None
        } else {
            self.attention_probe.clone()
        };
        let mut attention_probe_records = Vec::<String>::new();
        let mut attention_reconstruction_records = Vec::<String>::new();

        // ---- forward, caching everything the adjoint needs ----
        // h: T×d
        let embed_scale = if self.cfg.gemma4 {
            (d as f32).sqrt()
        } else {
            1.0
        };
        let mut h = TokenMatrix::from_fn(t_len, d, |token, feature| {
            self.emb[tokens[token] * d + feature] * embed_scale
        });
        struct BCache {
            spec: AttnSpec,
            hin: TokenMatrix,
            xn1: TokenMatrix,
            r1: Vec<f32>,
            q_raw: TokenMatrix,
            k_raw: TokenMatrix,
            v_raw: TokenMatrix,
            q_r: TokenMatrix,
            k_r: TokenMatrix,
            v_r: TokenMatrix,
            q: TokenMatrix,
            k: TokenMatrix,
            v: TokenMatrix,
            prime_static: Option<StaticPrimeCache>,
            p: Option<AttentionWeights>,
            lse: TokenMatrix,
            ah: TokenMatrix,
            attn_raw: TokenMatrix,
            r_post_attn: Vec<f32>,
            a: TokenMatrix,
            xn2: TokenMatrix,
            r2: Vec<f32>,
            g: TokenMatrix,
            u: TokenMatrix,
            ff_raw: TokenMatrix,
            r_post_ff: Vec<f32>,
        }
        let mut caches: Vec<BCache> = Vec::with_capacity(self.blocks.len());

        for bi in 0..self.blocks.len() {
            let spec = self.blocks[bi].spec;
            let hd = spec.n_head * spec.d_head;
            let dhd = spec.d_head;
            let nh = spec.n_head;
            let heads_per_kv = nh / spec.n_kv_head;
            let scale = if self.cfg.gemma4 {
                1.0
            } else {
                1.0 / (dhd as f32).sqrt()
            };
            // Block input is needed only by n1 backward. Validation has no adjoint,
            // so retaining a second Txd copy there is pure allocation churn.
            let hin = if grad {
                h.clone()
            } else {
                TokenMatrix::zeros(0, d)
            };
            // --- attention ---
            let mut xn1_writer = TokenMatrixWriter::new(t_len, d);
            let mut r1 = Vec::with_capacity(t_len);
            self.perf.start("linear_fwd");
            for t in 0..t_len {
                let r = self.blocks[bi]
                    .n1
                    .forward_write(&h[t], xn1_writer.row_mut(t));
                r1.push(r);
            }
            // `n1` wrote every element of every row.
            let xn1 = unsafe { xn1_writer.finish() };
            let (q_projection, k_projection, v_projection) =
                if self.cfg.sequence_kernel == SequenceKernel::Panel {
                    let input_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(&xn1);
                    let split = input_panel.read();
                    let (q_panel, k_panel, v_panel) = if spec.shared_kv_projection {
                        let block = &self.blocks[bi];
                        let [query, key] =
                            LinearFanout::new([&block.wq, &block.wk]).forward_panel(split);
                        (query, key, None)
                    } else {
                        let block = &self.blocks[bi];
                        let [query, key, value] = LinearFanout::new([
                            &block.wq,
                            &block.wk,
                            block.wv.as_ref().expect("mini/sliding V projection"),
                        ])
                        .forward_panel(split);
                        (query, key, Some(value))
                    };
                    let q_projection = q_panel.into_token_matrix();
                    let k_projection = k_panel.into_token_matrix();
                    let v_projection = v_panel
                        .map_or_else(|| k_projection.clone(), |panel| panel.into_token_matrix());
                    (q_projection, k_projection, v_projection)
                } else {
                    if spec.shared_kv_projection {
                        let block = &self.blocks[bi];
                        let [query, key] = LinearFanout::new([&block.wq, &block.wk])
                            .forward_sequence(&xn1, SequenceKernel::Scalar);
                        let value = key.clone();
                        (query, key, value)
                    } else {
                        let block = &self.blocks[bi];
                        let [query, key, value] = LinearFanout::new([
                            &block.wq,
                            &block.wk,
                            block.wv.as_ref().expect("mini/sliding V projection"),
                        ])
                        .forward_sequence(&xn1, SequenceKernel::Scalar);
                        (query, key, value)
                    }
                };
            let (q_raw, k_raw, v_raw, q_r, k_r, v_r, mut q, mut k, v) = if self.cfg.gemma4 {
                let q_raw = q_projection;
                let k_raw = k_projection;
                let v_raw = v_projection;
                let mut q_r_writer = TokenMatrixWriter::new(t_len, nh);
                let mut k_r_writer = TokenMatrixWriter::new(t_len, spec.n_kv_head);
                let mut v_r_writer = TokenMatrixWriter::new(t_len, spec.n_kv_head);
                let mut q_writer = TokenMatrixWriter::new(t_len, hd);
                let mut k_writer = TokenMatrixWriter::new(t_len, spec.n_kv_head * dhd);
                let mut v_writer = TokenMatrixWriter::new(t_len, spec.n_kv_head * dhd);
                for t in 0..t_len {
                    for head in 0..nh {
                        let base = head * dhd;
                        let reciprocal_rms = self.blocks[bi].q_norm.forward_write(
                            &q_raw[t][base..base + dhd],
                            &mut q_writer.row_mut(t)[base..base + dhd],
                        );
                        q_r_writer.row_mut(t)[head].write(reciprocal_rms);
                    }
                    for head in 0..spec.n_kv_head {
                        let base = head * dhd;
                        let key_rms = self.blocks[bi].k_norm.forward_write(
                            &k_raw[t][base..base + dhd],
                            &mut k_writer.row_mut(t)[base..base + dhd],
                        );
                        let value_rms = unit_rms_forward_write(
                            &v_raw[t][base..base + dhd],
                            1e-6,
                            &mut v_writer.row_mut(t)[base..base + dhd],
                        );
                        k_r_writer.row_mut(t)[head].write(key_rms);
                        v_r_writer.row_mut(t)[head].write(value_rms);
                    }
                }
                // Head loops partition and write every element of these tensors.
                let q_r = unsafe { q_r_writer.finish() };
                let k_r = unsafe { k_r_writer.finish() };
                let v_r = unsafe { v_r_writer.finish() };
                let q = unsafe { q_writer.finish() };
                let k = unsafe { k_writer.finish() };
                let v = unsafe { v_writer.finish() };
                (q_raw, k_raw, v_raw, q_r, k_r, v_r, q, k, v)
            } else {
                (
                    TokenMatrix::zeros(t_len, 0),
                    TokenMatrix::zeros(t_len, 0),
                    TokenMatrix::zeros(t_len, 0),
                    TokenMatrix::zeros(t_len, 0),
                    TokenMatrix::zeros(t_len, 0),
                    TokenMatrix::zeros(t_len, 0),
                    q_projection,
                    k_projection,
                    v_projection,
                )
            };
            for t in 0..t_len {
                Self::rope(&mut q[t], t, spec);
                Self::rope(&mut k[t], t, spec);
            }
            self.perf.stop("linear_fwd");
            // Per-head attention over either the ordinary causal relation or an
            // explicit non-triangular support.
            self.perf.start("attention_core");
            let runtime_prime_support = self.cfg.attention_impl.uses_prime_chunks().then(|| {
                if self.cfg.attention_impl.prime_chunks_causal() {
                    crate::attention_support::causal_chunk_support(
                        t_len,
                        self.cfg.prime_chunk_cycle[bi % self.cfg.prime_chunk_cycle.len()],
                    )
                } else {
                    crate::attention_support::dense_chunk_support(
                        t_len,
                        self.cfg.prime_chunk_cycle[bi % self.cfg.prime_chunk_cycle.len()],
                    )
                }
            });
            let attention_support = runtime_prime_support
                .as_ref()
                .or(self.blocks[bi].attention_support.as_ref());
            let prime_width = self.cfg.prime_chunk_cycle[bi % self.cfg.prime_chunk_cycle.len()];
            let static_prime_compatible = self.prime_static_enabled
                && self.cfg.attention_impl.uses_prime_chunks()
                && spec.n_head == spec.n_kv_head
                && dhd % 8 == 0
                && matches!(prime_width, 29 | 37 | 53 | 71 | 89);
            let mut p = (self.cfg.attention_impl != AttentionImpl::Online
                && !static_prime_compatible)
                .then(|| {
                    let row_lengths: Vec<usize> = if let Some(support) = attention_support {
                        support.incoming.iter().map(Vec::len).collect()
                    } else {
                        (0..t_len)
                            .map(|query| {
                                let first = spec
                                    .window
                                    .map(|window| (query + 1).saturating_sub(window))
                                    .unwrap_or(0);
                                query + 1 - first
                            })
                            .collect()
                    };
                    AttentionWeights::zeros(nh, row_lengths)
                });
            let mut lse = TokenMatrix::zeros(t_len, nh);
            let mut ah = TokenMatrix::zeros(t_len, hd);
            let prime_static = static_prime_compatible.then(|| {
                let (cache, output) = StaticPrimeCache::forward(
                    prime_width,
                    t_len,
                    nh,
                    dhd,
                    q.as_slice(),
                    k.as_slice(),
                    v.as_slice(),
                    scale,
                    self.cfg.attention_impl.prime_chunks_causal(),
                );
                for (destination, source) in ah.rows_mut().zip(output.chunks_exact(hd)) {
                    destination.copy_from_slice(source);
                }
                for head in 0..nh {
                    for query in 0..t_len {
                        lse[query][head] = cache.logsumexp(query, head);
                        if let Some(materialized) = p.as_mut() {
                            materialized
                                .row_mut(head, query)
                                .copy_from_slice(cache.probability_row(query, head));
                        }
                    }
                }
                cache
            });
            let mut accelerated_panels = (!static_prime_compatible
                && matches!(
                    self.cfg.attention_impl,
                    AttentionImpl::Materialized | AttentionImpl::PrimeChunksRolling
                )
                && crate::dense_kernels::accelerated())
            .then(|| {
                (
                    crate::dense_kernels::HeadPanel::from_token_matrix(&q, nh, dhd),
                    crate::dense_kernels::HeadPanel::from_token_matrix(&k, spec.n_kv_head, dhd),
                    crate::dense_kernels::HeadPanel::from_token_matrix(&v, spec.n_kv_head, dhd),
                    crate::dense_kernels::HeadPanel::zeros(nh, t_len, dhd),
                )
            });
            if prime_static.is_none() {
                for head in 0..nh {
                    let off = head * dhd;
                    let kv_off = (head / heads_per_kv) * dhd;
                    if self.cfg.attention_impl.uses_prime_chunks() {
                        if let Some((q_panel, k_panel, v_panel, output_panel)) =
                            accelerated_panels.as_mut()
                        {
                            let kv_head = head / heads_per_kv;
                            let materialized = p
                                .as_mut()
                                .expect("prime-chunk attention retains probabilities");
                            let chunk_width =
                                self.cfg.prime_chunk_cycle[bi % self.cfg.prime_chunk_cycle.len()];
                            let mut probability = vec![0.0f32; chunk_width * chunk_width];
                            for first in (0..t_len).step_by(chunk_width) {
                                let end = (first + chunk_width).min(t_len);
                                let block_tokens = end - first;
                                let block_elements = block_tokens * block_tokens;
                                let query = &q_panel.head(head)[first * dhd..end * dhd];
                                let key = &k_panel.head(kv_head)[first * dhd..end * dhd];
                                let value = &v_panel.head(kv_head)[first * dhd..end * dhd];
                                let block_probability = &mut probability[..block_elements];
                                crate::dense_kernels::sgemm(
                                    crate::dense_kernels::Transpose::No,
                                    crate::dense_kernels::Transpose::Yes,
                                    block_tokens,
                                    block_tokens,
                                    dhd,
                                    scale,
                                    query,
                                    key,
                                    0.0,
                                    block_probability,
                                );
                                for local_query in 0..block_tokens {
                                    let source_count =
                                        if self.cfg.attention_impl.prime_chunks_causal() {
                                            local_query + 1
                                        } else {
                                            block_tokens
                                        };
                                    let row = &mut block_probability[local_query * block_tokens
                                        ..(local_query + 1) * block_tokens];
                                    row[source_count..].fill(f32::NEG_INFINITY);
                                    let maximum = row[..source_count]
                                        .iter()
                                        .copied()
                                        .fold(f32::NEG_INFINITY, f32::max);
                                    let mut denominator = 0.0f32;
                                    for score in &mut row[..source_count] {
                                        *score = (*score - maximum).exp();
                                        denominator += *score;
                                    }
                                    for score in &mut row[..source_count] {
                                        *score /= denominator;
                                    }
                                    row[source_count..].fill(0.0);
                                    lse[first + local_query][head] = maximum + denominator.ln();
                                    materialized
                                        .row_mut(head, first + local_query)
                                        .copy_from_slice(&row[..source_count]);
                                }
                                crate::dense_kernels::sgemm(
                                    crate::dense_kernels::Transpose::No,
                                    crate::dense_kernels::Transpose::No,
                                    block_tokens,
                                    dhd,
                                    block_tokens,
                                    1.0,
                                    block_probability,
                                    value,
                                    0.0,
                                    &mut output_panel.head_mut(head)[first * dhd..end * dhd],
                                );
                            }
                            continue;
                        }
                    }
                    if let Some(support) = attention_support {
                        let materialized = p
                            .as_mut()
                            .expect("expander attention retains probabilities");
                        for i in 0..t_len {
                            let sources = &support.incoming[i];
                            let probability = materialized.row_mut(head, i);
                            debug_assert_eq!(probability.len(), sources.len());
                            let mut maximum = f32::NEG_INFINITY;
                            for (slot, &j) in sources.iter().enumerate() {
                                let score = crate::dense_kernels::panel_dot(
                                    &q[i][off..off + dhd],
                                    &k[j][kv_off..kv_off + dhd],
                                ) * scale;
                                maximum = maximum.max(score);
                                probability[slot] = score;
                            }
                            let mut denominator = 0.0f32;
                            for score in probability.iter_mut() {
                                *score = (*score - maximum).exp();
                                denominator += *score;
                            }
                            for (&j, probability) in sources.iter().zip(probability.iter_mut()) {
                                *probability /= denominator;
                                crate::dense_kernels::panel_axpy(
                                    *probability,
                                    &v[j][kv_off..kv_off + dhd],
                                    &mut ah[i][off..off + dhd],
                                );
                            }
                            lse[i][head] = maximum + denominator.ln();
                        }
                        continue;
                    }
                    if let Some((q_panel, k_panel, v_panel, output_panel)) =
                        accelerated_panels.as_mut()
                    {
                        let kv_head = head / heads_per_kv;
                        let mut probability = vec![0.0f32; t_len * t_len];
                        crate::dense_kernels::sgemm(
                            crate::dense_kernels::Transpose::No,
                            crate::dense_kernels::Transpose::Yes,
                            t_len,
                            t_len,
                            dhd,
                            scale,
                            q_panel.head(head),
                            k_panel.head(kv_head),
                            0.0,
                            &mut probability,
                        );
                        let materialized = p
                            .as_mut()
                            .expect("accelerated path requires materialized attention");
                        for i in 0..t_len {
                            let first = spec.window.map(|w| (i + 1).saturating_sub(w)).unwrap_or(0);
                            let row = &mut probability[i * t_len..(i + 1) * t_len];
                            let mx = row[first..=i]
                                .iter()
                                .copied()
                                .fold(f32::NEG_INFINITY, f32::max);
                            let mut sc: Vec<f32> = row[first..=i]
                                .iter()
                                .map(|score| (*score - mx).exp())
                                .collect();
                            let den: f32 = sc.iter().sum();
                            lse[i][head] = mx + den.ln();
                            for value in &mut sc {
                                *value /= den;
                            }
                            row.fill(0.0);
                            row[first..=i].copy_from_slice(&sc);
                            materialized.row_mut(head, i).copy_from_slice(&sc);
                        }
                        crate::dense_kernels::sgemm(
                            crate::dense_kernels::Transpose::No,
                            crate::dense_kernels::Transpose::No,
                            t_len,
                            dhd,
                            t_len,
                            1.0,
                            &probability,
                            v_panel.head(kv_head),
                            0.0,
                            output_panel.head_mut(head),
                        );
                        continue;
                    }
                    for i in 0..t_len {
                        let first = spec.window.map(|w| (i + 1).saturating_sub(w)).unwrap_or(0);
                        if let Some(materialized) = p.as_mut() {
                            let sc = materialized.row_mut(head, i);
                            for (sj, j) in (first..=i).enumerate() {
                                let mut dot = 0.0;
                                for e in 0..dhd {
                                    dot += q[i][off + e] * k[j][kv_off + e];
                                }
                                sc[sj] = dot * scale;
                            }
                            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let mut den = 0.0;
                            for x in sc.iter_mut() {
                                *x = (*x - mx).exp();
                                den += *x;
                            }
                            lse[i][head] = mx + den.ln();
                            for x in sc.iter_mut() {
                                *x /= den;
                            }
                            for (sj, j) in (first..=i).enumerate() {
                                for e in 0..dhd {
                                    ah[i][off + e] += sc[sj] * v[j][kv_off + e];
                                }
                            }
                        } else {
                            // Exact streaming softmax: retain only one output vector and the
                            // log-normalizer for this query. The backward pass recomputes p.
                            let mut mx = f32::NEG_INFINITY;
                            let mut den = 0.0f32;
                            for j in first..=i {
                                let mut score = 0.0;
                                for e in 0..dhd {
                                    score += q[i][off + e] * k[j][kv_off + e];
                                }
                                score *= scale;
                                let next_mx = mx.max(score);
                                let old_scale = (mx - next_mx).exp();
                                let new_scale = (score - next_mx).exp();
                                den = den * old_scale + new_scale;
                                for e in 0..dhd {
                                    ah[i][off + e] =
                                        ah[i][off + e] * old_scale + new_scale * v[j][kv_off + e];
                                }
                                mx = next_mx;
                            }
                            for e in 0..dhd {
                                ah[i][off + e] /= den;
                            }
                            lse[i][head] = mx + den.ln();
                        }
                    }
                }
            }
            if let Some((_, _, _, output_panel)) = accelerated_panels {
                output_panel.write_token_matrix(&mut ah);
            }
            if let Some(ref probe) = active_attention_probe {
                if probe.layer.is_none() || probe.layer == Some(bi) {
                    let query = probe.query.unwrap_or(t_len - 1);
                    assert!(
                        query < t_len,
                        "attention probe query {query} exceeds runtime sequence length {t_len}"
                    );
                    for head in 0..nh {
                        if probe.head.is_some() && probe.head != Some(head) {
                            continue;
                        }
                        let first = self.blocks[bi]
                            .attention_support
                            .as_ref()
                            .and_then(|support| support.incoming[query].first().copied())
                            .unwrap_or_else(|| {
                                spec.window
                                    .map(|w| (query + 1).saturating_sub(w))
                                    .unwrap_or(0)
                            });
                        let reconstructed;
                        let probabilities: &[f32] = if let Some(materialized) = p.as_ref() {
                            materialized.row(head, query)
                        } else {
                            let off = head * dhd;
                            let kv_off = (head / heads_per_kv) * dhd;
                            reconstructed = (first..=query)
                                .map(|j| {
                                    let mut score = 0.0;
                                    for e in 0..dhd {
                                        score += q[query][off + e] * k[j][kv_off + e];
                                    }
                                    (score * scale - lse[query][head]).exp()
                                })
                                .collect::<Vec<_>>();
                            &reconstructed
                        };
                        let metrics = crate::attention_probe::analyze(probabilities);
                        attention_probe_records.push(crate::attention_probe::record(
                            bi, head, query, first, &metrics,
                        ));
                        if let Some(control_seed) = probe.control_seed {
                            let off = head * dhd;
                            let kv_off = (head / heads_per_kv) * dhd;
                            let values: Vec<f32> = (first..=query)
                                .flat_map(|position| {
                                    v[position][kv_off..kv_off + dhd].iter().copied()
                                })
                                .collect();
                            let upstream = &q[query][off..off + dhd];
                            let uniform_importance = vec![1.0f64; probabilities.len()];
                            let mass_importance: Vec<f64> = probabilities
                                .iter()
                                .map(|&probability| probability as f64)
                                .collect();
                            let value_importance =
                                crate::attention_probe::value_residual_importance(
                                    probabilities,
                                    &values,
                                    dhd,
                                );
                            let logical_object = (bi as u64)
                                .wrapping_mul(nh as u64)
                                .wrapping_add(head as u64);
                            let mut random = control_seed
                                .stream::<crate::sampling::domain::AttentionProbeControl>(
                                logical_object,
                            );
                            for &budget in &probe.reconstruction_budgets {
                                let (haar, negative_mass) =
                                    crate::attention_probe::reconstruct_haar(probabilities, budget);
                                let (tree_f3, tree_f3_negative_mass) =
                                    crate::attention_probe::reconstruct_interval_tree(
                                        probabilities,
                                        budget,
                                        3,
                                    );
                                let (tree_f4, tree_f4_negative_mass) =
                                    crate::attention_probe::reconstruct_interval_tree(
                                        probabilities,
                                        budget,
                                        4,
                                    );
                                let (tree_e_balanced, tree_e_balanced_negative_mass) =
                                    crate::attention_probe::reconstruct_weighted_mixed_tree(
                                        probabilities,
                                        budget,
                                        &uniform_importance,
                                    );
                                let (tree_e_mass, tree_e_mass_negative_mass) =
                                    crate::attention_probe::reconstruct_weighted_mixed_tree(
                                        probabilities,
                                        budget,
                                        &mass_importance,
                                    );
                                let (tree_e_value, tree_e_value_negative_mass) =
                                    crate::attention_probe::reconstruct_weighted_mixed_tree(
                                        probabilities,
                                        budget,
                                        &value_importance,
                                    );
                                let top = crate::attention_probe::reconstruct_top_k(
                                    probabilities,
                                    budget,
                                );
                                let local = crate::attention_probe::reconstruct_local(
                                    probabilities,
                                    budget,
                                );
                                let random_support = crate::attention_probe::reconstruct_random(
                                    probabilities,
                                    budget,
                                    |bound| random.uniform_below(bound as u64) as usize,
                                );
                                let mut reconstructions = vec![
                                    ("haar", &haar, negative_mass),
                                    ("tree_f3", &tree_f3, tree_f3_negative_mass),
                                    ("tree_f4", &tree_f4, tree_f4_negative_mass),
                                    (
                                        "tree_e_balanced",
                                        &tree_e_balanced,
                                        tree_e_balanced_negative_mass,
                                    ),
                                    (
                                        "tree_e_mass_oracle",
                                        &tree_e_mass,
                                        tree_e_mass_negative_mass,
                                    ),
                                    (
                                        "tree_e_value_oracle",
                                        &tree_e_value,
                                        tree_e_value_negative_mass,
                                    ),
                                    ("top_k", &top, 0.0),
                                    ("local", &local, 0.0),
                                    ("random", &random_support, 0.0),
                                ];
                                let local_tree_f2;
                                let local_tree_f3;
                                let local_tree_f4;
                                if budget > 16 && probabilities.len() > 16 {
                                    local_tree_f2 =
                                        crate::attention_probe::reconstruct_local_interval_tree(
                                            probabilities,
                                            budget,
                                            16,
                                            2,
                                        );
                                    local_tree_f3 =
                                        crate::attention_probe::reconstruct_local_interval_tree(
                                            probabilities,
                                            budget,
                                            16,
                                            3,
                                        );
                                    local_tree_f4 =
                                        crate::attention_probe::reconstruct_local_interval_tree(
                                            probabilities,
                                            budget,
                                            16,
                                            4,
                                        );
                                    reconstructions.extend([
                                        ("local16_tree_f2", &local_tree_f2.0, local_tree_f2.1),
                                        ("local16_tree_f3", &local_tree_f3.0, local_tree_f3.1),
                                        ("local16_tree_f4", &local_tree_f4.0, local_tree_f4.1),
                                    ]);
                                }
                                for (method, approximation, negative_mass) in reconstructions {
                                    let comparison = crate::attention_probe::compare_reconstruction(
                                        probabilities,
                                        approximation,
                                        &values,
                                        dhd,
                                        upstream,
                                    );
                                    attention_reconstruction_records.push(
                                        crate::attention_probe::reconstruction_record(
                                            bi,
                                            head,
                                            query,
                                            first,
                                            method,
                                            budget,
                                            negative_mass,
                                            comparison,
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            self.perf.stop("attention_core");
            // wo
            let mut attn_raw_writer =
                TokenMatrixWriter::new(t_len, if self.cfg.gemma4 { d } else { 0 });
            let mut r_post_attn = Vec::with_capacity(t_len);
            let mut attn_out_writer = TokenMatrixWriter::new(t_len, d);
            self.perf.start("linear_fwd");
            let projected_attention = self.blocks[bi]
                .wo
                .forward_sequence(&ah, self.cfg.sequence_kernel);
            for (t, o) in projected_attention.rows().enumerate() {
                if self.cfg.gemma4 {
                    for (destination, &source) in attn_raw_writer.row_mut(t).iter_mut().zip(o) {
                        destination.write(source);
                    }
                    let r = self.blocks[bi]
                        .post_attn
                        .forward_write(o, attn_out_writer.row_mut(t));
                    r_post_attn.push(r);
                } else {
                    r_post_attn.push(1.0);
                    for (destination, &source) in attn_out_writer.row_mut(t).iter_mut().zip(o) {
                        destination.write(source);
                    }
                }
            }
            // Projection rows cover `attn_out`; Gemma also covers `attn_raw`.
            // The non-Gemma raw tensor has zero elements.
            let attn_raw = unsafe { attn_raw_writer.finish() };
            let attn_out = unsafe { attn_out_writer.finish() };
            self.perf.stop("linear_fwd");
            let a = TokenMatrix::from_fn(t_len, d, |t, i| h[t][i] + attn_out[t][i]);

            // --- FFN (SwiGLU) ---
            let mut xn2_writer = TokenMatrixWriter::new(t_len, d);
            let mut r2 = Vec::with_capacity(t_len);
            let mut ff_raw_writer =
                TokenMatrixWriter::new(t_len, if self.cfg.gemma4 { d } else { 0 });
            let mut r_post_ff = Vec::with_capacity(t_len);
            let mut y_writer = TokenMatrixWriter::new(t_len, d);
            self.perf.start("mlp_core");
            self.perf.start("linear_fwd");
            for t in 0..t_len {
                let r = self.blocks[bi]
                    .n2
                    .forward_write(&a[t], xn2_writer.row_mut(t));
                r2.push(r);
            }
            // `n2` wrote every element.
            let xn2 = unsafe { xn2_writer.finish() };
            let (gs, us) = if self.cfg.sequence_kernel == SequenceKernel::Panel {
                let input_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(&xn2);
                let block = &self.blocks[bi];
                let [gate_panel, up_panel] =
                    LinearFanout::new([&block.wg, &block.wu]).forward_panel(input_panel.read());
                (gate_panel.into_token_matrix(), up_panel.into_token_matrix())
            } else {
                let block = &self.blocks[bi];
                let [gate, up] = LinearFanout::new([&block.wg, &block.wu])
                    .forward_sequence(&xn2, SequenceKernel::Scalar);
                (gate, up)
            };
            let acts = TokenMatrix::from_fn(t_len, self.cfg.d_ff, |t, i| {
                (if self.cfg.gemma4 {
                    gelu_tanh(gs[t][i])
                } else {
                    silu(gs[t][i])
                }) * us[t][i]
            });
            let projected_ff = self.blocks[bi]
                .wd
                .forward_sequence(&acts, self.cfg.sequence_kernel);
            for (t, raw) in projected_ff.rows().enumerate() {
                let rpost = if self.cfg.gemma4 {
                    for (destination, &source) in ff_raw_writer.row_mut(t).iter_mut().zip(raw) {
                        destination.write(source);
                    }
                    self.blocks[bi]
                        .post_ff
                        .forward_residual_write(raw, &a[t], y_writer.row_mut(t))
                } else {
                    for ((destination, &source), &residual) in
                        y_writer.row_mut(t).iter_mut().zip(raw).zip(&a[t])
                    {
                        destination.write(source + residual);
                    }
                    1.0
                };
                r_post_ff.push(rpost);
            }
            // Projection rows cover `y`; Gemma also covers `ff_raw`.
            // The non-Gemma raw tensor has zero elements.
            let ff_raw = unsafe { ff_raw_writer.finish() };
            let y = unsafe { y_writer.finish() };
            self.perf.stop("linear_fwd");
            self.perf.stop("mlp_core");
            caches.push(BCache {
                spec,
                hin,
                xn1,
                r1,
                q_raw,
                k_raw,
                v_raw,
                q_r,
                k_r,
                v_r,
                q,
                k,
                v,
                prime_static,
                p,
                lse,
                ah,
                attn_raw,
                r_post_attn,
                a,
                xn2,
                r2,
                g: gs,
                u: us,
                ff_raw,
                r_post_ff,
            });
            h = y;
        }

        if active_attention_probe.is_some() {
            println!("{}", crate::attention_probe::header());
            for record in attention_probe_records {
                println!("{record}");
            }
            if !attention_reconstruction_records.is_empty() {
                println!("{}", crate::attention_probe::reconstruction_header());
                for record in attention_reconstruction_records {
                    println!("{record}");
                }
            }
            self.attention_probe_emitted = true;
        }

        // ---- final norm + tied output + loss ----
        let mut rf: Vec<f32> = Vec::with_capacity(t_len);
        let mut loss = 0.0f32;
        // Final-next-byte objectives leave every earlier row untouched; those rows
        // are zero adjoints, not stale workspace contents.
        let mut dhf = TokenMatrix::zeros(t_len, d);
        let mut h_n = vec![0.0f32; d];
        for t in 0..t_len {
            let r = self.norm_f.forward_into(&h[t], &mut h_n);
            rf.push(r);
            if self.cfg.attention_impl.final_next_byte() && t + 1 != t_len {
                continue;
            }
            // logits = hf @ embᵀ
            let mut lg = vec![0f32; self.cfg.vocab];
            for vch in 0..self.cfg.vocab {
                let mut s = 0.0;
                for i in 0..d {
                    s += h_n[i] * self.emb[vch * d + i];
                }
                lg[vch] = s;
            }
            let raw_logits = if self.cfg.gemma4 {
                Some(lg.clone())
            } else {
                None
            };
            if self.cfg.gemma4 {
                for x in lg.iter_mut() {
                    *x = 30.0 * (*x / 30.0).tanh();
                }
            }
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut den = 0.0;
            for x in lg.iter() {
                den += (x - mx).exp();
            }
            let logz = mx + den.ln();
            loss += logz - lg[targets[t]];
            // dlogits = softmax - onehot
            for vch in 0..self.cfg.vocab {
                lg[vch] = (lg[vch] - logz).exp();
            }
            lg[targets[t]] -= 1.0;
            if let Some(raw) = raw_logits.as_ref() {
                for vch in 0..self.cfg.vocab {
                    let th = (raw[vch] / 30.0).tanh();
                    lg[vch] *= 1.0 - th * th;
                }
            }
            // grads: dhf and emb(output tie)
            for i in 0..d {
                let mut s = 0.0;
                for vch in 0..self.cfg.vocab {
                    s += lg[vch] * self.emb[vch * d + i];
                    if grad {
                        self.emb_g[vch * d + i] += lg[vch] * h_n[i];
                    }
                }
                dhf[t][i] = s;
            }
        }

        #[cfg(feature = "alloc-profile")]
        alloc_forward.report_since(if grad { "train.forward" } else { "val.forward" });
        if !grad {
            self.perf.stop("end_to_end");
            return loss;
        }
        // ---- backward through stack ----
        #[cfg(feature = "alloc-profile")]
        let alloc_backward = crate::alloc_profile::Snapshot::now();
        self.perf.start("linear_bwd");
        let mut dh_writer = TokenMatrixWriter::new(t_len, d);
        for t in 0..t_len {
            self.norm_f
                .backward_write(&h[t], rf[t], &dhf[t], dh_writer.row_mut(t));
        }
        // Final norm produces one complete adjoint row per token.
        let mut dh = unsafe { dh_writer.finish() };

        for bi in (0..self.blocks.len()).rev() {
            let c = &caches[bi];
            let spec = c.spec;
            let hd = spec.n_head * spec.d_head;
            let kv_hd = spec.n_kv_head * spec.d_head;
            let dhd = spec.d_head;
            let nh = spec.n_head;
            let heads_per_kv = nh / spec.n_kv_head;
            let scale = if self.cfg.gemma4 {
                1.0
            } else {
                1.0 / (dhd as f32).sqrt()
            };
            // y = a + ffn(n2(a));  dh is grad wrt y
            let mut da = dh.clone();
            self.perf.start("mlp_bwd");
            let mut dff_out_writer = TokenMatrixWriter::new(t_len, d);
            for t in 0..t_len {
                if self.cfg.gemma4 {
                    self.blocks[bi].post_ff.backward_write(
                        &c.ff_raw[t],
                        c.r_post_ff[t],
                        &dh[t],
                        dff_out_writer.row_mut(t),
                    );
                } else {
                    for (destination, &source) in dff_out_writer.row_mut(t).iter_mut().zip(&dh[t]) {
                        destination.write(source);
                    }
                }
            }
            // Each branch above writes every row element.
            let dff_out = unsafe { dff_out_writer.finish() };
            let acts = TokenMatrix::from_fn(t_len, self.cfg.d_ff, |t, i| {
                (if self.cfg.gemma4 {
                    gelu_tanh(c.g[t][i])
                } else {
                    silu(c.g[t][i])
                }) * c.u[t][i]
            });
            let d_act =
                self.blocks[bi]
                    .wd
                    .backward_sequence(&acts, &dff_out, self.cfg.sequence_kernel);
            let du = TokenMatrix::from_fn(t_len, self.cfg.d_ff, |t, i| {
                let act_g = if self.cfg.gemma4 {
                    gelu_tanh(c.g[t][i])
                } else {
                    silu(c.g[t][i])
                };
                d_act[t][i] * act_g
            });
            let dg = TokenMatrix::from_fn(t_len, self.cfg.d_ff, |t, i| {
                let dact_g = if self.cfg.gemma4 {
                    dgelu_tanh(c.g[t][i])
                } else {
                    dsilu(c.g[t][i])
                };
                d_act[t][i] * c.u[t][i] * dact_g
            });
            let dxn2 = if self.cfg.sequence_kernel == SequenceKernel::Panel {
                let input_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(&c.xn2);
                let gate_adjoint_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(&dg);
                let up_adjoint_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(&du);
                let block = &mut self.blocks[bi];
                let input_adjoint_panel = LinearFanoutAdjoint::new([&mut block.wg, &mut block.wu])
                    .backward_panel(
                        input_panel.read(),
                        [gate_adjoint_panel.read(), up_adjoint_panel.read()],
                    );
                input_adjoint_panel.into_token_matrix()
            } else {
                let block = &mut self.blocks[bi];
                LinearFanoutAdjoint::new([&mut block.wg, &mut block.wu]).backward_sequence(
                    &c.xn2,
                    [&dg, &du],
                    SequenceKernel::Scalar,
                )
            };
            for t in 0..t_len {
                self.blocks[bi]
                    .n2
                    .backward_add(&c.a[t], c.r2[t], &dxn2[t], &mut da[t]);
            }
            self.perf.stop("mlp_bwd");
            // a = h_in + attn(n1(h_in)); da is grad wrt a
            let mut dh_in = da.clone();
            // wo backward -> dah
            self.perf.start("projection_bwd");
            let mut datt_writer = TokenMatrixWriter::new(t_len, d);
            for t in 0..t_len {
                if self.cfg.gemma4 {
                    self.blocks[bi].post_attn.backward_write(
                        &c.attn_raw[t],
                        c.r_post_attn[t],
                        &da[t],
                        datt_writer.row_mut(t),
                    );
                } else {
                    for (destination, &source) in datt_writer.row_mut(t).iter_mut().zip(&da[t]) {
                        destination.write(source);
                    }
                }
            }
            // Each branch above writes every row element.
            let datt = unsafe { datt_writer.finish() };
            let dah = self.blocks[bi]
                .wo
                .backward_sequence(&c.ah, &datt, self.cfg.sequence_kernel);
            self.perf.stop("projection_bwd");
            // attention backward -> dq,dk,dv
            let mut dq = TokenMatrix::zeros(t_len, hd);
            let mut dk = TokenMatrix::zeros(t_len, kv_hd);
            let mut dv = TokenMatrix::zeros(t_len, kv_hd);
            self.perf.start("attention_bwd");
            let runtime_prime_support = self.cfg.attention_impl.uses_prime_chunks().then(|| {
                if self.cfg.attention_impl.prime_chunks_causal() {
                    crate::attention_support::causal_chunk_support(
                        t_len,
                        self.cfg.prime_chunk_cycle[bi % self.cfg.prime_chunk_cycle.len()],
                    )
                } else {
                    crate::attention_support::dense_chunk_support(
                        t_len,
                        self.cfg.prime_chunk_cycle[bi % self.cfg.prime_chunk_cycle.len()],
                    )
                }
            });
            let attention_support = runtime_prime_support
                .as_ref()
                .or(self.blocks[bi].attention_support.as_ref());
            if let Some(prime_static) = c.prime_static.as_ref() {
                let (dq_values, dk_values, dv_values) =
                    prime_static.backward(dah.as_slice(), scale);
                for (destination, source) in dq.rows_mut().zip(dq_values.chunks_exact(hd)) {
                    destination.copy_from_slice(source);
                }
                for (destination, source) in dk.rows_mut().zip(dk_values.chunks_exact(kv_hd)) {
                    destination.copy_from_slice(source);
                }
                for (destination, source) in dv.rows_mut().zip(dv_values.chunks_exact(kv_hd)) {
                    destination.copy_from_slice(source);
                }
            } else {
                let mut accelerated_panels = (matches!(
                    self.cfg.attention_impl,
                    AttentionImpl::Materialized | AttentionImpl::PrimeChunksRolling
                ) && c.p.is_some()
                    && crate::dense_kernels::accelerated())
                .then(|| {
                    (
                        crate::dense_kernels::HeadPanel::from_token_matrix(&c.q, nh, dhd),
                        crate::dense_kernels::HeadPanel::from_token_matrix(
                            &c.k,
                            spec.n_kv_head,
                            dhd,
                        ),
                        crate::dense_kernels::HeadPanel::from_token_matrix(
                            &c.v,
                            spec.n_kv_head,
                            dhd,
                        ),
                        crate::dense_kernels::HeadPanel::from_token_matrix(&dah, nh, dhd),
                        crate::dense_kernels::HeadPanel::zeros(nh, t_len, dhd),
                        crate::dense_kernels::HeadPanel::zeros(spec.n_kv_head, t_len, dhd),
                        crate::dense_kernels::HeadPanel::zeros(spec.n_kv_head, t_len, dhd),
                    )
                });
                for head in 0..nh {
                    let off = head * dhd;
                    let kv_off = (head / heads_per_kv) * dhd;
                    if let Some((
                        q_panel,
                        k_panel,
                        v_panel,
                        dah_panel,
                        dq_panel,
                        dk_panel,
                        dv_panel,
                    )) = accelerated_panels.as_mut()
                    {
                        let kv_head = head / heads_per_kv;
                        let materialized =
                            c.p.as_ref()
                                .expect("accelerated path requires materialized attention");
                        if self.cfg.attention_impl.uses_prime_chunks() {
                            let chunk_width =
                                self.cfg.prime_chunk_cycle[bi % self.cfg.prime_chunk_cycle.len()];
                            let mut probability = vec![0.0f32; chunk_width * chunk_width];
                            let mut score_adjoint = vec![0.0f32; chunk_width * chunk_width];
                            let mut value_adjoint = vec![0.0f32; chunk_width * dhd];
                            let mut key_adjoint = vec![0.0f32; chunk_width * dhd];
                            for first in (0..t_len).step_by(chunk_width) {
                                let end = (first + chunk_width).min(t_len);
                                let block_tokens = end - first;
                                let block_elements = block_tokens * block_tokens;
                                let block_features = block_tokens * dhd;
                                let block_probability = &mut probability[..block_elements];
                                block_probability.fill(0.0);
                                for local_query in 0..block_tokens {
                                    let source_count =
                                        if self.cfg.attention_impl.prime_chunks_causal() {
                                            local_query + 1
                                        } else {
                                            block_tokens
                                        };
                                    block_probability[local_query * block_tokens
                                        ..local_query * block_tokens + source_count]
                                        .copy_from_slice(
                                            materialized.row(head, first + local_query),
                                        );
                                }
                                let block_score_adjoint = &mut score_adjoint[..block_elements];
                                crate::dense_kernels::sgemm(
                                    crate::dense_kernels::Transpose::No,
                                    crate::dense_kernels::Transpose::Yes,
                                    block_tokens,
                                    block_tokens,
                                    dhd,
                                    1.0,
                                    &dah_panel.head(head)[first * dhd..end * dhd],
                                    &v_panel.head(kv_head)[first * dhd..end * dhd],
                                    0.0,
                                    block_score_adjoint,
                                );
                                for local_query in 0..block_tokens {
                                    let row_start = local_query * block_tokens;
                                    let probability_row =
                                        &block_probability[row_start..row_start + block_tokens];
                                    let adjoint_row = &mut block_score_adjoint
                                        [row_start..row_start + block_tokens];
                                    let probability_dot: f32 = probability_row
                                        .iter()
                                        .zip(adjoint_row.iter())
                                        .map(|(probability, adjoint)| probability * adjoint)
                                        .sum();
                                    for (adjoint, probability) in
                                        adjoint_row.iter_mut().zip(probability_row)
                                    {
                                        *adjoint =
                                            *probability * (*adjoint - probability_dot) * scale;
                                    }
                                }

                                let block_value_adjoint = &mut value_adjoint[..block_features];
                                crate::dense_kernels::sgemm(
                                    crate::dense_kernels::Transpose::Yes,
                                    crate::dense_kernels::Transpose::No,
                                    block_tokens,
                                    dhd,
                                    block_tokens,
                                    1.0,
                                    block_probability,
                                    &dah_panel.head(head)[first * dhd..end * dhd],
                                    0.0,
                                    block_value_adjoint,
                                );
                                for (destination, source) in dv_panel.head_mut(kv_head)
                                    [first * dhd..end * dhd]
                                    .iter_mut()
                                    .zip(block_value_adjoint.iter().copied())
                                {
                                    *destination += source;
                                }

                                crate::dense_kernels::sgemm(
                                    crate::dense_kernels::Transpose::No,
                                    crate::dense_kernels::Transpose::No,
                                    block_tokens,
                                    dhd,
                                    block_tokens,
                                    1.0,
                                    block_score_adjoint,
                                    &k_panel.head(kv_head)[first * dhd..end * dhd],
                                    0.0,
                                    &mut dq_panel.head_mut(head)[first * dhd..end * dhd],
                                );
                                let block_key_adjoint = &mut key_adjoint[..block_features];
                                crate::dense_kernels::sgemm(
                                    crate::dense_kernels::Transpose::Yes,
                                    crate::dense_kernels::Transpose::No,
                                    block_tokens,
                                    dhd,
                                    block_tokens,
                                    1.0,
                                    block_score_adjoint,
                                    &q_panel.head(head)[first * dhd..end * dhd],
                                    0.0,
                                    block_key_adjoint,
                                );
                                for (destination, source) in dk_panel.head_mut(kv_head)
                                    [first * dhd..end * dhd]
                                    .iter_mut()
                                    .zip(block_key_adjoint.iter().copied())
                                {
                                    *destination += source;
                                }
                            }
                            continue;
                        }
                        let mut probability = vec![0.0f32; t_len * t_len];
                        for i in 0..t_len {
                            let first = spec.window.map(|w| (i + 1).saturating_sub(w)).unwrap_or(0);
                            probability[i * t_len + first..i * t_len + i + 1]
                                .copy_from_slice(materialized.row(head, i));
                        }

                        let mut score_adjoint = vec![0.0f32; t_len * t_len];
                        crate::dense_kernels::sgemm(
                            crate::dense_kernels::Transpose::No,
                            crate::dense_kernels::Transpose::Yes,
                            t_len,
                            t_len,
                            dhd,
                            1.0,
                            dah_panel.head(head),
                            v_panel.head(kv_head),
                            0.0,
                            &mut score_adjoint,
                        );
                        for i in 0..t_len {
                            let first = spec.window.map(|w| (i + 1).saturating_sub(w)).unwrap_or(0);
                            let row_start = i * t_len;
                            let probability_row =
                                &probability[row_start + first..row_start + i + 1];
                            let adjoint_row = &score_adjoint[row_start + first..row_start + i + 1];
                            let probability_dot: f32 = probability_row
                                .iter()
                                .zip(adjoint_row)
                                .map(|(probability, adjoint)| probability * adjoint)
                                .sum();
                            for column in 0..t_len {
                                let index = row_start + column;
                                score_adjoint[index] = if (first..=i).contains(&column) {
                                    probability[index]
                                        * (score_adjoint[index] - probability_dot)
                                        * scale
                                } else {
                                    0.0
                                };
                            }
                        }

                        let mut value_adjoint = vec![0.0f32; t_len * dhd];
                        crate::dense_kernels::sgemm(
                            crate::dense_kernels::Transpose::Yes,
                            crate::dense_kernels::Transpose::No,
                            t_len,
                            dhd,
                            t_len,
                            1.0,
                            &probability,
                            dah_panel.head(head),
                            0.0,
                            &mut value_adjoint,
                        );
                        for (destination, source) in
                            dv_panel.head_mut(kv_head).iter_mut().zip(value_adjoint)
                        {
                            *destination += source;
                        }

                        crate::dense_kernels::sgemm(
                            crate::dense_kernels::Transpose::No,
                            crate::dense_kernels::Transpose::No,
                            t_len,
                            dhd,
                            t_len,
                            1.0,
                            &score_adjoint,
                            k_panel.head(kv_head),
                            0.0,
                            dq_panel.head_mut(head),
                        );
                        let mut key_adjoint = vec![0.0f32; t_len * dhd];
                        crate::dense_kernels::sgemm(
                            crate::dense_kernels::Transpose::Yes,
                            crate::dense_kernels::Transpose::No,
                            t_len,
                            dhd,
                            t_len,
                            1.0,
                            &score_adjoint,
                            q_panel.head(head),
                            0.0,
                            &mut key_adjoint,
                        );
                        for (destination, source) in
                            dk_panel.head_mut(kv_head).iter_mut().zip(key_adjoint)
                        {
                            *destination += source;
                        }
                        continue;
                    }
                    if let Some(support) = attention_support {
                        if let Some(materialized) = c.p.as_ref() {
                            for i in 0..t_len {
                                let sources = &support.incoming[i];
                                let probability = materialized.row(head, i);
                                debug_assert_eq!(sources.len(), probability.len());
                                let mut probability_dot = 0.0f32;
                                for (slot, &j) in sources.iter().enumerate() {
                                    let adjoint = crate::dense_kernels::panel_dot(
                                        &dah[i][off..off + dhd],
                                        &c.v[j][kv_off..kv_off + dhd],
                                    );
                                    crate::dense_kernels::panel_axpy(
                                        probability[slot],
                                        &dah[i][off..off + dhd],
                                        &mut dv[j][kv_off..kv_off + dhd],
                                    );
                                    probability_dot += probability[slot] * adjoint;
                                }
                                for (slot, &j) in sources.iter().enumerate() {
                                    let probability_adjoint = crate::dense_kernels::panel_dot(
                                        &dah[i][off..off + dhd],
                                        &c.v[j][kv_off..kv_off + dhd],
                                    );
                                    let score_adjoint = probability[slot]
                                        * (probability_adjoint - probability_dot)
                                        * scale;
                                    crate::dense_kernels::panel_axpy(
                                        score_adjoint,
                                        &c.k[j][kv_off..kv_off + dhd],
                                        &mut dq[i][off..off + dhd],
                                    );
                                    crate::dense_kernels::panel_axpy(
                                        score_adjoint,
                                        &c.q[i][off..off + dhd],
                                        &mut dk[j][kv_off..kv_off + dhd],
                                    );
                                }
                            }
                        } else {
                            for i in 0..t_len {
                                let sources = &support.incoming[i];
                                let probability = |j: usize| {
                                    let score = crate::dense_kernels::panel_dot(
                                        &c.q[i][off..off + dhd],
                                        &c.k[j][kv_off..kv_off + dhd],
                                    );
                                    (score * scale - c.lse[i][head]).exp()
                                };
                                let mut probability_dot = 0.0f32;
                                for &j in sources {
                                    let p = probability(j);
                                    let probability_adjoint = crate::dense_kernels::panel_dot(
                                        &dah[i][off..off + dhd],
                                        &c.v[j][kv_off..kv_off + dhd],
                                    );
                                    crate::dense_kernels::panel_axpy(
                                        p,
                                        &dah[i][off..off + dhd],
                                        &mut dv[j][kv_off..kv_off + dhd],
                                    );
                                    probability_dot += p * probability_adjoint;
                                }
                                for &j in sources {
                                    let p = probability(j);
                                    let probability_adjoint = crate::dense_kernels::panel_dot(
                                        &dah[i][off..off + dhd],
                                        &c.v[j][kv_off..kv_off + dhd],
                                    );
                                    let score_adjoint =
                                        p * (probability_adjoint - probability_dot) * scale;
                                    crate::dense_kernels::panel_axpy(
                                        score_adjoint,
                                        &c.k[j][kv_off..kv_off + dhd],
                                        &mut dq[i][off..off + dhd],
                                    );
                                    crate::dense_kernels::panel_axpy(
                                        score_adjoint,
                                        &c.q[i][off..off + dhd],
                                        &mut dk[j][kv_off..kv_off + dhd],
                                    );
                                }
                            }
                        }
                        continue;
                    }
                    for i in 0..t_len {
                        let first = spec.window.map(|w| (i + 1).saturating_sub(w)).unwrap_or(0);
                        if let Some(materialized) = c.p.as_ref() {
                            let pi = materialized.row(head, i);
                            // dp[i][j] = dah[i]·v[j] ; dv[j]+=p*dah[i]
                            let mut dp = vec![0f32; i + 1 - first];
                            for (sj, j) in (first..=i).enumerate() {
                                let mut s = 0.0;
                                for e in 0..dhd {
                                    s += dah[i][off + e] * c.v[j][kv_off + e];
                                }
                                dp[sj] = s;
                                for e in 0..dhd {
                                    dv[j][kv_off + e] += pi[sj] * dah[i][off + e];
                                }
                            }
                            let mut spd = 0.0;
                            for sj in 0..pi.len() {
                                spd += pi[sj] * dp[sj];
                            }
                            for (sj, j) in (first..=i).enumerate() {
                                let ds = pi[sj] * (dp[sj] - spd) * scale;
                                for e in 0..dhd {
                                    dq[i][off + e] += ds * c.k[j][kv_off + e];
                                    dk[j][kv_off + e] += ds * c.q[i][off + e];
                                }
                            }
                        } else {
                            // Allocation-free scalar oracle. Recompute p twice rather than
                            // retaining a query row: once for dV and the softmax dot, once
                            // for dQ/dK. This is deliberately arithmetic-heavy and memory-flat.
                            let probability = |j: usize| {
                                let mut score = 0.0;
                                for e in 0..dhd {
                                    score += c.q[i][off + e] * c.k[j][kv_off + e];
                                }
                                (score * scale - c.lse[i][head]).exp()
                            };
                            let mut spd = 0.0f32;
                            for j in first..=i {
                                let p = probability(j);
                                let mut dp = 0.0;
                                for e in 0..dhd {
                                    dp += dah[i][off + e] * c.v[j][kv_off + e];
                                }
                                spd += p * dp;
                                for e in 0..dhd {
                                    dv[j][kv_off + e] += p * dah[i][off + e];
                                }
                            }
                            for j in first..=i {
                                let p = probability(j);
                                let mut dp = 0.0;
                                for e in 0..dhd {
                                    dp += dah[i][off + e] * c.v[j][kv_off + e];
                                }
                                let ds = p * (dp - spd) * scale;
                                for e in 0..dhd {
                                    dq[i][off + e] += ds * c.k[j][kv_off + e];
                                    dk[j][kv_off + e] += ds * c.q[i][off + e];
                                }
                            }
                        }
                    }
                }
                if let Some((_, _, _, _, dq_panel, dk_panel, dv_panel)) = accelerated_panels {
                    dq_panel.write_token_matrix(&mut dq);
                    dk_panel.write_token_matrix(&mut dk);
                    dv_panel.write_token_matrix(&mut dv);
                }
            }
            self.perf.stop("attention_bwd");
            // rope backward on dq,dk then projections
            self.perf.start("projection_bwd");
            let mut dq_raw_writer = TokenMatrixWriter::new(t_len, hd);
            let mut dk_raw_writer = TokenMatrixWriter::new(t_len, kv_hd);
            let mut dv_raw_writer = TokenMatrixWriter::new(t_len, kv_hd);
            for t in 0..t_len {
                Self::rope_bwd(&mut dq[t], t, spec);
                Self::rope_bwd(&mut dk[t], t, spec);
                if self.cfg.gemma4 {
                    for head in 0..nh {
                        let b = head * dhd;
                        self.blocks[bi].q_norm.backward_write(
                            &c.q_raw[t][b..b + dhd],
                            c.q_r[t][head],
                            &dq[t][b..b + dhd],
                            &mut dq_raw_writer.row_mut(t)[b..b + dhd],
                        );
                    }
                    for head in 0..spec.n_kv_head {
                        let b = head * dhd;
                        self.blocks[bi].k_norm.backward_write(
                            &c.k_raw[t][b..b + dhd],
                            c.k_r[t][head],
                            &dk[t][b..b + dhd],
                            &mut dk_raw_writer.row_mut(t)[b..b + dhd],
                        );
                        unit_rms_backward_write(
                            &c.v_raw[t][b..b + dhd],
                            c.v_r[t][head],
                            &dv[t][b..b + dhd],
                            &mut dv_raw_writer.row_mut(t)[b..b + dhd],
                        );
                    }
                } else {
                    for (destination, &source) in dq_raw_writer.row_mut(t).iter_mut().zip(&dq[t]) {
                        destination.write(source);
                    }
                    for (destination, &source) in dk_raw_writer.row_mut(t).iter_mut().zip(&dk[t]) {
                        destination.write(source);
                    }
                    for (destination, &source) in dv_raw_writer.row_mut(t).iter_mut().zip(&dv[t]) {
                        destination.write(source);
                    }
                }
            }
            // Head segments or direct copies cover every element.
            let dq_raw_rows = unsafe { dq_raw_writer.finish() };
            let mut dk_raw_rows = unsafe { dk_raw_writer.finish() };
            let dv_raw_rows = unsafe { dv_raw_writer.finish() };
            if spec.shared_kv_projection {
                for t in 0..t_len {
                    for i in 0..kv_hd {
                        dk_raw_rows[t][i] += dv_raw_rows[t][i];
                    }
                }
            }
            let dxn1 = if self.cfg.sequence_kernel == SequenceKernel::Panel {
                let input_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(&c.xn1);
                let query_adjoint_panel =
                    crate::dense_kernels::FeaturePanel::from_token_matrix(&dq_raw_rows);
                let key_adjoint_panel =
                    crate::dense_kernels::FeaturePanel::from_token_matrix(&dk_raw_rows);
                let input_adjoint_panel = if spec.shared_kv_projection {
                    let block = &mut self.blocks[bi];
                    LinearFanoutAdjoint::new([&mut block.wq, &mut block.wk]).backward_panel(
                        input_panel.read(),
                        [query_adjoint_panel.read(), key_adjoint_panel.read()],
                    )
                } else {
                    let value_adjoint_panel =
                        crate::dense_kernels::FeaturePanel::from_token_matrix(&dv_raw_rows);
                    let block = &mut self.blocks[bi];
                    LinearFanoutAdjoint::new([
                        &mut block.wq,
                        &mut block.wk,
                        block.wv.as_mut().expect("sliding/mini V projection"),
                    ])
                    .backward_panel(
                        input_panel.read(),
                        [
                            query_adjoint_panel.read(),
                            key_adjoint_panel.read(),
                            value_adjoint_panel.read(),
                        ],
                    )
                };
                input_adjoint_panel.into_token_matrix()
            } else {
                if spec.shared_kv_projection {
                    let block = &mut self.blocks[bi];
                    LinearFanoutAdjoint::new([&mut block.wq, &mut block.wk]).backward_sequence(
                        &c.xn1,
                        [&dq_raw_rows, &dk_raw_rows],
                        SequenceKernel::Scalar,
                    )
                } else {
                    let block = &mut self.blocks[bi];
                    LinearFanoutAdjoint::new([
                        &mut block.wq,
                        &mut block.wk,
                        block.wv.as_mut().expect("sliding/mini V projection"),
                    ])
                    .backward_sequence(
                        &c.xn1,
                        [&dq_raw_rows, &dk_raw_rows, &dv_raw_rows],
                        SequenceKernel::Scalar,
                    )
                }
            };
            for t in 0..t_len {
                self.blocks[bi]
                    .n1
                    .backward_add(&c.hin[t], c.r1[t], &dxn1[t], &mut dh_in[t]);
            }
            self.perf.stop("projection_bwd");
            dh = dh_in;
        }
        // embedding input grads
        for t in 0..t_len {
            let tok = tokens[t];
            for i in 0..d {
                self.emb_g[tok * d + i] += embed_scale * dh[t][i];
            }
        }
        self.perf.stop("linear_bwd");
        self.perf.stop("end_to_end");
        #[cfg(feature = "alloc-profile")]
        alloc_backward.report_since("train.backward");
        loss
    }

    pub fn glide_condemned(&mut self, theta: f32, k_evict: u16, check_every: usize) {
        self.each_sparse(|s| s.glide_condemned(theta, k_evict, check_every));
    }
    pub fn adam_step(&mut self, lr: f32, t: i32) {
        self.perf.start("optimizer");
        let (b1, b2, e) = (0.9f32, 0.999f32, 1e-8f32);
        let (bc1, bc2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        for i in 0..self.emb.len() {
            self.emb_m[i] = b1 * self.emb_m[i] + (1.0 - b1) * self.emb_g[i];
            self.emb_v[i] = b2 * self.emb_v[i] + (1.0 - b2) * self.emb_g[i] * self.emb_g[i];
            self.emb[i] -= lr * (self.emb_m[i] / bc1) / ((self.emb_v[i] / bc2).sqrt() + e);
        }
        self.norm_f.adam(lr, b1, b2, e, t);
        for bl in self.blocks.iter_mut() {
            bl.n1.adam(lr, b1, b2, e, t);
            bl.n2.adam(lr, b1, b2, e, t);
            bl.q_norm.adam(lr, b1, b2, e, t);
            bl.k_norm.adam(lr, b1, b2, e, t);
            bl.post_attn.adam(lr, b1, b2, e, t);
            bl.post_ff.adam(lr, b1, b2, e, t);
            bl.each_layer_mut(|_, l| l.adam(lr, b1, b2, e, t));
        }
        self.perf.stop("optimizer");
    }

    /// Access an embedding scalar (for finite-difference grad check).
    pub fn emb_at(&mut self, k: usize) -> &mut f32 {
        &mut self.emb[k]
    }
    pub fn emb_grad(&self, k: usize) -> f32 {
        self.emb_g[k]
    }

    fn each_sparse<F: FnMut(&mut crate::sparse::SparseMat)>(&mut self, mut f: F) {
        for bl in self.blocks.iter_mut() {
            bl.each_layer_mut(|_, l| f(&mut l.s));
        }
    }

    /// CML1: fold generation-weighted penalty gradient into the sparse parts + write the
    /// contribution ring. Returns the MEAN λ-FREE raw penalty Σ a·inv·huber / n_live for
    /// the RatioController. `pressure` supplies the per-generation multiplier `a`; the
    /// returned raw penalty includes `a` but must not include λ (invariant: no λ² loop).
    pub fn cml_pre_adam(
        &mut self,
        lam: f32,
        pressure: crate::sparse::GenerationPressure,
        evict_boost: f32,
        l2_spread: f32,
    ) -> f32 {
        self.perf.start("collector");
        let mut pen = 0.0f64;
        let mut n = 0usize;
        self.each_sparse(|s| {
            // Ring FIRST (penalty-free, data-only contribution energy), THEN penalty into
            // the optimizer grad. Order matters: the penalty must not enter the ring.
            s.write_ring();
            pen += s.add_penalty_grad(lam, pressure, 1e-4, 1e3, 1e-4, evict_boost, l2_spread);
            n += s.nnz();
        });
        let out = (pen / n.max(1) as f64) as f32;
        self.perf.stop("collector");
        out
    }

    /// Ultra-sparse decimation to a density budget, contribution-ranked, with separable
    /// (or random) regrowth. `density` is nonzero fraction per weight matrix.
    pub fn cml_decimate(&mut self, density: f32, guided: bool, rng: &mut Rng) {
        self.each_sparse(|s| {
            let tot = s.rows as usize * s.cols as usize;
            let live = ((density * tot as f32) as usize).clamp(1, tot);
            let regrow = (live / 12).max(1);
            s.regrow_prune(live, regrow, 1e-4, guided, rng);
        });
    }

    /// Full training-state checkpoint: everything needed for bit-exact resume of the
    /// model half (loop-state — step, RNG streams, controller — is serialized by run()).
    pub fn save_ckpt(&self, w: &mut impl std::io::Write) {
        use crate::ckpt::*;
        write_header(w, KIND_TRANSFORMER);
        for x in [
            self.cfg.d_model,
            self.cfg.n_layer,
            self.cfg.n_head,
            self.cfg.n_kv_head,
            self.cfg.d_head,
            self.cfg.d_ff,
            self.cfg.seq_len,
            self.cfg.vocab,
            self.cfg.rank,
        ] {
            wsc(w, x as u64);
        }
        wsc(w, self.cfg.rope_theta.to_bits() as u64);
        wsc(w, self.cfg.gemma4 as u64);
        for prime in self.cfg.prime_chunk_cycle {
            wsc(w, prime as u64);
        }
        wsc(w, self.cfg.live as u64);
        wsc(w, self.cfg.structured as u64);
        self.cfg.attention_impl.save_identity(w);
        save_sequence_kernel_identity(self.cfg.sequence_kernel, w);
        wf32(w, &self.emb);
        wf32(w, &self.emb_m);
        wf32(w, &self.emb_v);
        self.norm_f.save(w);
        for b in &self.blocks {
            b.n1.save(w);
            b.q_norm.save(w);
            b.k_norm.save(w);
            b.post_attn.save(w);
            b.n2.save(w);
            b.post_ff.save(w);
            b.each_layer(|_, l| {
                l.s.save(w);
                l.lr.save(w);
            });
        }
    }
    pub fn load_ckpt(&mut self, r: &mut impl std::io::Read) -> Result<(), String> {
        use crate::ckpt::*;
        let version = read_header(r, KIND_TRANSFORMER)?;
        for want in [
            self.cfg.d_model,
            self.cfg.n_layer,
            self.cfg.n_head,
            self.cfg.n_kv_head,
            self.cfg.d_head,
            self.cfg.d_ff,
            self.cfg.seq_len,
            self.cfg.vocab,
            self.cfg.rank,
        ] {
            let got = rsc(r) as usize;
            if got != want {
                return Err(format!("cfg mismatch: ckpt {got} vs run {want}"));
            }
        }
        let got_theta = f32::from_bits(rsc(r) as u32);
        if got_theta.to_bits() != self.cfg.rope_theta.to_bits() {
            return Err(format!(
                "RoPE theta mismatch: ckpt {got_theta} vs run {}",
                self.cfg.rope_theta
            ));
        }
        let got_gemma4 = rsc(r) != 0;
        if got_gemma4 != self.cfg.gemma4 {
            return Err(format!(
                "architecture mismatch: ckpt gemma4={got_gemma4} vs run {}",
                self.cfg.gemma4
            ));
        }
        if version.c < 1 {
            return Err(
                "checkpoint predates prime-chunk-cycle identity; refusing unsafe resume".to_owned(),
            );
        }
        let mut got_prime_chunk_cycle = [0usize; 5];
        for prime in &mut got_prime_chunk_cycle {
            *prime = rsc(r) as usize;
        }
        if got_prime_chunk_cycle != self.cfg.prime_chunk_cycle {
            return Err(format!(
                "architecture mismatch: ckpt prime_chunk_cycle={got_prime_chunk_cycle:?} vs run {:?}",
                self.cfg.prime_chunk_cycle
            ));
        }
        if version.c < 2 {
            return Err(
                "checkpoint predates complete runtime architecture identity; refusing unsafe resume"
                    .to_owned(),
            );
        }
        let got_live = rsc(r) as usize;
        if got_live != self.cfg.live {
            return Err(format!(
                "architecture mismatch: ckpt live={got_live} vs run {}",
                self.cfg.live
            ));
        }
        let got_structured = rsc(r) != 0;
        if got_structured != self.cfg.structured {
            return Err(format!(
                "architecture mismatch: ckpt structured={got_structured} vs run {}",
                self.cfg.structured
            ));
        }
        let got_attention = AttentionImpl::load_identity(r)?;
        if got_attention != self.cfg.attention_impl {
            return Err(format!(
                "architecture mismatch: ckpt attention_impl={got_attention:?} vs run {:?}",
                self.cfg.attention_impl
            ));
        }
        let got_sequence_kernel = load_sequence_kernel_identity(r)?;
        if got_sequence_kernel != self.cfg.sequence_kernel {
            return Err(format!(
                "execution mismatch: ckpt sequence_kernel={got_sequence_kernel:?} vs run {:?}",
                self.cfg.sequence_kernel
            ));
        }
        self.emb = rf32(r);
        self.emb_m = rf32(r);
        self.emb_v = rf32(r);
        self.emb_g = vec![0.0; self.emb.len()];
        self.norm_f.load(r);
        for b in &mut self.blocks {
            b.n1.load(r);
            b.q_norm.load(r);
            b.k_norm.load(r);
            b.post_attn.load(r);
            b.n2.load(r);
            b.post_ff.load(r);
            b.each_layer_mut(|_, l| {
                l.s.load_into(r);
                l.lr.load_into(r);
            });
        }
        Ok(())
    }

    pub fn density(&mut self) -> (usize, usize) {
        let (mut nz, mut tot) = (0usize, 0usize);
        self.each_sparse(|s| {
            nz += s.nnz();
            tot += s.rows as usize * s.cols as usize;
        });
        (nz, tot)
    }

    /// G8: build one model-wide tiled functional graph, inject uniformly at input hidden
    /// tiles, sink uniformly at output hidden tiles, sample complete causal current paths,
    /// and augment that backbone with resistance-ranked edges between disjoint path
    /// memberships before installing the next collection's admission domains.
    /// Structural mutation still happens only in the ordinary collector that follows.
    pub fn install_g8_path_admissions(
        &mut self,
        tile: u32,
        path_budget: usize,
        resistance_dimensions: usize,
        leverage_tiles_per_matrix: usize,
        bridge_tiles_per_matrix: usize,
        quiet_tiles_per_matrix: usize,
        conductance_span_decades: f64,
        electrical_solver: &str,
        ac2_split_merge: u32,
        rng: &mut Rng,
    ) -> Result<G8Stats, crate::electrical::Error> {
        if tile == 0 || path_budget == 0 {
            return Err(crate::electrical::Error::ZeroPathBudget);
        }
        let htiles = ceil_tiles(self.cfg.d_model, tile);
        let mut edges = Vec::<crate::electrical::Edge>::new();
        let mut meta = Vec::<Option<G8EdgeMeta>>::new();
        let mut candidates = Vec::<G8Candidate>::new();
        let mut next_node = htiles;
        let mut h_in = 0usize;
        let mut clipped_conductance_edges = 0usize;
        const PROJ_PER_BLOCK: u64 = 7;

        self.perf.start("electrical_tree"); // graph packing/aggregation region
        for (bi, bl) in self.blocks.iter().enumerate() {
            let block_edge_start = edges.len();
            let base_id = bi as u64 * PROJ_PER_BLOCK;
            let q = bl.wq.s.electrical_tile_conductances(tile);
            let k = bl.wk.s.electrical_tile_conductances(tile);
            let v = bl
                .wv
                .as_ref()
                .map(|w| w.s.electrical_tile_conductances(tile));
            let o = bl.wo.s.electrical_tile_conductances(tile);
            let g = bl.wg.s.electrical_tile_conductances(tile);
            let u = bl.wu.s.electrical_tile_conductances(tile);
            let d = bl.wd.s.electrical_tile_conductances(tile);
            // Oversample the separable proposal before the whole-graph resistance rank.
            // Small factors frequently return only already-live high-energy tiles.
            let candidate_want = leverage_tiles_per_matrix
                .max(bridge_tiles_per_matrix)
                .max(quiet_tiles_per_matrix)
                .saturating_mul(32);
            let qc = bl.wq.s.electrical_candidate_tiles(tile, candidate_want);
            let kc = bl.wk.s.electrical_candidate_tiles(tile, candidate_want);
            let vc = bl
                .wv
                .as_ref()
                .map(|w| w.s.electrical_candidate_tiles(tile, candidate_want));
            let oc = bl.wo.s.electrical_candidate_tiles(tile, candidate_want);
            let gc = bl.wg.s.electrical_candidate_tiles(tile, candidate_want);
            let uc = bl.wu.s.electrical_candidate_tiles(tile, candidate_want);
            let dc = bl.wd.s.electrical_candidate_tiles(tile, candidate_want);

            let qtiles = ceil_tiles(bl.spec.n_head * bl.spec.d_head, tile);
            let ktiles = ceil_tiles(bl.spec.n_kv_head * bl.spec.d_head, tile);
            let mut aset = std::collections::BTreeSet::<u32>::new();
            aset.extend(q.iter().map(|x| x.0));
            aset.extend(
                k.iter()
                    .map(|x| x.0 as usize * qtiles / ktiles.max(1))
                    .map(|x| x as u32),
            );
            if let Some(vv) = &v {
                aset.extend(
                    vv.iter()
                        .map(|x| x.0 as usize * qtiles / ktiles.max(1))
                        .map(|x| x as u32),
                );
            }
            aset.extend(o.iter().map(|x| x.1));
            let amap: std::collections::BTreeMap<u32, usize> =
                aset.into_iter().enumerate().map(|(i, t)| (t, i)).collect();
            let a_base = next_node;
            next_node += amap.len();

            let h_mid = next_node;
            next_node += htiles;
            append_g8_projection(
                &mut edges, &mut meta, base_id, &q, h_in, a_base, &amap, qtiles, qtiles,
            );
            append_g8_candidates(
                &mut candidates,
                base_id,
                &qc,
                h_in,
                a_base,
                &amap,
                qtiles,
                qtiles,
            );
            append_g8_projection(
                &mut edges,
                &mut meta,
                base_id + 1,
                &k,
                h_in,
                a_base,
                &amap,
                qtiles,
                ktiles,
            );
            append_g8_candidates(
                &mut candidates,
                base_id + 1,
                &kc,
                h_in,
                a_base,
                &amap,
                qtiles,
                ktiles,
            );
            if let Some(vv) = &v {
                append_g8_projection(
                    &mut edges,
                    &mut meta,
                    base_id + 2,
                    vv,
                    h_in,
                    a_base,
                    &amap,
                    qtiles,
                    ktiles,
                );
            }
            if let Some(vv) = &vc {
                append_g8_candidates(
                    &mut candidates,
                    base_id + 2,
                    vv,
                    h_in,
                    a_base,
                    &amap,
                    qtiles,
                    ktiles,
                );
            }
            // O is transposed relative to the previous projections: input tile is the
            // attention tile and output tile is a hidden tile.
            for &(rt, ct, conductance) in &o {
                if let Some(&ci) = amap.get(&ct) {
                    edges.push(crate::electrical::Edge {
                        u: a_base + ci,
                        v: h_mid + rt as usize,
                        conductance: conductance.max(1.0e-18),
                    });
                    meta.push(Some(G8EdgeMeta {
                        matrix_id: base_id + 3,
                        row_tile: rt,
                        col_tile: ct,
                    }));
                }
            }
            for &(rt, ct, conductance) in &oc {
                if let Some(&ci) = amap.get(&ct) {
                    candidates.push(G8Candidate {
                        meta: G8EdgeMeta {
                            matrix_id: base_id + 3,
                            row_tile: rt,
                            col_tile: ct,
                        },
                        u: a_base + ci,
                        v: h_mid + rt as usize,
                        conductance,
                    });
                }
            }

            let fftiles = ceil_tiles(self.cfg.d_ff, tile);
            let mut fset = std::collections::BTreeSet::<u32>::new();
            fset.extend(g.iter().map(|x| x.0));
            fset.extend(u.iter().map(|x| x.0));
            fset.extend(d.iter().map(|x| x.1));
            let fmap: std::collections::BTreeMap<u32, usize> =
                fset.into_iter().enumerate().map(|(i, t)| (t, i)).collect();
            let f_base = next_node;
            next_node += fmap.len();
            append_g8_projection(
                &mut edges,
                &mut meta,
                base_id + 4,
                &g,
                h_mid,
                f_base,
                &fmap,
                fftiles,
                fftiles,
            );
            append_g8_candidates(
                &mut candidates,
                base_id + 4,
                &gc,
                h_mid,
                f_base,
                &fmap,
                fftiles,
                fftiles,
            );
            append_g8_projection(
                &mut edges,
                &mut meta,
                base_id + 5,
                &u,
                h_mid,
                f_base,
                &fmap,
                fftiles,
                fftiles,
            );
            append_g8_candidates(
                &mut candidates,
                base_id + 5,
                &uc,
                h_mid,
                f_base,
                &fmap,
                fftiles,
                fftiles,
            );
            let h_out = next_node;
            next_node += htiles;
            for &(rt, ct, conductance) in &d {
                if let Some(&ci) = fmap.get(&ct) {
                    edges.push(crate::electrical::Edge {
                        u: f_base + ci,
                        v: h_out + rt as usize,
                        conductance: conductance.max(1.0e-18),
                    });
                    meta.push(Some(G8EdgeMeta {
                        matrix_id: base_id + 6,
                        row_tile: rt,
                        col_tile: ct,
                    }));
                }
            }
            for &(rt, ct, conductance) in &dc {
                if let Some(&ci) = fmap.get(&ct) {
                    candidates.push(G8Candidate {
                        meta: G8EdgeMeta {
                            matrix_id: base_id + 6,
                            row_tile: rt,
                            col_tile: ct,
                        },
                        u: f_base + ci,
                        v: h_out + rt as usize,
                        conductance,
                    });
                }
            }
            // Viscous electrical regularization: retain conductance ordering but bound the
            // per-block dynamic range around its robust median.  A zero span disables the
            // transform for the raw-conductance ablation.
            if conductance_span_decades > 0.0 && edges.len() > block_edge_start {
                let mut cs: Vec<f64> = edges[block_edge_start..]
                    .iter()
                    .map(|e| e.conductance)
                    .collect();
                cs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let median = cs[cs.len() / 2].max(1.0e-18);
                let factor = 10.0f64.powf(conductance_span_decades / 2.0);
                let (lo, hi) = (median / factor, median * factor);
                for e in &mut edges[block_edge_start..] {
                    let bounded = e.conductance.clamp(lo, hi);
                    if bounded != e.conductance {
                        clipped_conductance_edges += 1;
                    }
                    e.conductance = bounded;
                }
            }
            // Residuals are real functional routes. Give them the mean measured projection
            // tile conductance in this block, so units are comparable without a magic 1.0.
            let mean_c = if edges.len() > block_edge_start {
                edges[block_edge_start..]
                    .iter()
                    .map(|e| e.conductance)
                    .sum::<f64>()
                    / (edges.len() - block_edge_start) as f64
            } else {
                1.0e-12
            };
            for ht in 0..htiles {
                edges.push(crate::electrical::Edge {
                    u: h_in + ht,
                    v: h_mid + ht,
                    conductance: mean_c,
                });
                meta.push(None);
                edges.push(crate::electrical::Edge {
                    u: h_mid + ht,
                    v: h_out + ht,
                    conductance: mean_c,
                });
                meta.push(None);
            }
            h_in = h_out;
        }
        self.perf.stop("electrical_tree");

        let network = crate::electrical::Network::new(next_node, edges)?;
        let mut demand = vec![0.0; next_node];
        for h in 0..htiles {
            demand[h] = 1.0 / htiles as f64;
            demand[h_in + h] = -1.0 / htiles as f64;
        }
        let split_merge = match electrical_solver {
            "cg" => None,
            "ac" => Some(None),
            "ac2" => Some(Some(ac2_split_merge.max(1))),
            _ => return Err(crate::electrical::Error::InvalidSolverConfig),
        };
        let factor_start = std::time::Instant::now();
        if split_merge.is_some() {
            self.perf.start("electrical_factor");
        }
        // Derive without advancing the experiment RNG. Solver arms must see identical
        // path draws and resistance signs; otherwise an AC-vs-CG comparison is confounded.
        let factor_seed = rng.state()
            ^ 0xAC20_5EED_D15C_A11Eu64
            ^ (next_node as u64).rotate_left(17)
            ^ (network.edges().len() as u64).rotate_left(41);
        let factor = match split_merge {
            Some(k) => Some(network.approx_chol_preconditioner(factor_seed, k)?),
            None => None,
        };
        if factor.is_some() {
            self.perf.stop("electrical_factor");
        }
        let factor_milliseconds = if factor.is_some() {
            factor_start.elapsed().as_secs_f64() * 1.0e3
        } else {
            0.0
        };
        let factor_steps = factor.as_ref().map(|f| f.factor_steps()).unwrap_or(0);
        self.perf.start("electrical_solve");
        let solve_config = crate::electrical::CgConfig {
            relative_tolerance: if quiet_tiles_per_matrix > 0 {
                1.0e-9
            } else {
                1.0e-6
            },
            max_iterations: 2_000,
        };
        let solution = if let Some(f) = &factor {
            network.solve_with_approx_chol(&demand, &vec![0.0; next_node], solve_config, f)
        } else {
            network.solve(&demand, solve_config)
        };
        self.perf.stop("electrical_solve");
        let solution = solution?;
        let support = network.sample_causal_support(&demand, &solution, path_budget, rng)?;
        let mut by_matrix =
            std::collections::HashMap::<u64, std::collections::BTreeSet<(u32, u32)>>::new();
        for (ei, &selected) in support.edge_mask.iter().enumerate() {
            if selected {
                if let Some(m) = meta[ei] {
                    by_matrix
                        .entry(m.matrix_id)
                        .or_default()
                        .insert((m.row_tile, m.col_tile));
                }
            }
        }
        let mut selected_leverage_tiles = 0usize;
        let mut leverage_candidate_tiles = 0usize;
        let mut bridge_candidate_tiles = 0usize;
        let mut selected_bridge_tiles = 0usize;
        let mut quiet_candidate_tiles = 0usize;
        let mut quiet_cross_candidate_tiles = 0usize;
        let mut selected_quiet_tiles = 0usize;
        let mut selected_quiet_cross_tiles = 0usize;
        let mut quiet_cross_candidate_dphi_sum = 0.0f64;
        let mut selected_quiet_cross_dphi_sum = 0.0f64;
        let mut quiet_cross_candidate_log_dphi_sum = 0.0f64;
        let mut selected_quiet_cross_log_dphi_sum = 0.0f64;
        let potential_span = solution
            .potential
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            - solution
                .potential
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
        let quiet_dphi_resolution_floor = potential_span.max(f64::MIN_POSITIVE)
            * solution.stats.relative_residual.max(64.0 * f64::EPSILON);
        let mut sketch_solve_iterations = 0usize;
        if quiet_tiles_per_matrix > 0 {
            let membership = support.node_membership(network.node_count())?;
            let mut quiet_scored =
                std::collections::HashMap::<u64, Vec<QuietCandidateScore>>::new();
            self.perf.start("electrical_bridge_rank");
            let mut append_quiet = |meta: G8EdgeMeta, u: usize, v: usize, conductance: f64| {
                let cross = membership.is_cross_path_pair(u, v);
                let dphi = (solution.potential[u] - solution.potential[v]).abs();
                let log_resolved_dphi = dphi.max(quiet_dphi_resolution_floor).ln();
                quiet_candidate_tiles += 1;
                if cross {
                    quiet_cross_candidate_tiles += 1;
                    quiet_cross_candidate_dphi_sum += dphi;
                    quiet_cross_candidate_log_dphi_sum +=
                        dphi.max(quiet_dphi_resolution_floor).ln();
                }
                quiet_scored.entry(meta.matrix_id).or_default().push((
                    cross,
                    log_resolved_dphi,
                    dphi,
                    conductance,
                    (meta.row_tile, meta.col_tile),
                ));
            };
            // An admitted tile is a domain for birthing absent scalar coordinates. A tile
            // may therefore be a useful admission candidate even when it already contains
            // some live coordinates; exclude only tiles already selected by a sampled path.
            for (ei, edge) in network.edges().iter().enumerate() {
                if !support.edge_mask[ei] {
                    if let Some(meta) = meta[ei] {
                        append_quiet(meta, edge.u, edge.v, edge.conductance);
                    }
                }
            }
            for c in &candidates {
                append_quiet(c.meta, c.u, c.v, c.conductance);
            }
            for (matrix_id, mut xs) in quiet_scored {
                // Prefer disjoint sampled-path memberships, then the smallest voltage
                // drop. Conductance is only a deterministic energetic tie-breaker.
                rank_quiet_cross_candidates(&mut xs);
                let selected = by_matrix.entry(matrix_id).or_default();
                let before = selected.len();
                for (cross, _, dphi, _, tile_id) in xs {
                    if selected.len() - before >= quiet_tiles_per_matrix {
                        break;
                    }
                    if selected.insert(tile_id) && cross {
                        selected_quiet_cross_tiles += 1;
                        selected_quiet_cross_dphi_sum += dphi;
                        selected_quiet_cross_log_dphi_sum +=
                            dphi.max(quiet_dphi_resolution_floor).ln();
                    }
                }
                selected_quiet_tiles += selected.len() - before;
            }
            self.perf.stop("electrical_bridge_rank");
        }
        if resistance_dimensions > 0
            && (leverage_tiles_per_matrix > 0 || bridge_tiles_per_matrix > 0)
        {
            self.perf.start("electrical_solve");
            let sketch_config = crate::electrical::CgConfig {
                relative_tolerance: 1.0e-5,
                max_iterations: 2_000,
            };
            let sketch = if let Some(f) = &factor {
                network.resistance_sketch_with_approx_chol(
                    resistance_dimensions,
                    sketch_config,
                    rng,
                    f,
                )
            } else {
                network.resistance_sketch(resistance_dimensions, sketch_config, rng)
            };
            self.perf.stop("electrical_solve");
            let sketch = sketch?;
            sketch_solve_iterations = sketch.total_solve_iterations;
            let mut scored = std::collections::HashMap::<u64, Vec<(f64, (u32, u32))>>::new();
            let mut bridge_scored = std::collections::HashMap::<u64, Vec<(f64, (u32, u32))>>::new();
            let membership = support.node_membership(network.node_count())?;
            self.perf.start("electrical_bridge_rank");
            for (ei, edge) in network.edges().iter().enumerate() {
                if support.edge_mask[ei] {
                    continue;
                }
                if let Some(m) = meta[ei] {
                    let novelty = sketch.novelty(edge.u, edge.v, edge.conductance)?;
                    scored
                        .entry(m.matrix_id)
                        .or_default()
                        .push((novelty, (m.row_tile, m.col_tile)));
                    leverage_candidate_tiles += 1;
                    if membership.is_cross_path_pair(edge.u, edge.v) {
                        bridge_scored
                            .entry(m.matrix_id)
                            .or_default()
                            .push((novelty, (m.row_tile, m.col_tile)));
                        bridge_candidate_tiles += 1;
                    }
                }
            }
            for c in &candidates {
                let novelty = sketch.novelty(c.u, c.v, c.conductance)?;
                scored
                    .entry(c.meta.matrix_id)
                    .or_default()
                    .push((novelty, (c.meta.row_tile, c.meta.col_tile)));
                leverage_candidate_tiles += 1;
                if membership.is_cross_path_pair(c.u, c.v) {
                    bridge_scored
                        .entry(c.meta.matrix_id)
                        .or_default()
                        .push((novelty, (c.meta.row_tile, c.meta.col_tile)));
                    bridge_candidate_tiles += 1;
                }
            }
            for (matrix_id, mut xs) in bridge_scored {
                xs.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.1.cmp(&b.1))
                });
                let selected = by_matrix.entry(matrix_id).or_default();
                let before = selected.len();
                for (_, tile_id) in xs {
                    if selected.len() - before >= bridge_tiles_per_matrix {
                        break;
                    }
                    selected.insert(tile_id);
                }
                selected_bridge_tiles += selected.len() - before;
            }
            for (matrix_id, mut xs) in scored {
                xs.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.1.cmp(&b.1))
                });
                let selected = by_matrix.entry(matrix_id).or_default();
                let before = selected.len();
                for (_, tile_id) in xs {
                    if selected.len() - before >= leverage_tiles_per_matrix {
                        break;
                    }
                    selected.insert(tile_id);
                }
                selected_leverage_tiles += selected.len() - before;
            }
            self.perf.stop("electrical_bridge_rank");
        }
        for (bi, bl) in self.blocks.iter_mut().enumerate() {
            let base = bi as u64 * PROJ_PER_BLOCK;
            bl.each_layer_mut(|pj, w| {
                w.s.set_path_admission_tiles(
                    tile,
                    by_matrix
                        .remove(&(base + pj))
                        .unwrap_or_default()
                        .into_iter()
                        .collect(),
                );
            });
        }
        Ok(G8Stats {
            nodes: network.node_count(),
            edges: network.edges().len(),
            paths: support.paths.len(),
            selected_projection_tiles: support
                .edge_mask
                .iter()
                .enumerate()
                .filter(|&(i, x)| *x && meta[i].is_some())
                .count(),
            leverage_candidate_tiles,
            selected_leverage_tiles,
            bridge_candidate_tiles,
            selected_bridge_tiles,
            quiet_candidate_tiles,
            quiet_cross_candidate_tiles,
            selected_quiet_tiles,
            selected_quiet_cross_tiles,
            quiet_cross_candidate_mean_dphi: quiet_cross_candidate_dphi_sum
                / quiet_cross_candidate_tiles.max(1) as f64,
            selected_quiet_cross_mean_dphi: selected_quiet_cross_dphi_sum
                / selected_quiet_cross_tiles.max(1) as f64,
            quiet_cross_candidate_geomean_dphi: if quiet_cross_candidate_tiles == 0 {
                0.0
            } else {
                (quiet_cross_candidate_log_dphi_sum / quiet_cross_candidate_tiles as f64).exp()
            },
            selected_quiet_cross_geomean_dphi: if selected_quiet_cross_tiles == 0 {
                0.0
            } else {
                (selected_quiet_cross_log_dphi_sum / selected_quiet_cross_tiles as f64).exp()
            },
            quiet_dphi_resolution_floor,
            clipped_conductance_edges,
            factor_steps,
            factor_milliseconds,
            solve_iterations: solution.stats.iterations,
            sketch_solve_iterations,
            relative_residual: solution.stats.relative_residual,
            reverse_current_fraction: network.reverse_current_fraction(&solution.edge_current),
        })
    }

    /// G1 generational structural check + regrowth over all projections. Aggregates the
    /// per-matrix `CollectionStats` for post-hoc analysis. Population invariants asserted
    /// per matrix (in `collect_generational`); aggregate is left for the caller to log.
    pub fn cml_collect_generational(
        &mut self,
        theta_dead: f32,
        cold_v: f32,
        nursery_promote_after: u16,
        young_promote_after: u16,
        young_demote_after: u16,
        tenured_demote_after: u16,
        regrow_fraction: f32,
        guided: bool,
        rng: &mut Rng,
    ) -> crate::sparse::CollectionStats {
        self.perf.start("collector");
        let mut total = crate::sparse::CollectionStats::default();
        for bl in self.blocks.iter_mut() {
            bl.each_layer_mut(|_, w| {
                total += w.s.collect_generational(
                    theta_dead,
                    cold_v,
                    nursery_promote_after,
                    young_promote_after,
                    young_demote_after,
                    tenured_demote_after,
                    regrow_fraction,
                    guided,
                    rng,
                );
            });
        }
        self.perf.stop("collector");
        total
    }

    /// G2 aggregator: rank-normalized keep-score retirement over all projections.
    #[allow(clippy::too_many_arguments)]
    pub fn cml_collect_generational_g2(
        &mut self,
        theta_dead: f32,
        eps: f32,
        q_nursery: f32,
        q_young: f32,
        q_tenured: f32,
        nursery_persist: u16,
        young_persist: u16,
        tenured_persist: u16,
        cap_del: f32,
        cap_demy: f32,
        cap_demt: f32,
        regrow_fraction: f32,
        guided: bool,
        rng: &mut Rng,
    ) -> crate::sparse::CollectionStats {
        self.perf.start("collector");
        let mut total = crate::sparse::CollectionStats::default();
        const PROJ_PER_BLOCK: u64 = 7; // must match Model::new matrix_id assignment
        for (bi, bl) in self.blocks.iter_mut().enumerate() {
            let base = bi as u64 * PROJ_PER_BLOCK;
            bl.each_layer_mut(|pj, w| {
                total += w.s.collect_generational_g2(
                    base + pj,
                    theta_dead,
                    eps,
                    q_nursery,
                    q_young,
                    q_tenured,
                    nursery_persist,
                    young_persist,
                    tenured_persist,
                    cap_del,
                    cap_demy,
                    cap_demt,
                    regrow_fraction,
                    guided,
                    rng,
                );
            });
        }
        self.perf.stop("collector");
        total
    }

    /// G3 aggregator: elastic density-biased retirement + admission hardening.
    #[allow(clippy::too_many_arguments)]
    pub fn cml_collect_generational_g3(
        &mut self,
        theta_dead: f32,
        eps: f32,
        q_nursery: f32,
        q_young: f32,
        q_tenured: f32,
        nursery_persist: u16,
        young_persist: u16,
        tenured_persist: u16,
        cap_del: f32,
        cap_demy: f32,
        cap_demt: f32,
        elastic: crate::sparse::AllocPolicy,
        guided: bool,
        rng: &mut Rng,
    ) -> crate::sparse::CollectionStats {
        self.perf.start("collector");
        let mut total = crate::sparse::CollectionStats::default();
        const PROJ_PER_BLOCK: u64 = 7;
        for (bi, bl) in self.blocks.iter_mut().enumerate() {
            let base = bi as u64 * PROJ_PER_BLOCK;
            bl.each_layer_mut(|pj, w| {
                total += w.s.collect_generational_g3(
                    base + pj,
                    theta_dead,
                    eps,
                    q_nursery,
                    q_young,
                    q_tenured,
                    nursery_persist,
                    young_persist,
                    tenured_persist,
                    cap_del,
                    cap_demy,
                    cap_demt,
                    elastic,
                    guided,
                    rng,
                );
            });
        }
        self.perf.stop("collector");
        total
    }

    pub fn perf_report(&self) {
        self.perf.report();
    }
}

#[derive(Debug)]
struct CorpusSpans {
    spans: Vec<(usize, usize)>,
    cumulative_starts: Vec<u64>,
    total_starts: u64,
}

impl CorpusSpans {
    fn from_ranges(
        ranges: impl IntoIterator<Item = (usize, usize)>,
        seq_len: usize,
        data_len: usize,
    ) -> Result<Self, String> {
        let mut spans = Vec::new();
        let mut cumulative_starts = Vec::new();
        let mut total_starts = 0u64;
        for (start, end) in ranges {
            if start >= end || end > data_len {
                return Err(format!(
                    "invalid corpus span [{start},{end}) for {data_len} bytes"
                ));
            }
            let count = end.saturating_sub(start).saturating_sub(seq_len) as u64;
            if count == 0 {
                continue;
            }
            total_starts = total_starts
                .checked_add(count)
                .ok_or_else(|| "corpus window count overflow".to_string())?;
            spans.push((start, end));
            cumulative_starts.push(total_starts);
        }
        if spans.is_empty() {
            return Err(format!("no corpus span is longer than seq_len={seq_len}"));
        }
        Ok(Self {
            spans,
            cumulative_starts,
            total_starts,
        })
    }

    fn from_tsv(
        path: &str,
        wanted_split: &str,
        seq_len: usize,
        data_len: usize,
        merge_sequence_groups: bool,
    ) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut previous_split = "";
        let mut previous_group = "";
        for (line_no, line) in text.lines().enumerate() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split('\t');
            let split = fields.next().unwrap_or("");
            let start = fields
                .next()
                .ok_or_else(|| format!("{path}:{} missing start", line_no + 1))?
                .parse::<usize>()
                .map_err(|e| format!("{path}:{} bad start: {e}", line_no + 1))?;
            let end = fields
                .next()
                .ok_or_else(|| format!("{path}:{} missing end", line_no + 1))?
                .parse::<usize>()
                .map_err(|e| format!("{path}:{} bad end: {e}", line_no + 1))?;
            let _document_id = fields.next();
            let sequence_group = fields.next().unwrap_or("");
            if split == wanted_split {
                if merge_sequence_groups
                    && !sequence_group.is_empty()
                    && previous_split == split
                    && previous_group == sequence_group
                {
                    ranges
                        .last_mut()
                        .expect("a previous matching sequence span")
                        .1 = end;
                } else {
                    ranges.push((start, end));
                }
            }
            previous_split = split;
            previous_group = sequence_group;
        }
        Self::from_ranges(ranges, seq_len, data_len)
            .map_err(|e| format!("{path} split={wanted_split}: {e}"))
    }

    fn start_at(&self, logical: u64) -> usize {
        debug_assert!(logical < self.total_starts);
        let span = self
            .cumulative_starts
            .partition_point(|&end| end <= logical);
        let prior = if span == 0 {
            0
        } else {
            self.cumulative_starts[span - 1]
        };
        self.spans[span].0 + (logical - prior) as usize
    }

    fn sample_start(&self, rng: &mut Rng) -> usize {
        self.start_at(rng.uniform_below(self.total_starts))
    }

    fn fixed_starts(&self, count: usize) -> Vec<usize> {
        assert!(count > 0);
        (0..count)
            .map(|i| {
                let logical = if count == 1 {
                    0
                } else {
                    (self.total_starts - 1) * i as u64 / (count - 1) as u64
                };
                self.start_at(logical)
            })
            .collect()
    }
}

#[derive(Debug)]
struct TrainingSampler {
    stride: usize,
    cursor: Option<(usize, usize)>, // (span index, next global byte offset)
}

impl TrainingSampler {
    fn new(stride: usize, seq_len: usize) -> Self {
        assert!(
            stride == 0 || stride < seq_len,
            "--sample_stride must be 0 (independent) or less than seq_len={seq_len} for overlap"
        );
        Self {
            stride,
            cursor: None,
        }
    }

    fn sample_start(&mut self, spans: &CorpusSpans, rng: &mut Rng, seq_len: usize) -> usize {
        if self.stride == 0 {
            return spans.sample_start(rng);
        }
        let (span_index, start) = self.cursor.take().unwrap_or_else(|| {
            let span_index = rng.uniform_below(spans.spans.len() as u64) as usize;
            (span_index, spans.spans[span_index].0)
        });
        let (_, span_end) = spans.spans[span_index];
        let next = start.saturating_add(self.stride);
        if next < span_end.saturating_sub(seq_len) {
            self.cursor = Some((span_index, next));
        }
        start
    }

    fn checkpoint_state(&self) -> (u64, u64) {
        self.cursor
            .map(|(span, start)| (span as u64 + 1, start as u64))
            .unwrap_or((0, 0))
    }

    fn restore_checkpoint_state(&mut self, span_plus_one: u64, start: u64) {
        self.cursor = if span_plus_one == 0 {
            None
        } else {
            Some(((span_plus_one - 1) as usize, start as usize))
        };
    }
}

fn corpus_window(data: &[u8], start: usize, seq_len: usize) -> (Vec<usize>, Vec<usize>) {
    let toks = (0..seq_len).map(|i| data[start + i] as usize).collect();
    let tgts = (0..seq_len).map(|i| data[start + i + 1] as usize).collect();
    (toks, tgts)
}

fn write_live_metric(
    sink: &mut Option<std::io::BufWriter<std::fs::File>>,
    record: std::fmt::Arguments<'_>,
) {
    use std::io::Write as _;
    let failed = sink.as_mut().is_some_and(|writer| {
        writeln!(writer, "{record}")
            .and_then(|_| writer.flush())
            .is_err()
    });
    if failed {
        eprintln!("# metrics log disabled after write failure");
        *sink = None;
    }
}

/// Grad-check (finite differences on the embedding) then train the FULL ultra-sparse CML
/// transformer: born-dense → contribution-decimated to a density budget, ring + separable
/// regrowth firing, low-rank escape backbone. Full release.
pub fn run(data: &[u8], seed: u64, steps: usize, structured: bool, args: &crate::cli::Args) {
    let gi = |k: &str, d: i64| args.i64(k, d);
    let gf = |k: &str, d: f32| args.f32(k, d);
    let gs = |k: &str, d: &str| args.string(k, d);
    let gu = |k: &str, d: u64| args.u64(k, d);
    let logical_workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let default_workers = logical_workers.min(16);
    let workers = gi("--workers", default_workers as i64).max(1) as usize;
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .thread_name(|index| format!("prime-worker-{index}"))
        .build_global()
        .unwrap_or_else(|error| panic!("cannot build {workers}-thread worker pool: {error}"));
    let init_seed = gu("--init_seed", seed);
    let data_seed = gu("--data_seed", seed ^ 0x0000_0000_0000_DA7A);
    let dynamics_seed = gu("--dynamics_seed", seed ^ 0xD1A4_1C50_5EED_0001);
    let electrical_root_seed = gu("--electrical_seed", seed ^ 0xE1EC_7A1C_A15E_0008);
    let mut init_rng = Rng::new(init_seed);
    let mut rng = Rng::new(dynamics_seed);
    let arm = gs("--arm", "g1");
    assert!(
        matches!(arm.as_str(), "g1" | "g2" | "g3" | "g4" | "g5" | "g6" | "g8"),
        "--arm must be one of g1, g2, g3, g4, g5, g6, g8 (got {arm})"
    );
    let batch = (gi("--batch", 1).max(1)) as usize; // windows per optimizer step
    let arch = gs("--arch", "mini");
    assert!(
        matches!(arch.as_str(), "mini" | "prime-chunks" | "gemma4-31b"),
        "--arch must be mini, prime-chunks, or gemma4-31b (got {arch})"
    );
    let gemma4 = arch == "gemma4-31b";
    let prime_arch = arch == "prime-chunks";
    let attention_impl_name = gs(
        "--attention_impl",
        if prime_arch {
            "prime_chunks_rolling"
        } else {
            "materialized"
        },
    );
    let attention_impl = match attention_impl_name.as_str() {
        "materialized" => AttentionImpl::Materialized,
        "online" => AttentionImpl::Online,
        "dense_bidi" => AttentionImpl::DenseBidirectional,
        "prime_chunks_rolling" => AttentionImpl::PrimeChunksRolling,
        "prime_chunks_causal" => AttentionImpl::PrimeChunksCausal,
        "expander" => AttentionImpl::Expander {
            degree: gi("--attention_degree", 10).max(1) as usize,
            local_radius: gi("--attention_local_radius", 0).max(0) as usize,
            switches_per_edge: gi("--attention_switches_per_edge", 8).max(0) as usize,
        },
        _ => panic!("--attention_impl must be materialized, online, dense_bidi, prime_chunks_rolling, prime_chunks_causal, or expander (got {attention_impl_name})"),
    };
    let prime_chunk_cycle = crate::attention_support::parse_prime_chunk_cycle(&gs(
        "--prime_chunk_cycle",
        &crate::attention_support::PRIME_CHUNK_CYCLE
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(","),
    ))
    .unwrap_or_else(|error| panic!("invalid --prime_chunk_cycle: {error}"));
    let prime_kernel = gs("--prime_kernel", "static8");
    assert!(
        matches!(prime_kernel.as_str(), "static8" | "sgemm"),
        "--prime_kernel must be static8 or sgemm (got {prime_kernel})"
    );
    let projection_impl_name = gs("--projection_impl", "panel");
    let sequence_kernel = match projection_impl_name.as_str() {
        "scalar" => SequenceKernel::Scalar,
        "panel" => SequenceKernel::Panel,
        _ => panic!("--projection_impl must be scalar or panel (got {projection_impl_name})"),
    };
    let dm = if gemma4 {
        crate::budget::gemma4_31b::D_MODEL
    } else if prime_arch {
        gi("--d_model", 512) as usize
    } else {
        gi("--d_model", 128) as usize
    };
    let nl = if gemma4 {
        crate::budget::gemma4_31b::N_LAYER
    } else if prime_arch {
        gi("--n_layer", 71) as usize
    } else {
        gi("--n_layer", 4) as usize
    };
    let nh = if gemma4 {
        32
    } else if prime_arch {
        gi("--n_head", 8) as usize
    } else {
        gi("--n_head", 4) as usize
    };
    let sl = gi(
        "--seq_len",
        if gemma4 {
            8
        } else if prime_arch {
            127
        } else {
            64
        },
    ) as usize;
    assert!(
        gemma4 || (nh > 0 && dm % nh == 0),
        "d_model must divide evenly over n_head"
    );
    let nkh = if gemma4 {
        16
    } else {
        gi("--n_kv_head", nh as i64) as usize
    };
    let dh = if gemma4 {
        256
    } else {
        gi("--d_head", (dm / nh) as i64) as usize
    };
    let dff = if gemma4 {
        crate::budget::gemma4_31b::D_FF
    } else if prime_arch {
        gi("--d_ff", 1_024) as usize
    } else {
        gi("--d_ff", (dm * 2) as i64) as usize
    };
    let ambient = if gemma4 {
        crate::budget::gemma4_31b::linear_shapes()
            .iter()
            .map(|s| s.ambient())
            .sum::<usize>()
    } else {
        let hd = nh * dh;
        let kv_hd = nkh * dh;
        (hd * dm + 2 * kv_hd * dm + dm * hd + 3 * dff * dm) * nl
    };
    let cfg = Cfg {
        d_model: dm,
        n_layer: nl,
        n_head: nh,
        n_kv_head: nkh,
        d_head: dh,
        d_ff: dff,
        seq_len: sl,
        vocab: 256,
        live: {
            let explicit = gi("--sparse_budget", -1);
            if explicit >= 0 {
                explicit as usize
            } else if gemma4 {
                10_000_000
            } else {
                let ld = gi("--live_div", 16) as usize;
                if ld == 0 {
                    ambient
                } else {
                    (dm * dm / ld).max(1500).saturating_mul(7 * nl).min(ambient)
                }
            }
        },
        rank: gi("--rank", if gemma4 { 0 } else { 4 }).max(0) as usize,
        structured,
        rope_theta: gf("--rope_theta", 10_000.0),
        gemma4,
        perf_events: gi("--perf_events", 0) != 0,
        attention_impl,
        prime_chunk_cycle,
        sequence_kernel,
    };
    // CASCADE controller (GPT design). Outer proportional density loop steers the ratio
    // setpoint; inner RatioController drives λ algebraically. Earned-dead pruning turns
    // pressure into structural sparsity. Density is now a real regulated variable.
    //   outer:  ratio_target = base_ratio · (density / target_density)^alpha
    //   inner:  λ solves  λ · P_raw / L_task ≈ ratio_target
    // By default the exact global sparse budget IS the density target. An explicit
    // --target_density remains available for density-dynamics experiments.
    let target_density = gf("--target_density", cfg.live as f32 / ambient as f32);
    let (base_ratio, density_exp) = (gf("--base_ratio", 0.10), 0.5f32); // outer P-only in log-space
                                                                        // EMA half-life ~10 steps < churn (25) so post-prune stats settle before next event
    let mut ctrl =
        crate::control::RatioController::new(1e-6, base_ratio, 0.20, 0.50, 1e-8, 10.0, 0.85);
    // ==== G1 constants — kept together near the training config, easy to alter ====
    let theta_dead = 2e-3f32;
    let cold_v = 1e-5f32;
    let pressure = crate::sparse::GenerationPressure::G1; // 4 : 1 : 0.25
                                                          // Generation timing (also in the collector's rules; kept here for visibility):
    let nursery_promote_after = 4u16;
    let young_promote_after = 16u16;
    let young_demote_after = 8u16;
    let tenured_demote_after = 16u16;
    let cml_enabled = gi("--cml", 1) != 0;
    let check_every = gi("--check_every", 25).max(0) as usize; // 0 = static support (no collections)
    let warmup_steps = gi("--warmup_steps", if gemma4 { 100 } else { 0 }).max(0) as usize;
    let regularization_ramp =
        gi("--regularization_ramp", if gemma4 { 50 } else { 1 }).max(1) as usize;
    let guided = true;
    let regrow_fraction = 0.02f32;
    // ==== G2 constants — rank-normalized keep-score retirement (only used when arm=g2) ====
    let keep_eps = 1e-8f32;
    let q_nursery = 0.10f32; // bottom 10% of matrix keep-scores
    let q_young = 0.05f32; // bottom 5%
    let q_tenured = 0.01f32; // bottom 1%
    let cap_del_frac = 0.01f32; // ≤1% of live nursery deletions per collection
    let cap_demy_frac = 0.01f32; // ≤1% young demotions
    let cap_demt_frac = 0.0025f32; // ≤0.25% tenured demotions
                                   // ==== G3 constants — elastic density bias (only used when arm=g3) ====
    let preferred_density = target_density; // KNEE of the elastic response, not a setpoint
    let g3_elastic = crate::sparse::AllocPolicy::Elastic {
        preferred_density,
        kappa: 1.0,
        tau: 0.5,
        p: 2.0, // pressure = κ·softplus(e/τ)^p
        beta: 1.0,
        gamma: 0.5,          // admission softening / retirement hardening
        explore_frac: 0.004, // base exploration ∝ ambient (NOT live)
        replace_frac: 1.0,   // replace just-retired flow
    };
    // ==== G4 constants — deficit-driven, dimension-correct admission (arm=g4) ====
    let g4_deficit = crate::sparse::AllocPolicy::Deficit {
        preferred_density,
        kappa: 1.0,
        tau: 0.5,
        p: 2.0,
        beta: 1.0,
        gamma: 0.5,
        explore_live_frac: 0.004, // exploration ∝ live — scale-free balance
        replace_frac: 1.0,
        fill_rate: 0.25, // recover 25% of any density deficit per event
        reap_grace: 4,
        reap_rate: 0.0,
        reap_cap: 0.02, // g4: reap OFF
        k_evict: 0,
    };
    // ==== G5 = G4 + budget reap: newborns learn for reap_grace checks, then the
    // population's lowest keep-scores are reaped toward target (arm=g5) ====
    let g5_reap = crate::sparse::AllocPolicy::Deficit {
        preferred_density,
        kappa: 1.0,
        tau: 0.5,
        p: 2.0,
        beta: 1.0,
        gamma: 0.5,
        explore_live_frac: 0.004,
        replace_frac: 1.0,
        fill_rate: 0.25,
        reap_grace: 4,
        reap_rate: 0.25,
        reap_cap: 0.02,
        k_evict: 0, // g5: instant reap
    };
    // ==== G6 = admit first, condemn lowest (old or new, post-warmup), squeeze mass
    // into correlates via boosted L1, evict empty husks (arm=g6) ====
    let g6_k_evict = gi("--k_evict", 4) as u16;
    let g6_evac = crate::sparse::AllocPolicy::Deficit {
        preferred_density,
        kappa: 1.0,
        tau: 0.5,
        p: 2.0,
        beta: 1.0,
        gamma: 0.5,
        explore_live_frac: 0.004,
        replace_frac: 1.0,
        fill_rate: 0.25,
        reap_grace: gi("--grace", 12) as u16, // 300 steps residency; closes stagger loophole
        reap_rate: gf("--reap_rate", 0.1),    // surplus servo tau ~= 10 collections
        reap_cap: gf("--reap_cap", 0.005),    // stream (~5k/coll at 1M), not a wave
        k_evict: g6_k_evict,
    };
    let g6_evict_boost = gf("--evict_boost", 8.0);
    let g8_tile = gi("--g8_tile", 64).max(1) as u32;
    let g8_paths = gi("--g8_paths", 512).max(1) as usize;
    let g8_resistance_dims = gi("--g8_resistance_dims", 4).max(0) as usize;
    let g8_leverage_tiles = gi("--g8_leverage_tiles", 2).max(0) as usize;
    let g8_bridge_tiles = gi("--g8_bridge_tiles", 2).max(0) as usize;
    let g8_quiet_tiles = gi("--g8_quiet_tiles", 0).max(0) as usize;
    let g8_conductance_span = gf("--g8_conductance_span", 4.0).max(0.0) as f64;
    let g8_solver = gs("--g8_solver", "ac2");
    let g8_ac_k = gi("--g8_ac_k", 2).max(1) as u32;
    println!("# arch = {arch}  arm = {arm}  batch = {batch}");
    println!("# worker pool {workers} threads ({logical_workers} logical CPUs visible)");
    if attention_impl.uses_prime_chunks() {
        println!(
            "# prime chunk cycle {:?} trailer=masked logical padding",
            cfg.prime_chunk_cycle
        );
    }
    println!(
        "# seeds run={} init={} data={} dynamics={} electrical={}",
        seed, init_seed, data_seed, dynamics_seed, electrical_root_seed
    );
    let t = cfg.seq_len;
    let attention_probe_spec = if gi("--attention_probe", 0) != 0 {
        let selector = |name: &str| {
            let value = gi(name, -1);
            (value >= 0).then_some(value as usize)
        };
        let reconstruction = gi("--attention_probe_reconstruct", 0) != 0;
        let reconstruction_budgets = if reconstruction {
            let text = gs(
                "--attention_probe_budgets",
                "2,3,4,7,8,16,17,31,32,64,67,127,128,256,257",
            );
            let mut budgets: Vec<usize> = text
                .split(',')
                .map(|item| {
                    item.parse::<usize>().unwrap_or_else(|_| {
                        panic!("invalid attention reconstruction budget {item:?}")
                    })
                })
                .collect();
            assert!(
                budgets.iter().all(|budget| *budget > 0),
                "attention reconstruction budgets must be positive"
            );
            budgets.sort_unstable();
            budgets.dedup();
            budgets
        } else {
            Vec::new()
        };
        let control_seed = reconstruction.then(|| {
            let replay = gs("--attention_probe_control_seed", "");
            if replay.is_empty() {
                crate::sampling::ExperimentSeed::from_system_entropy()
                    .expect("system entropy for attention reconstruction control")
            } else {
                crate::sampling::ExperimentSeed::from_hex(&replay)
                    .unwrap_or_else(|error| panic!("invalid attention control seed: {error}"))
            }
        });
        Some((
            selector("--attention_probe_layer"),
            selector("--attention_probe_head"),
            selector("--attention_probe_query"),
            reconstruction_budgets,
            control_seed,
        ))
    } else {
        None
    };
    assert!(
        attention_probe_spec.is_none() || !cfg.attention_impl.final_next_byte(),
        "attention reconstruction probe currently requires causal materialized/online attention"
    );
    #[cfg(feature = "alloc-profile")]
    let alloc_model = crate::alloc_profile::Snapshot::now();
    let mut m = Model::new(cfg, init_seed, young_promote_after, &mut init_rng);
    m.set_side_energy_tracking(cml_enabled);
    m.prime_static_enabled = prime_kernel == "static8";
    let objective_tokens = if m.cfg.attention_impl.final_next_byte() {
        1
    } else {
        t
    };
    #[cfg(feature = "alloc-profile")]
    alloc_model.report_since("model.new");
    let (nz0, tot0) = m.density();
    println!("# {} transformer  code {}  d_model {} n_layer {} q_head {} kv_head {} head_dim {} d_ff {} seq_len {} attention_impl {:?} objective={} projection_impl {:?}  born {:.5}% -> target {:.5}% density  ({} live / {} ambient)",
             if cml_enabled { "FULL CML" } else { "CML-OFF" },
             env!("CODE_VERSION"), m.cfg.d_model, m.cfg.n_layer, m.cfg.n_head,
             m.cfg.n_kv_head, m.cfg.d_head, m.cfg.d_ff, m.cfg.seq_len, m.cfg.attention_impl,
             if m.cfg.attention_impl.rolling_prefixes() {
                 "rolling-prefix-final-next-byte"
             } else if m.cfg.attention_impl.final_next_byte() {
                 "final-next-byte"
             } else {
                 "all-next-bytes"
             },
             m.cfg.sequence_kernel,
             100.0 * nz0 as f32 / tot0 as f32, 100.0 * target_density, nz0, tot0);
    println!(
        "# optimizer objectives/update={} (batch={} × objectives/window={})",
        batch
            * if m.cfg.attention_impl.rolling_prefixes() {
                t
            } else {
                objective_tokens
            },
        batch,
        if m.cfg.attention_impl.rolling_prefixes() {
            t
        } else {
            objective_tokens
        },
    );
    println!(
        "# prime kernel {}",
        prime_kernel_name(&m.cfg, m.prime_static_enabled)
    );
    println!(
        "# provenance git_commit={} source_sha3_256={}",
        env!("GIT_COMMIT"),
        env!("SOURCE_SHA3_256")
    );
    if m.blocks
        .iter()
        .any(|block| block.attention_support.is_some())
    {
        let mut row_min = usize::MAX;
        let mut row_max = 0usize;
        let mut column_min = usize::MAX;
        let mut column_max = 0usize;
        let mut proposed_switches = 0usize;
        let mut accepted_switches = 0usize;
        for block in &m.blocks {
            let support = block.attention_support.as_ref().unwrap();
            proposed_switches += support.proposed_switches;
            accepted_switches += support.accepted_switches;
            let mut columns = vec![0usize; t];
            for row in &support.incoming {
                row_min = row_min.min(row.len());
                row_max = row_max.max(row.len());
                for &source in row {
                    columns[source] += 1;
                }
            }
            column_min = column_min.min(*columns.iter().min().unwrap());
            column_max = column_max.max(*columns.iter().max().unwrap());
        }
        println!(
            "# attention support layers={} row_degree={}..{} column_degree={}..{} switches={}/{}",
            m.blocks.len(),
            row_min,
            row_max,
            column_min,
            column_max,
            accepted_switches,
            proposed_switches
        );
    }
    let n_train = (data.len() as f64 * 0.95) as usize;
    let mut pos = Rng::new(data_seed);
    let span_path = gs("--corpus_spans", "");
    let temporal_lists = gi("--sample_temporal_lists", 0) != 0;
    let (train_spans, val_spans) = if span_path.is_empty() {
        (
            CorpusSpans::from_ranges([(0, n_train)], t, data.len()).unwrap(),
            CorpusSpans::from_ranges([(n_train, data.len())], t, data.len()).unwrap(),
        )
    } else {
        (
            CorpusSpans::from_tsv(&span_path, "train", t, data.len(), temporal_lists)
                .unwrap_or_else(|e| panic!("{e}")),
            CorpusSpans::from_tsv(&span_path, "val", t, data.len(), temporal_lists)
                .unwrap_or_else(|e| panic!("{e}")),
        )
    };
    println!(
        "# corpus spans train_docs={} train_windows={} val_docs={} val_windows={} index={}",
        train_spans.spans.len(),
        train_spans.total_starts,
        val_spans.spans.len(),
        val_spans.total_starts,
        if span_path.is_empty() {
            "legacy-95/5"
        } else {
            &span_path
        }
    );
    let sample_stride = gi("--sample_stride", 0).max(0) as usize;
    let mut train_sampler = TrainingSampler::new(sample_stride, t);
    let sample_overlap = if sample_stride == 0 {
        0
    } else {
        t - sample_stride
    };
    println!(
        "# training sampler {}",
        if sample_stride == 0 {
            "independent uniform windows".to_string()
        } else {
            format!(
                "{} stride={sample_stride} overlap={sample_overlap} boundary={}",
                if temporal_lists {
                    "temporal-list"
                } else {
                    "rolling-book"
                },
                if temporal_lists {
                    "random-list-then-chronological"
                } else {
                    "uniform-random-book-start"
                }
            )
        }
    );
    let win = |sampler: &mut TrainingSampler,
               pos: &mut Rng,
               spans: &CorpusSpans|
     -> (usize, Vec<usize>, Vec<usize>) {
        let s = sampler.sample_start(spans, pos, t);
        let (toks, tgts) = corpus_window(data, s, t);
        (s, toks, tgts)
    };
    // ---- control plane + dataset trace (ctl.rs). --ctl <sock> enables; trace always on.
    let ctl_path = gs("--ctl", "");
    let ctl = if ctl_path.is_empty() {
        None
    } else {
        crate::ctl::Ctl::bind(&ctl_path)
    };
    let log_stem = gs("--stem", &format!("run_{arm}_s{seed}"));
    let resume = gi("--resume", 0) != 0;
    if let Some(parent) = std::path::Path::new(&log_stem)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).unwrap_or_else(|error| {
            panic!(
                "cannot create output directory {}: {error}",
                parent.display()
            )
        });
    }
    let corpus_digest = {
        let ext = gs("--corpus_digest", "");
        if !ext.is_empty() {
            ext
        } else {
            // In-binary content hash so provenance never depends on caller diligence.
            let h = crate::keccak::sha3_256(data);
            let hex: String = h.iter().map(|b| format!("{b:02x}")).collect();
            format!("sha3-256:{hex}")
        }
    };
    let trace_path = format!("{log_stem}.trace");
    let mut trace = crate::ctl::Trace::new(&trace_path, &corpus_digest, data_seed, t, batch)
        .unwrap_or_else(|error| panic!("cannot initialize dataset trace {trace_path}: {error}"));
    {
        use std::io::Write as _;
        let meta_path = format!("{log_stem}.trace.meta");
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&meta_path)
            .unwrap_or_else(|error| panic!("cannot append trace metadata {meta_path}: {error}"));
        writeln!(f, "code={}", env!("CODE_VERSION")).unwrap();
        writeln!(f, "git_commit={}", env!("GIT_COMMIT")).unwrap();
        writeln!(f, "source_sha3_256={}", env!("SOURCE_SHA3_256")).unwrap();
        writeln!(
            f,
            "run_seed={seed}\ninit_seed={init_seed}\n\
                dynamics_seed={dynamics_seed}\nelectrical_seed={electrical_root_seed}\n\
                sample_stride={sample_stride}\nsample_overlap={sample_overlap}\n\
                sample_temporal_lists={temporal_lists}"
        )
        .unwrap();
    }
    let metrics_path = format!("{log_stem}.metrics.log");
    let mut metrics = match std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resume)
        .truncate(!resume)
        .open(&metrics_path)
    {
        Ok(file) => Some(std::io::BufWriter::new(file)),
        Err(error) => {
            eprintln!("# live metrics disabled: {metrics_path}: {error}");
            None
        }
    };
    let objectives_per_window = m.cfg.attention_impl.optimizer_objectives_per_window(t);
    write_live_metric(
        &mut metrics,
        format_args!(
            "{{\"kind\":\"config\",\"seq_len\":{},\"batch\":{},\"objectives_per_update\":{},\"n_layer\":{},\"d_model\":{},\"workers\":{},\"attention\":\"{:?}\",\"attention_kernel\":\"{}\",\"cml\":{},\"prime_cycle\":{:?}}}",
            t,
            batch,
            batch * objectives_per_window,
            m.cfg.n_layer,
            m.cfg.d_model,
            workers,
            m.cfg.attention_impl,
            prime_kernel_name(&m.cfg, m.prime_static_enabled),
            cml_enabled,
            m.cfg.prime_chunk_cycle,
        ),
    );
    println!("# live metrics {metrics_path}");
    let mut quit_requested = false;
    let ckpt_every = gi("--ckpt_every", 200).max(0) as usize;
    let ckpt_path = format!("{log_stem}.ckpt");

    // ---- finite-difference gradient check (skipped on resume) ----
    if !resume && gi("--grad_check", if gemma4 { 0 } else { 1 }) != 0 {
        let saved_pos = pos.state();
        let (_s0, tk, tg) = win(&mut train_sampler, &mut pos, &train_spans);
        pos = Rng::from_state(saved_pos);
        train_sampler.cursor = None;
        m.zero_grad();
        let l0 = m.loss_and_grad(&tk, &tg, true);
        let eps = 1e-3f32;
        println!("# grad-check (analytic vs numeric, embedding entries):");
        let mut worst = 0.0f32;
        for &k in &[0usize, 37, 512, 999, 4000] {
            let a = m.emb_grad(k);
            let save = *m.emb_at(k);
            *m.emb_at(k) = save + eps;
            let lp = m.loss_and_grad(&tk, &tg, false);
            *m.emb_at(k) = save - eps;
            let lm = m.loss_and_grad(&tk, &tg, false);
            *m.emb_at(k) = save;
            let num = (lp - lm) / (2.0 * eps);
            let rel = (a - num).abs() / (a.abs() + num.abs() + 1e-8);
            worst = worst.max(rel);
            println!(
                "#   emb[{}]  analytic {:+.5}  numeric {:+.5}  rel {:.2e}",
                k, a, num, rel
            );
        }
        println!(
            "# worst rel err {:.2e}  ({})   init loss {:.3} nats/tok ({:.3}/byte)",
            worst,
            if worst < 1e-2 { "PASS" } else { "CHECK" },
            l0 / objective_tokens as f32,
            l0 / objective_tokens as f32
        );
    }

    // ---- deterministic validation windows (directive fix: prev 0.6-nat swings were
    // confounded with changing val windows). Defaults to 8 fixed held-out starts.
    // Profiling sweeps may request zero so a nominal one-step run measures exactly
    // one training forward/backward rather than one train plus eight val forwards.
    let val_count = gi("--val_windows", 8).max(0) as usize;
    let report_every = gi("--report_every", 50).max(1) as usize;
    let val_every = gi("--val_every", report_every as i64).max(1) as usize;
    let val_starts = if val_count == 0 {
        Vec::new()
    } else {
        val_spans.fixed_starts(val_count)
    };
    let val_windows: Vec<(Vec<usize>, Vec<usize>)> = val_starts
        .iter()
        .map(|&s| corpus_window(data, s, t))
        .collect();

    println!("step\ttask\tval\tdensity%\tlambda\tratio_set\tnursery%\tyoung%\ttenured%\twall");
    let t0 = std::time::Instant::now();
    let mut run_l = 0.0f64;
    let mut run_n = 0usize;
    let mut cur_density = nz0 as f32 / tot0 as f32;
    let mut installed_ratio_set = base_ratio;
    let mut last_stats = crate::sparse::CollectionStats::default();
    let mut start_step = 0usize;
    if resume {
        match std::fs::File::open(&ckpt_path) {
            Ok(f) => {
                let mut r = std::io::BufReader::new(f);
                m.load_ckpt(&mut r).expect("model ckpt");
                use crate::ckpt::{read_string, rsc, LOOP_STATE_MAGIC};
                let marker = rsc(&mut r);
                assert_eq!(
                    marker, LOOP_STATE_MAGIC,
                    "checkpoint lacks current loop-state header"
                );
                let checkpoint_code =
                    read_string(&mut r, 128, "code version").expect("checkpoint code version");
                let checkpoint_commit =
                    read_string(&mut r, 64, "Git commit").expect("checkpoint Git commit");
                let checkpoint_source =
                    read_string(&mut r, 64, "source SHA3-256").expect("checkpoint source SHA3-256");
                assert_eq!(
                    checkpoint_source,
                    env!("SOURCE_SHA3_256"),
                    "checkpoint source differs: checkpoint {checkpoint_source}, running {}",
                    env!("SOURCE_SHA3_256")
                );
                if checkpoint_commit != env!("GIT_COMMIT") {
                    println!("# resume: source-identical commit differs: checkpoint {checkpoint_commit}, running {}",
                             env!("GIT_COMMIT"));
                }
                println!("# resume provenance code={checkpoint_code} git_commit={checkpoint_commit} source_sha3_256={checkpoint_source}");
                start_step = rsc(&mut r) as usize;
                pos = Rng::from_state(rsc(&mut r));
                rng = Rng::from_state(rsc(&mut r));
                let span_plus_one = rsc(&mut r);
                let next_start = rsc(&mut r);
                train_sampler.restore_checkpoint_state(span_plus_one, next_start);
                let mut f4 = [0f32; 4];
                for x in f4.iter_mut() {
                    *x = f32::from_bits(rsc(&mut r) as u32);
                }
                ctrl.ckpt_restore((f4[0], f4[1], f4[2], f4[3]));
                installed_ratio_set = f32::from_bits(rsc(&mut r) as u32);
                run_l = f64::from_bits(rsc(&mut r));
                run_n = rsc(&mut r) as usize;
                let sp = (rsc(&mut r), rsc(&mut r) as u32);
                rng.restore_spare(sp);
                println!("# resume: {ckpt_path} at step {start_step}");
            }
            Err(e) => panic!("--resume 1 but {ckpt_path}: {e}"),
        }
    }
    if let Some((probe_layer, probe_head, probe_query, reconstruction_budgets, control_seed)) =
        attention_probe_spec
    {
        m.configure_attention_probe(
            probe_layer,
            probe_head,
            probe_query,
            reconstruction_budgets.clone(),
            control_seed,
        );
        println!("# attention probe once on first training example layer={probe_layer:?} head={probe_head:?} query={probe_query:?} (None means all layers/heads or final query)");
        if let Some(control_seed) = control_seed {
            println!("# attention reconstruction control_seed={} budgets={reconstruction_budgets:?} budget counts retained scalar values; Haar includes its DC coefficient",
                control_seed.to_hex());
        }
    }
    for step in (start_step + 1)..=steps {
        // Minibatch of `batch` windows. PrimeChunksRolling evaluates every revealed prefix:
        // each prefix contributes one final-next-byte gradient and one contribution-energy
        // observation. Other objectives retain one gradient observation per full window.
        m.zero_grad();
        let mut l = 0.0f32;
        let mut gradient_examples = 0usize;
        let mut step_samples = Vec::with_capacity(batch);
        for _ in 0..batch {
            let (ws, tk, tg) = win(&mut train_sampler, &mut pos, &train_spans);
            trace.record(ws);
            gradient_examples += objectives_per_window;
            let sample_loss = if m.cfg.attention_impl.rolling_prefixes() {
                m.rolling_prefix_loss_and_grad(&tk, &tg, true, cml_enabled)
            } else {
                if cml_enabled {
                    m.mb_snapshot();
                }
                let loss = m.loss_and_grad(&tk, &tg, true);
                if cml_enabled {
                    m.mb_accum();
                }
                loss
            };
            l += sample_loss;
            step_samples.push((ws, sample_loss / objective_tokens as f32));
        }
        if cml_enabled {
            m.mb_finalize(gradient_examples as f32);
        } else {
            m.mb_finalize_grad_only(gradient_examples as f32);
        }
        let l = l / batch as f32;
        let in_warmup = step <= warmup_steps;
        let reg_scale = if in_warmup {
            0.0
        } else {
            ((step - warmup_steps) as f32 / regularization_ramp as f32).min(1.0)
        };
        let raw_pen = if cml_enabled {
            m.cml_pre_adam(
                reg_scale * ctrl.lambda(),
                pressure,
                if matches!(arm.as_str(), "g6" | "g8") && !in_warmup {
                    g6_evict_boost
                } else {
                    1.0
                },
                if matches!(arm.as_str(), "g6" | "g8") && !in_warmup {
                    gf("--l2_spread", 1.0)
                } else {
                    0.0
                },
            )
        } else {
            0.0
        }; // λ-free, generation-weighted
        m.adam_step(
            gf(
                "--lr",
                if gemma4 {
                    1e-4
                } else if prime_arch {
                    3e-4
                } else {
                    3e-3
                },
            ),
            step as i32,
        );
        if cml_enabled && matches!(arm.as_str(), "g6" | "g8") && !in_warmup {
            m.glide_condemned(theta_dead, g6_k_evict, check_every.max(1));
        }
        if cml_enabled {
            ctrl.update(raw_pen, (l / objective_tokens as f32).max(1e-6));
        }
        run_l += (l / objective_tokens as f32) as f64;
        run_n += 1;

        // One flushed record per optimizer update.  The compact global corpus starts
        // resolve through the immutable span table to document IDs and local offsets;
        // per-sample loss keeps batch>1 attribution honest.  This is deliberately
        // separate from the lower-frequency aggregate/validation report below.
        let sample_text = step_samples
            .iter()
            .map(|(start, loss)| format!("{start}:{loss:.4}"))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "UPDATE\t{}\t{:.4}\t{:.3}\t{}",
            step,
            l / objective_tokens as f32,
            t0.elapsed().as_secs_f32(),
            sample_text
        );
        write_live_metric(
            &mut metrics,
            format_args!(
                "{{\"kind\":\"update\",\"step\":{},\"task_loss\":{:.8},\"wall_s\":{:.6},\"objectives\":{}}}",
                step,
                l / objective_tokens as f32,
                t0.elapsed().as_secs_f32(),
                gradient_examples,
            ),
        );
        {
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
        }

        // ---- control plane: serviced once per step, zero-cost when idle.
        if let Some(c) = ctl.as_ref() {
            let wall = t0.elapsed().as_secs_f32();
            c.poll(|cmd| match cmd {
                crate::ctl::Cmd::Snapshot => {
                    // Deterministic val (same fixed windows as periodic logging).
                    let mut v = 0.0f32;
                    for (vt, vg) in &val_windows {
                        v += m.mean_objective_loss(vt, vg);
                    }
                    let v = if val_windows.is_empty() {
                        f32::NAN
                    } else {
                        v / val_windows.len() as f32
                    };
                    let (nz, tot) = m.density();
                    let block =
                        format!(
                        "SNAP step={} wall={:.1} task_last={:.4} val={:.4} density={:.5} live={} \
                         lambda={:.3e} ratio_set={:.3e} nursery={} young={} tenured={} alloc={} \
                         delete_n={}\n",
                        step, wall, (l / objective_tokens as f32) as f64,
                        v, nz as f32 / tot as f32, nz,
                        ctrl.lambda(), installed_ratio_set,
                        last_stats.nursery_after, last_stats.young_after,
                        last_stats.tenured_after, last_stats.allocated,
                        last_stats.deleted_nursery);
                    use std::io::Write as _;
                    match std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(format!("{log_stem}.snap"))
                        .and_then(|mut file| file.write_all(block.as_bytes()))
                    {
                        Ok(()) => format!("OK snap step={step} val={v:.4}\n"),
                        Err(error) => format!("ERR snap {error}\n"),
                    }
                }
                crate::ctl::Cmd::FlushTrace => match trace.flush() {
                    Ok(n) => format!("OK trace n={n}\n"),
                    Err(error) => format!("ERR trace {error}\n"),
                },
                crate::ctl::Cmd::Quit => {
                    quit_requested = true;
                    format!("OK quit-after step={step}\n")
                }
            });
        }
        if quit_requested {
            trace
                .flush()
                .expect("flush dataset trace before graceful quit");
            println!("# ctl: graceful quit at step {step}");
            break;
        }

        if cml_enabled
            && check_every > 0
            && step > warmup_steps
            && (step - warmup_steps) % check_every == 0
        {
            // Directive spec:
            //   1) run generational collection + regrowth,
            //   2) compute cur_density from POST-EVENT counts,
            //   3) compute next ratio_set from that post-event density,
            //   4) INSTALL that exact ratio_set and log the installed value.
            if arm == "g8" {
                // Electrical sampling has a derived substream. Optional resistance-sketch
                // dimensions must not perturb the collector/training RNG when their quota
                // admits no coordinates; otherwise sampler ablations are confounded.
                let electrical_seed = electrical_root_seed ^ (step as u64).rotate_left(29);
                let mut electrical_rng = crate::sampling::Rng::new(electrical_seed);
                match m.install_g8_path_admissions(g8_tile, g8_paths,
                    g8_resistance_dims, g8_leverage_tiles, g8_bridge_tiles, g8_quiet_tiles,
                    g8_conductance_span,
                    &g8_solver, g8_ac_k, &mut electrical_rng) {
                    Ok(s) => println!("G8 step={} solver={} ac_k={} nodes={} edges={} paths={} path_tiles={} leverage_candidates={} bridge_candidates={} bridge_tiles={} leverage_tiles={} quiet_candidates={} quiet_cross_candidates={} quiet_tiles={} quiet_cross_tiles={} quiet_cross_candidate_mean_dphi={:.3e} quiet_cross_selected_mean_dphi={:.3e} quiet_cross_candidate_geomean_dphi={:.3e} quiet_cross_selected_geomean_dphi={:.3e} quiet_dphi_floor={:.3e} clipped_edges={} factor_ms={:.1} factor_steps={} cg_it={} sketch_it={} relres={:.3e} reverse={:.3e}",
                        step, g8_solver, g8_ac_k, s.nodes, s.edges, s.paths, s.selected_projection_tiles,
                        s.leverage_candidate_tiles,
                        s.bridge_candidate_tiles, s.selected_bridge_tiles,
                        s.selected_leverage_tiles, s.quiet_candidate_tiles,
                        s.quiet_cross_candidate_tiles, s.selected_quiet_tiles,
                        s.selected_quiet_cross_tiles, s.quiet_cross_candidate_mean_dphi,
                        s.selected_quiet_cross_mean_dphi, s.quiet_cross_candidate_geomean_dphi,
                        s.selected_quiet_cross_geomean_dphi, s.quiet_dphi_resolution_floor,
                        s.clipped_conductance_edges,
                        s.factor_milliseconds, s.factor_steps,
                        s.solve_iterations, s.sketch_solve_iterations,
                        s.relative_residual, s.reverse_current_fraction),
                    Err(e) => println!("G8 step={} ERROR={}", step, e),
                }
            }
            let stats = if matches!(arm.as_str(), "g6" | "g8") {
                m.cml_collect_generational_g3(
                    theta_dead,
                    keep_eps,
                    q_nursery,
                    q_young,
                    q_tenured,
                    4u16,
                    young_demote_after,
                    tenured_demote_after,
                    cap_del_frac,
                    cap_demy_frac,
                    cap_demt_frac,
                    g6_evac,
                    guided,
                    &mut rng,
                )
            } else if arm == "g5" {
                m.cml_collect_generational_g3(
                    theta_dead,
                    keep_eps,
                    q_nursery,
                    q_young,
                    q_tenured,
                    4u16,
                    young_demote_after,
                    tenured_demote_after,
                    cap_del_frac,
                    cap_demy_frac,
                    cap_demt_frac,
                    g5_reap,
                    guided,
                    &mut rng,
                )
            } else if arm == "g4" {
                m.cml_collect_generational_g3(
                    theta_dead,
                    keep_eps,
                    q_nursery,
                    q_young,
                    q_tenured,
                    4u16,
                    young_demote_after,
                    tenured_demote_after,
                    cap_del_frac,
                    cap_demy_frac,
                    cap_demt_frac,
                    g4_deficit,
                    guided,
                    &mut rng,
                )
            } else if arm == "g3" {
                m.cml_collect_generational_g3(
                    theta_dead,
                    keep_eps,
                    q_nursery,
                    q_young,
                    q_tenured,
                    4u16,
                    young_demote_after,
                    tenured_demote_after,
                    cap_del_frac,
                    cap_demy_frac,
                    cap_demt_frac,
                    g3_elastic,
                    guided,
                    &mut rng,
                )
            } else if arm == "g2" {
                // persistence: Nursery delete after 4, Young demote after 8, Tenured demote after 16
                m.cml_collect_generational_g2(
                    theta_dead,
                    keep_eps,
                    q_nursery,
                    q_young,
                    q_tenured,
                    4u16,
                    young_demote_after,
                    tenured_demote_after,
                    cap_del_frac,
                    cap_demy_frac,
                    cap_demt_frac,
                    regrow_fraction,
                    guided,
                    &mut rng,
                )
            } else {
                m.cml_collect_generational(
                    theta_dead,
                    cold_v,
                    nursery_promote_after,
                    young_promote_after,
                    young_demote_after,
                    tenured_demote_after,
                    regrow_fraction,
                    guided,
                    &mut rng,
                )
            };
            last_stats = stats;
            cur_density = stats.live_after as f32 / stats.ambient as f32;
            installed_ratio_set = base_ratio
                * (cur_density / target_density)
                    .clamp(0.25, 4.0)
                    .powf(density_exp);
            ctrl.set_target_ratio(installed_ratio_set);
            ctrl.reset_observation_ema();

            // Structural event line — prefixed for parsers.
            println!(
                "GC step={} live={} density={:.4} nursery={} young={} tenured={} \
                      alloc={} delete_n={} reap={} cond={} pardon={} n2y={} y2t={} y2n={} t2y={}",
                step,
                stats.live_after,
                cur_density,
                stats.nursery_after,
                stats.young_after,
                stats.tenured_after,
                stats.allocated,
                stats.deleted_nursery,
                stats.reaped,
                stats.condemned_marked,
                stats.pardoned,
                stats.promoted_nursery_to_young,
                stats.promoted_young_to_tenured,
                stats.demoted_young_to_nursery,
                stats.demoted_tenured_to_young
            );

            // Gate telemetry — instrument-before-tune. Shows WHICH retirement gate is
            // stuck: mag_cold (|w|<theta), contrib_cold (√v̂<cold_v), both (the AND that
            // nursery deletion needs). Per generation N/Y/T. maxcold* = highest cold_checks
            // bucket that any coord of that generation reached this collection (persistence).
            let g = &stats;
            let maxcold = |gen: usize| -> usize {
                (0..crate::sparse::COLD_BUCKETS)
                    .rev()
                    .find(|&b| g.cold_hist[gen][b] > 0)
                    .unwrap_or(0)
            };
            println!(
                "GATE step={} \
                      magcold_NYT={},{},{} contribcold_NYT={},{},{} both_NYT={},{},{} \
                      maxcold_NYT={},{},{} \
                      elig_delN={} elig_demY={} elig_promY={} elig_demT={}",
                step,
                g.gate_mag_cold[0],
                g.gate_mag_cold[1],
                g.gate_mag_cold[2],
                g.gate_contrib_cold[0],
                g.gate_contrib_cold[1],
                g.gate_contrib_cold[2],
                g.gate_both_cold[0],
                g.gate_both_cold[1],
                g.gate_both_cold[2],
                maxcold(0),
                maxcold(1),
                maxcold(2),
                g.eligible_delete_nursery,
                g.eligible_demote_young,
                g.eligible_promote_young,
                g.eligible_demote_tenured
            );

            if matches!(arm.as_str(), "g2" | "g3" | "g4" | "g5" | "g6" | "g8") {
                // keep-score quantiles by generation (mean across matrices), and the
                // eligible-vs-retired-under-cap audit (plots #4 and #6).
                let nm = g.n_matrices.max(1) as f32;
                let q = |gen: usize| -> [f32; 5] {
                    let r = g.keepq_by_gen[gen];
                    [r[0] / nm, r[1] / nm, r[2] / nm, r[3] / nm, r[4] / nm]
                };
                let (qn, qy, qt) = (q(0), q(1), q(2));
                println!(
                    "KEEPQ step={} \
                          N_p01p05p10medp90={:.3e},{:.3e},{:.3e},{:.3e},{:.3e} \
                          Y_p01p05p10medp90={:.3e},{:.3e},{:.3e},{:.3e},{:.3e} \
                          T_p01p05p10medp90={:.3e},{:.3e},{:.3e},{:.3e},{:.3e}",
                    step,
                    qn[0],
                    qn[1],
                    qn[2],
                    qn[3],
                    qn[4],
                    qy[0],
                    qy[1],
                    qy[2],
                    qy[3],
                    qy[4],
                    qt[0],
                    qt[1],
                    qt[2],
                    qt[3],
                    qt[4]
                );
                println!(
                    "CAP step={} eligN={} retN={} eligY={} retY={} eligT={} retT={}",
                    step,
                    g.eligible_delete_nursery,
                    g.deleted_nursery,
                    g.eligible_demote_young,
                    g.demoted_young_to_nursery,
                    g.eligible_demote_tenured,
                    g.demoted_tenured_to_young
                );
            }
            if matches!(arm.as_str(), "g3" | "g4" | "g5" | "g6" | "g8") {
                // elastic flow telemetry: density error, pressure, scales, admission budget.
                let nm = g.n_matrices.max(1) as f64;
                let retired = g.deleted_nursery;
                let net_delta = g.allocated as i64 - retired as i64;
                println!(
                    "FLOW step={} density_err={:.4} pressure={:.4} adm_scale={:.4} \
                          ret_scale={:.4} eligible_retire={} actual_retire={} \
                          requested_alloc={} actual_alloc={} net_delta={}",
                    step,
                    g.density_err / nm,
                    g.pressure / nm,
                    g.adm_scale / nm,
                    g.ret_scale / nm,
                    g.eligible_delete_nursery,
                    retired,
                    g.requested_alloc,
                    g.allocated,
                    net_delta
                );
            }
        }

        let periodic_report_due = step % report_every == 0;
        let periodic_val_due = !val_windows.is_empty() && step % val_every == 0;
        let report_due = periodic_report_due || step == steps;
        let val_due = periodic_val_due || (!val_windows.is_empty() && step == steps);
        if report_due || val_due {
            // deterministic val: fixed 8 windows, no per-step RNG draw
            let mut vl = 0.0f64;
            if val_due {
                for (vk, vg) in val_windows.iter() {
                    vl += m.mean_objective_loss(vk, vg) as f64;
                }
            }
            vl = if !val_due {
                f64::NAN
            } else {
                vl / val_windows.len() as f64
            };
            let val_cell = if val_due {
                format!("{vl:.4}")
            } else {
                "NA".to_owned()
            };
            // generation fractions from last collection (or zeros if no collection yet)
            let live = last_stats.live_after.max(1) as f32;
            let (nf, yf, tf) = (
                100.0 * last_stats.nursery_after as f32 / live,
                100.0 * last_stats.young_after as f32 / live,
                100.0 * last_stats.tenured_after as f32 / live,
            );
            if val_due {
                write_live_metric(
                    &mut metrics,
                    format_args!(
                        "{{\"kind\":\"report\",\"step\":{},\"task_loss\":{:.8},\"val_loss\":{:.8},\"density_pct\":{:.6},\"wall_s\":{:.6}}}",
                        step,
                        run_l / run_n.max(1) as f64,
                        vl,
                        100.0 * cur_density,
                        t0.elapsed().as_secs_f32(),
                    ),
                );
            } else {
                write_live_metric(
                    &mut metrics,
                    format_args!(
                        "{{\"kind\":\"report\",\"step\":{},\"task_loss\":{:.8},\"val_loss\":null,\"density_pct\":{:.6},\"wall_s\":{:.6}}}",
                        step,
                        run_l / run_n.max(1) as f64,
                        100.0 * cur_density,
                        t0.elapsed().as_secs_f32(),
                    ),
                );
            }
            println!(
                "{}\t{:.4}\t{}\t{:.2}\t{:.2e}\t{:.2e}\t{:.1}\t{:.1}\t{:.1}\t{:.1}",
                step,
                run_l / run_n.max(1) as f64,
                val_cell,
                100.0 * cur_density,
                ctrl.lambda(),
                installed_ratio_set,
                nf,
                yf,
                tf,
                t0.elapsed().as_secs_f32()
            );
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            // A final-only observation must not alter resumable continuation state.
            // Periodic reports/validation retain their established window boundary.
            if periodic_report_due || periodic_val_due {
                run_l = 0.0;
                run_n = 0;
            }
        }

        if ckpt_every > 0 && step % ckpt_every == 0 {
            trace
                .flush()
                .expect("flush dataset trace before checkpoint");
            let tmp = format!("{ckpt_path}.tmp");
            {
                let mut wtr = std::io::BufWriter::new(std::fs::File::create(&tmp).unwrap());
                m.save_ckpt(&mut wtr);
                use crate::ckpt::{write_string, wsc, LOOP_STATE_MAGIC};
                wsc(&mut wtr, LOOP_STATE_MAGIC);
                write_string(&mut wtr, env!("CODE_VERSION"));
                write_string(&mut wtr, env!("GIT_COMMIT"));
                write_string(&mut wtr, env!("SOURCE_SHA3_256"));
                wsc(&mut wtr, step as u64);
                wsc(&mut wtr, pos.state());
                wsc(&mut wtr, rng.state());
                let sampler_state = train_sampler.checkpoint_state();
                wsc(&mut wtr, sampler_state.0);
                wsc(&mut wtr, sampler_state.1);
                let cs = ctrl.ckpt_state();
                for x in [cs.0, cs.1, cs.2, cs.3, installed_ratio_set] {
                    wsc(&mut wtr, x.to_bits() as u64);
                }
                wsc(&mut wtr, run_l.to_bits());
                wsc(&mut wtr, run_n as u64);
                let sp = rng.spare_state();
                wsc(&mut wtr, sp.0);
                wsc(&mut wtr, sp.1 as u64);
            }
            // rotate: keep one previous generation so a recycle mid-write or a corrupt
            // latest never loses everything.
            let _ = std::fs::rename(&ckpt_path, format!("{ckpt_path}.prev"));
            std::fs::rename(&tmp, &ckpt_path).unwrap();
            std::fs::write(format!("{ckpt_path}.meta"), format!(
                "step={}\ncode={}\ngit_commit={}\nsource_sha3_256={}\narm={}\ncml={}\nseed={}\ninit_seed={}\ndata_seed={}\ndynamics_seed={}\nelectrical_seed={}\nsample_stride={} sample_overlap={} sample_temporal_lists={}\nd_model={} n_layer={} n_head={} n_kv_head={} d_head={} d_ff={} seq_len={} live={} structured={} attention_impl={:?} attention_kernel={} prime_chunk_cycle={:?} sequence_kernel={:?}\n\
                 corpus_digest={}\nwall_s={:.1}\n",
                step, env!("CODE_VERSION"), env!("GIT_COMMIT"), env!("SOURCE_SHA3_256"),
                arm, cml_enabled, seed, init_seed, data_seed, dynamics_seed,
                electrical_root_seed, sample_stride, sample_overlap, temporal_lists,
                m.cfg.d_model, m.cfg.n_layer,
                m.cfg.n_head, m.cfg.n_kv_head, m.cfg.d_head, m.cfg.d_ff, m.cfg.seq_len,
                m.cfg.live, m.cfg.structured,
                m.cfg.attention_impl,
                prime_kernel_name(&m.cfg, m.prime_static_enabled),
                m.cfg.prime_chunk_cycle,
                m.cfg.sequence_kernel,
                corpus_digest,
                t0.elapsed().as_secs_f32()))
                .expect("write checkpoint metadata");
        }
    }
    let (nz, tot) = m.density();
    trace.flush().expect("flush final dataset trace");
    println!(
        "# FINAL density {:.5}% ({} / {})  target {:.5}%  lambda {:.2e}",
        100.0 * nz as f32 / tot as f32,
        nz,
        tot,
        100.0 * target_density,
        ctrl.lambda()
    );
    m.perf_report();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rolling_prime_cfg(seq_len: usize) -> Cfg {
        Cfg {
            d_model: 16,
            n_layer: 2,
            n_head: 2,
            n_kv_head: 2,
            d_head: 8,
            d_ff: 32,
            seq_len,
            vocab: 256,
            live: 4_608,
            rank: 0,
            structured: false,
            rope_theta: 10_000.0,
            gemma4: false,
            perf_events: false,
            attention_impl: AttentionImpl::PrimeChunksRolling,
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        }
    }

    #[test]
    fn causal_prime_chunks_match_materialized_inside_one_chunk() {
        let mut causal_cfg = rolling_prime_cfg(9);
        causal_cfg.attention_impl = AttentionImpl::PrimeChunksCausal;
        let mut materialized_cfg = causal_cfg;
        materialized_cfg.attention_impl = AttentionImpl::Materialized;
        let mut causal_rng = Rng::new(0xca05_a2);
        let mut materialized_rng = Rng::new(0xca05_a2);
        let mut causal = Model::new(causal_cfg, 0xca05_a2, 16, &mut causal_rng);
        let mut materialized = Model::new(materialized_cfg, 0xca05_a2, 16, &mut materialized_rng);
        let tokens = [1usize, 2, 3, 4, 5, 6, 7, 8, 9];
        let targets = [2usize, 3, 4, 5, 6, 7, 8, 9, 10];
        causal.zero_grad();
        materialized.zero_grad();
        let causal_loss = causal.loss_and_grad(&tokens, &targets, true);
        let materialized_loss = materialized.loss_and_grad(&tokens, &targets, true);
        assert!(
            (causal_loss - materialized_loss).abs() < 2.0e-5,
            "causal prime={causal_loss} materialized={materialized_loss}"
        );
        for (index, (&actual, &expected)) in
            causal.emb_g.iter().zip(&materialized.emb_g).enumerate()
        {
            let tolerance = 3.0e-5 * (1.0 + actual.abs().max(expected.abs()));
            assert!(
                (actual - expected).abs() <= tolerance,
                "embedding gradient {index}: causal={actual} materialized={expected}"
            );
        }
    }

    #[test]
    fn causal_static_kernel_matches_scalar_oracle_at_1k_across_all_prime_boundaries() {
        let mut cfg = rolling_prime_cfg(1024);
        cfg.n_layer = 15;
        cfg.attention_impl = AttentionImpl::PrimeChunksCausal;
        let mut static_rng = Rng::new(0xca05_b0);
        let mut oracle_rng = Rng::new(0xca05_b0);
        let mut static_model = Model::new(cfg, 0xca05_b0, 16, &mut static_rng);
        let mut oracle_model = Model::new(cfg, 0xca05_b0, 16, &mut oracle_rng);
        oracle_model.prime_static_enabled = false;
        let tokens: Vec<_> = (0..1024).map(|token| (token * 17 + 3) % 256).collect();
        let targets: Vec<_> = (0..1024).map(|token| (token * 19 + 5) % 256).collect();
        static_model.zero_grad();
        oracle_model.zero_grad();
        let static_loss = static_model.loss_and_grad(&tokens, &targets, true);
        let oracle_loss = oracle_model.loss_and_grad(&tokens, &targets, true);
        assert!(
            (static_loss - oracle_loss).abs() < 2.0e-5,
            "static={static_loss} scalar={oracle_loss}"
        );
        for (index, (&actual, &expected)) in static_model
            .emb_g
            .iter()
            .zip(&oracle_model.emb_g)
            .enumerate()
        {
            let tolerance = 3.0e-5 * (1.0 + actual.abs().max(expected.abs()));
            assert!(
                (actual - expected).abs() <= tolerance,
                "embedding gradient {index}: static={actual} scalar={expected}"
            );
        }
    }

    #[test]
    fn causal_optimizer_counts_and_averages_every_token_objective() {
        let mut cfg = rolling_prime_cfg(31);
        cfg.attention_impl = AttentionImpl::PrimeChunksCausal;
        assert_eq!(cfg.attention_impl.optimizer_objectives_per_window(31), 31);
        let mut rng = Rng::new(0xca05_0b1e);
        let mut model = Model::new(cfg, 0xca05_0b1e, 16, &mut rng);
        let tokens: Vec<_> = (0..31).map(|token| (token * 13 + 1) % 256).collect();
        let targets: Vec<_> = (0..31).map(|token| (token * 17 + 2) % 256).collect();
        model.zero_grad();
        model.loss_and_grad(&tokens, &targets, true);
        let summed_embedding_gradient = model.emb_g.clone();
        model.mb_finalize_grad_only(31.0);
        for (index, (&mean, &sum)) in model
            .emb_g
            .iter()
            .zip(&summed_embedding_gradient)
            .enumerate()
        {
            let expected = sum / 31.0;
            let tolerance = 2.0e-6 * (1.0 + expected.abs());
            assert!(
                (mean - expected).abs() <= tolerance,
                "embedding gradient {index}: mean={mean} expected={expected}"
            );
        }
    }

    #[test]
    fn rolling_sampler_overlaps_without_crossing_document_boundary() {
        let spans = CorpusSpans::from_ranges([(10, 35), (50, 75)], 9, 100).unwrap();
        let mut sampler = TrainingSampler::new(4, 9);
        sampler.cursor = Some((0, 10));
        let mut rng = Rng::new(0x5011);
        let starts: Vec<usize> = (0..4)
            .map(|_| sampler.sample_start(&spans, &mut rng, 9))
            .collect();
        assert_eq!(starts, [10, 14, 18, 22]);
        assert_eq!(9 - (starts[1] - starts[0]), 5);
        assert_eq!(
            sampler.cursor, None,
            "the next stride would cross the first span"
        );
        let next_book = sampler.sample_start(&spans, &mut rng, 9);
        assert!(
            next_book == 10 || next_book == 50,
            "a boundary must restart at a uniformly selected document start"
        );

        for _ in 0..100 {
            let start = sampler.sample_start(&spans, &mut rng, 9);
            assert!(
                spans
                    .spans
                    .iter()
                    .any(|&(lo, hi)| lo <= start && start + 9 < hi),
                "window at {start} crossed a document boundary"
            );
        }
    }

    #[test]
    fn temporal_span_index_merges_only_adjacent_same_list_and_split() {
        let path = std::env::temp_dir().join(format!(
            "nightroad-temporal-spans-{}.tsv",
            std::process::id(),
        ));
        std::fs::write(&path,
            "# nightroad-corpus-spans-v2 split\tbody_start\tbody_end\tdocument_id\tsequence_group\n\
             train\t10\t20\ta\tlist-a\n\
             train\t30\t40\tb\tlist-a\n\
             val\t50\t60\tc\tlist-a\n\
             train\t60\t70\td\tlist-a\n\
             train\t80\t90\te\tlist-b\n",
        ).unwrap();
        let temporal =
            CorpusSpans::from_tsv(path.to_str().unwrap(), "train", 5, 100, true).unwrap();
        let messages =
            CorpusSpans::from_tsv(path.to_str().unwrap(), "train", 5, 100, false).unwrap();
        let _ = std::fs::remove_file(path);
        assert_eq!(temporal.spans, [(10, 40), (60, 70), (80, 90)]);
        assert_eq!(messages.spans, [(10, 20), (30, 40), (60, 70), (80, 90)]);
    }

    #[test]
    fn rolling_sampler_replays_and_restores_its_cursor() {
        let spans = CorpusSpans::from_ranges([(0, 41), (60, 101)], 9, 120).unwrap();
        let mut a = TrainingSampler::new(4, 9);
        let mut b = TrainingSampler::new(4, 9);
        let mut rng_a = Rng::new(0xA11CE);
        let mut rng_b = Rng::new(0xA11CE);
        let starts_a: Vec<usize> = (0..40)
            .map(|_| a.sample_start(&spans, &mut rng_a, 9))
            .collect();
        let starts_b: Vec<usize> = (0..40)
            .map(|_| b.sample_start(&spans, &mut rng_b, 9))
            .collect();
        assert_eq!(starts_a, starts_b);

        let state = a.checkpoint_state();
        let mut restored = TrainingSampler::new(4, 9);
        restored.restore_checkpoint_state(state.0, state.1);
        assert_eq!(restored.cursor, a.cursor);
    }

    #[test]
    fn grouped_query_hand_adjoint_matches_finite_difference() {
        let cfg = Cfg {
            d_model: 32,
            n_layer: 1,
            n_head: 4,
            n_kv_head: 2,
            d_head: 8,
            d_ff: 64,
            seq_len: 4,
            vocab: 256,
            live: 9_216,
            rank: 0,
            structured: false,
            rope_theta: 10_000.0,
            gemma4: false,
            perf_events: false,
            attention_impl: AttentionImpl::Materialized,
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        };
        for attention_impl in [AttentionImpl::Materialized, AttentionImpl::Online] {
            let mut cfg = cfg;
            cfg.attention_impl = attention_impl;
            let mut rng = Rng::new(11);
            let mut model = Model::new(cfg, 11, 16, &mut rng);
            let tokens = [1usize, 2, 3, 4];
            let targets = [2usize, 3, 4, 5];
            model.zero_grad();
            model.loss_and_grad(&tokens, &targets, true);
            let eps = 1.0e-2f32;
            for &index in &[32usize, 65, 99, 160] {
                let analytic = model.emb_grad(index);
                let saved = *model.emb_at(index);
                *model.emb_at(index) = saved + eps;
                let plus = model.loss_and_grad(&tokens, &targets, false);
                *model.emb_at(index) = saved - eps;
                let minus = model.loss_and_grad(&tokens, &targets, false);
                *model.emb_at(index) = saved;
                let numeric = (plus - minus) / (2.0 * eps);
                let relative =
                    (analytic - numeric).abs() / (analytic.abs() + numeric.abs() + 1.0e-6);
                assert!(relative < 2.0e-2,
                        "{attention_impl:?} embedding {index}: analytic={analytic} numeric={numeric} relative={relative}");
            }
        }
    }

    #[test]
    fn online_attention_matches_materialized_loss_and_embedding_adjoint() {
        let base = Cfg {
            d_model: 32,
            n_layer: 2,
            n_head: 4,
            n_kv_head: 2,
            d_head: 8,
            d_ff: 64,
            seq_len: 7,
            vocab: 256,
            live: 18_000,
            rank: 0,
            structured: false,
            rope_theta: 10_000.0,
            gemma4: false,
            perf_events: false,
            attention_impl: AttentionImpl::Materialized,
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        };
        let mut online = base;
        online.attention_impl = AttentionImpl::Online;
        let mut materialized_rng = Rng::new(0x0A11CE);
        let mut online_rng = Rng::new(0x0A11CE);
        let mut materialized_model = Model::new(base, 0x0A11CE, 16, &mut materialized_rng);
        let mut online_model = Model::new(online, 0x0A11CE, 16, &mut online_rng);
        let tokens = [1usize, 2, 3, 5, 8, 13, 21];
        let targets = [2usize, 3, 5, 8, 13, 21, 34];
        materialized_model.zero_grad();
        online_model.zero_grad();
        let materialized_loss = materialized_model.loss_and_grad(&tokens, &targets, true);
        let online_loss = online_model.loss_and_grad(&tokens, &targets, true);
        assert!(
            (materialized_loss - online_loss).abs() <= 2.0e-5,
            "materialized={materialized_loss} online={online_loss}"
        );
        for (index, (&a, &b)) in materialized_model
            .emb_g
            .iter()
            .zip(&online_model.emb_g)
            .enumerate()
        {
            let tolerance = 2.0e-5 * (1.0 + a.abs().max(b.abs()));
            assert!(
                (a - b).abs() <= tolerance,
                "embedding grad {index}: materialized={a} online={b} tolerance={tolerance}"
            );
        }
    }

    #[test]
    fn expander_final_next_byte_adjoint_matches_finite_difference() {
        let cfg = Cfg {
            d_model: 32,
            n_layer: 1,
            n_head: 4,
            n_kv_head: 2,
            d_head: 8,
            d_ff: 64,
            seq_len: 5,
            vocab: 256,
            live: 9_216,
            rank: 0,
            structured: false,
            rope_theta: 10_000.0,
            gemma4: false,
            perf_events: false,
            attention_impl: AttentionImpl::Expander {
                degree: 3,
                local_radius: 0,
                switches_per_edge: 4,
            },
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        };
        let mut rng = Rng::new(0xe8a_d3e2);
        let mut model = Model::new(cfg, 0xe8a_d3e2, 16, &mut rng);
        let tokens = [1usize, 2, 3, 4, 5];
        let targets = [91usize, 92, 93, 94, 6];
        model.zero_grad();
        model.loss_and_grad(&tokens, &targets, true);
        let eps = 1.0e-2f32;
        for &index in &[32usize, 65, 99, 160] {
            let analytic = model.emb_grad(index);
            let saved = *model.emb_at(index);
            *model.emb_at(index) = saved + eps;
            let plus = model.loss_and_grad(&tokens, &targets, false);
            *model.emb_at(index) = saved - eps;
            let minus = model.loss_and_grad(&tokens, &targets, false);
            *model.emb_at(index) = saved;
            let numeric = (plus - minus) / (2.0 * eps);
            let relative = (analytic - numeric).abs() / (analytic.abs() + numeric.abs() + 1.0e-6);
            assert!(
                relative < 2.0e-2,
                "embedding {index}: analytic={analytic} numeric={numeric} relative={relative}"
            );
        }
    }

    #[test]
    fn prime_chunks_adjoint_matches_finite_difference() {
        let cfg = Cfg {
            d_model: 128,
            n_layer: 5,
            n_head: 4,
            n_kv_head: 4,
            d_head: 32,
            d_ff: 256,
            seq_len: 17,
            vocab: 256,
            live: 90_000,
            rank: 0,
            structured: false,
            rope_theta: 10_000.0,
            gemma4: false,
            perf_events: false,
            attention_impl: AttentionImpl::PrimeChunksRolling,
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        };
        let mut rng = Rng::new(0x71c7_c1e);
        let mut model = Model::new(cfg, 0x71c7_c1e, 16, &mut rng);
        let tokens = [
            1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        ];
        let targets = [
            91usize, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 18,
        ];
        model.zero_grad();
        let loss = model.loss_and_grad(&tokens, &targets, true);
        assert!(loss.is_finite(), "training loss must be finite");
        assert!(
            model.emb_g.iter().all(|gradient| gradient.is_finite()),
            "every embedding gradient must be finite"
        );
        assert!(
            model.emb_g.iter().any(|gradient| *gradient != 0.0),
            "embedding gradient must carry training signal"
        );
        for (layer, block) in model.blocks.iter().enumerate() {
            for (name, projection) in [
                ("q", &block.wq),
                ("k", &block.wk),
                ("v", block.wv.as_ref().expect("separate V projection")),
                ("o", &block.wo),
            ] {
                let gradient = projection.s.grad_ref();
                assert!(
                    gradient.iter().all(|value| value.is_finite()),
                    "layer {layer} W{name} gradients must be finite"
                );
                assert!(
                    gradient.iter().any(|value| *value != 0.0),
                    "layer {layer} W{name} must receive training signal"
                );
            }
        }

        // f32 central differences become cancellation-dominated for these ~1e-4
        // derivatives. A 2e-2 step is empirically stable while remaining tiny
        // relative to the normalized residual stream.
        let eps = 2.0e-2f32;
        for &index in &[32usize, 65, 99, 160, 513, 1027] {
            let analytic = model.emb_grad(index);
            let saved = *model.emb_at(index);
            *model.emb_at(index) = saved + eps;
            let plus = model.loss_and_grad(&tokens, &targets, false);
            *model.emb_at(index) = saved - eps;
            let minus = model.loss_and_grad(&tokens, &targets, false);
            *model.emb_at(index) = saved;
            let numeric = (plus - minus) / (2.0 * eps);
            let absolute = (analytic - numeric).abs();
            let relative = absolute / (analytic.abs() + numeric.abs() + 1.0e-6);
            assert!(
                absolute < 2.0e-5 || relative < 2.0e-2,
                "embedding {index}: analytic={analytic} numeric={numeric} absolute={absolute} relative={relative}"
            );
        }
    }

    #[test]
    fn prime_chunks_objective_trains_only_the_withheld_final_byte() {
        let cfg = Cfg {
            d_model: 16,
            n_layer: 2,
            n_head: 2,
            n_kv_head: 2,
            d_head: 8,
            d_ff: 32,
            seq_len: 11,
            vocab: 256,
            live: 4_608,
            rank: 0,
            structured: false,
            rope_theta: 10_000.0,
            gemma4: false,
            perf_events: false,
            attention_impl: AttentionImpl::PrimeChunksRolling,
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        };
        let mut rng = Rng::new(0x71c7);
        let mut model = Model::new(cfg, 0x71c7, 16, &mut rng);
        let tokens = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let a = model.loss_and_grad(
            &tokens,
            &[12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
            false,
        );
        let b = model.loss_and_grad(
            &tokens,
            &[90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 22],
            false,
        );
        let c = model.loss_and_grad(
            &tokens,
            &[12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23],
            false,
        );
        assert_eq!(
            a, b,
            "known-context shifted targets must not enter the objective"
        );
        assert_ne!(a, c, "the unseen final target must enter the objective");
    }

    #[test]
    fn rolling_prime_prefixes_match_explicit_reveal_order_and_capacity_is_inert() {
        let tokens = [3usize, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
        let targets = [1usize, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8];
        let seed = 0xA11C_E5EED;

        let mut rolling_rng = Rng::new(seed);
        let mut explicit_rng = Rng::new(seed);
        let mut rolling = Model::new(rolling_prime_cfg(11), seed, 16, &mut rolling_rng);
        let mut explicit = Model::new(rolling_prime_cfg(17), seed, 16, &mut explicit_rng);

        let actual = rolling.mean_objective_loss(&tokens, &targets);
        let expected = (1..=tokens.len())
            .map(|end| explicit.loss_and_grad(&tokens[..end], &targets[..end], false))
            .sum::<f32>()
            / tokens.len() as f32;
        assert_eq!(
            actual, expected,
            "configured unused capacity must not alter literal prefix rollout"
        );
    }

    #[test]
    fn rolling_prime_update_averages_every_prefix_gradient() {
        let tokens = [2usize, 7, 1, 8, 2, 8, 1];
        let targets = [7usize, 1, 8, 2, 8, 1, 8];
        let seed = 0xBADC_0FFE;
        let mut tracked_rng = Rng::new(seed);
        let mut plain_rng = Rng::new(seed);
        let mut tracked = Model::new(rolling_prime_cfg(7), seed, 16, &mut tracked_rng);
        let mut plain = Model::new(rolling_prime_cfg(7), seed, 16, &mut plain_rng);

        tracked.zero_grad();
        plain.zero_grad();
        let tracked_loss = tracked.rolling_prefix_loss_and_grad(&tokens, &targets, true, true);
        let plain_loss = plain.rolling_prefix_loss_and_grad(&tokens, &targets, true, false);
        tracked.mb_finalize(tokens.len() as f32);
        plain.mb_finalize_grad_only(tokens.len() as f32);

        assert_eq!(tracked_loss, plain_loss);
        assert_eq!(
            tracked.emb_g, plain.emb_g,
            "contribution tracking must not alter the optimizer gradient"
        );
        assert_eq!(
            tracked.blocks[0].wq.s.grad_ref(),
            plain.blocks[0].wq.s.grad_ref(),
            "sparse optimizer gradient must be the mean over prefix predictions"
        );
    }

    #[test]
    fn checkpoint_rejects_attention_identity_mismatch_before_tensor_load() {
        let seed = 0xC0DE_5200;
        let cfg = rolling_prime_cfg(7);
        let mut source_rng = Rng::new(seed);
        let source = Model::new(cfg, seed, 16, &mut source_rng);
        let mut checkpoint = Vec::new();
        source.save_ckpt(&mut checkpoint);

        let mut mismatched_cfg = cfg;
        mismatched_cfg.attention_impl = AttentionImpl::DenseBidirectional;
        let mut target_rng = Rng::new(seed);
        let mut target = Model::new(mismatched_cfg, seed, 16, &mut target_rng);
        let error = target
            .load_ckpt(&mut std::io::Cursor::new(checkpoint))
            .expect_err("different runtime attention semantics must reject resume");
        assert!(
            error.contains("attention_impl"),
            "unexpected checkpoint error: {error}"
        );
    }

    #[test]
    fn expander_objective_ignores_targets_inside_the_known_context() {
        let cfg = Cfg {
            d_model: 16,
            n_layer: 1,
            n_head: 2,
            n_kv_head: 2,
            d_head: 8,
            d_ff: 32,
            seq_len: 5,
            vocab: 256,
            live: 2_304,
            rank: 0,
            structured: false,
            rope_theta: 10_000.0,
            gemma4: false,
            perf_events: false,
            attention_impl: AttentionImpl::Expander {
                degree: 3,
                local_radius: 0,
                switches_per_edge: 2,
            },
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        };
        let mut rng = Rng::new(0xb1d1);
        let mut model = Model::new(cfg, 0xb1d1, 16, &mut rng);
        let tokens = [1usize, 2, 3, 4, 5];
        let a = model.loss_and_grad(&tokens, &[6, 7, 8, 9, 10], false);
        let b = model.loss_and_grad(&tokens, &[90, 91, 92, 93, 10], false);
        let c = model.loss_and_grad(&tokens, &[6, 7, 8, 9, 11], false);
        assert_eq!(a, b, "known-context targets must not enter the objective");
        assert_ne!(a, c, "the unseen final target must enter the objective");
    }

    #[test]
    fn projection_panel_matches_scalar_loss_and_embedding_adjoint_with_low_rank() {
        let panel_cfg = Cfg {
            d_model: 32,
            n_layer: 2,
            n_head: 4,
            n_kv_head: 2,
            d_head: 8,
            d_ff: 64,
            seq_len: 17,
            vocab: 256,
            live: 18_000,
            rank: 3,
            structured: false,
            rope_theta: 10_000.0,
            gemma4: false,
            perf_events: false,
            attention_impl: AttentionImpl::Materialized,
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        };
        let mut scalar_cfg = panel_cfg;
        scalar_cfg.sequence_kernel = SequenceKernel::Scalar;
        let mut panel_rng = Rng::new(0x51ca_1ab1_e);
        let mut scalar_rng = Rng::new(0x51ca_1ab1_e);
        let mut panel = Model::new(panel_cfg, 0x51ca_1ab1_e, 16, &mut panel_rng);
        let mut scalar = Model::new(scalar_cfg, 0x51ca_1ab1_e, 16, &mut scalar_rng);
        let tokens: Vec<usize> = (0..17).map(|index| (index * 31 + 7) % 256).collect();
        let targets: Vec<usize> = (0..17).map(|index| (index * 43 + 11) % 256).collect();
        panel.zero_grad();
        scalar.zero_grad();
        let panel_loss = panel.loss_and_grad(&tokens, &targets, true);
        let scalar_loss = scalar.loss_and_grad(&tokens, &targets, true);
        assert!(
            (panel_loss - scalar_loss).abs() <= 2.0e-4,
            "panel={panel_loss} scalar={scalar_loss}"
        );
        for (index, (&panel_grad, &scalar_grad)) in
            panel.emb_g.iter().zip(&scalar.emb_g).enumerate()
        {
            let tolerance = 2.0e-4 * (1.0 + panel_grad.abs().max(scalar_grad.abs()));
            assert!((panel_grad - scalar_grad).abs() <= tolerance,
                    "embedding grad {index}: panel={panel_grad} scalar={scalar_grad} tolerance={tolerance}");
        }
    }

    fn dummy_gemma_cfg() -> Cfg {
        Cfg {
            d_model: 5_376,
            n_layer: 60,
            n_head: 32,
            n_kv_head: 16,
            d_head: 256,
            d_ff: 21_504,
            seq_len: 8,
            vocab: 256,
            live: 10_000_000,
            rank: 0,
            structured: false,
            rope_theta: 10_000.0,
            gemma4: true,
            perf_events: false,
            attention_impl: AttentionImpl::Materialized,
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        }
    }

    #[test]
    fn gemma4_layer_schedule_and_projection_semantics_match_config() {
        let cfg = dummy_gemma_cfg();
        for layer in 0..60 {
            let s = layer_spec(&cfg, layer);
            if (layer + 1) % 6 == 0 {
                assert_eq!((s.d_head, s.n_kv_head, s.rotary_dim), (512, 4, 128));
                assert!(s.shared_kv_projection && s.window.is_none());
            } else {
                assert_eq!((s.d_head, s.n_kv_head, s.rotary_dim), (256, 16, 256));
                assert!(!s.shared_kv_projection && s.window == Some(1_024));
            }
        }
    }

    #[test]
    fn proportional_rope_rotates_prefix_and_leaves_suffix_exactly_untouched() {
        let spec = layer_spec(&dummy_gemma_cfg(), 5);
        let mut x: Vec<f32> = (0..spec.d_head).map(|i| i as f32 * 0.01 - 1.0).collect();
        let original = x.clone();
        Model::rope(&mut x, 7, spec);
        assert_ne!(&x[..spec.rotary_dim], &original[..spec.rotary_dim]);
        assert_eq!(&x[spec.rotary_dim..], &original[spec.rotary_dim..]);
        Model::rope_bwd(&mut x, 7, spec);
        for (a, b) in x.iter().zip(original) {
            assert!((a - b).abs() < 2.0e-6);
        }
    }

    #[test]
    fn g8_builds_and_samples_complete_model_wide_paths() {
        let cfg = Cfg {
            d_model: 32,
            n_layer: 2,
            n_head: 4,
            n_kv_head: 2,
            d_head: 8,
            d_ff: 64,
            seq_len: 2,
            vocab: 256,
            live: 2_000,
            rank: 0,
            structured: true,
            rope_theta: 10_000.0,
            gemma4: false,
            perf_events: false,
            attention_impl: AttentionImpl::Materialized,
            prime_chunk_cycle: crate::attention_support::PRIME_CHUNK_CYCLE,
            sequence_kernel: SequenceKernel::Panel,
        };
        let mut rng = Rng::new(0x6838);
        let mut model = Model::new(cfg, 0x6838, 16, &mut rng);
        model.zero_grad();
        model.loss_and_grad(&[1, 2], &[2, 3], true);
        model.mb_accum();
        model.mb_finalize(1.0);
        let stats = model
            .install_g8_path_admissions(4, 64, 3, 2, 2, 2, 4.0, "ac2", 2, &mut rng)
            .unwrap();
        assert_eq!(stats.paths, 64);
        assert!(stats.nodes > 5 * ceil_tiles(cfg.d_model, 4));
        assert!(stats.selected_projection_tiles > 0);
        assert!(stats.leverage_candidate_tiles >= stats.selected_leverage_tiles);
        assert!(stats.selected_leverage_tiles > 0);
        assert!(stats.selected_bridge_tiles > 0);
        assert!(stats.selected_bridge_tiles <= cfg.n_layer * 7 * 2);
        assert!(stats.selected_quiet_tiles > 0);
        assert!(stats.selected_quiet_cross_tiles <= stats.selected_quiet_tiles);
        assert!(stats.quiet_cross_candidate_mean_dphi.is_finite());
        assert!(stats.selected_quiet_cross_mean_dphi.is_finite());
        assert!(stats.quiet_cross_candidate_geomean_dphi.is_finite());
        assert!(stats.selected_quiet_cross_geomean_dphi.is_finite());
        assert!(stats.quiet_dphi_resolution_floor.is_finite());
        assert!(stats.quiet_dphi_resolution_floor > 0.0);
        assert!(stats.relative_residual <= 1.0e-6);
    }

    #[test]
    fn quiet_cross_rank_prefers_cross_then_low_voltage_drop() {
        let mut scored = vec![
            (false, 0.0, 0.0, 100.0, (0, 0)),
            (true, 0.2, 0.2, 1.0, (0, 1)),
            (true, 0.1, 0.1, 1.0, (0, 2)),
            (true, 0.1, 0.1, 2.0, (0, 3)),
        ];
        rank_quiet_cross_candidates(&mut scored);
        assert_eq!(
            scored.iter().map(|x| x.4).collect::<Vec<_>>(),
            vec![(0, 3), (0, 2), (0, 1), (0, 0)]
        );
    }
}
