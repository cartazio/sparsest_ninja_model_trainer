//! Never-materialise sparse weight matrix with the CML1 contribution machinery.
//!
//! The AMBIENT space is rows x cols (can be enormous, e.g. 1e5 x 1e3). We store ONLY
//! the `nnz` live coordinates as a CSR `Layout` plus parallel value arrays. Memory and
//! compute scale with `nnz` (live), never with rows*cols (ambient). This is the whole
//! trick: search a huge ambient, carry a small live set, deploy the live set.
//!
//! Per live coordinate we keep: weight, Adam (m,v), and a K=4 CML ring of log(g^2)
//! events read through a Hamming FIR (the contribution estimate v_hat). Decimation
//! ranks by the CML keep-score |w|*(sqrt(v_hat)+eps) so high-contribution axes survive
//! even at small magnitude (escape-dimension protection), NOT by flat magnitude.

use crate::ckpt::{rf32, rsc, ru32, wf32, wsc, wu32};
use crate::keccak::keccak256;
use crate::layout::Csr;
use crate::sampling::Rng;
use std::io::{Read, Write};

/// Deterministic, coordinate-stable initial-age for a born-live Young coordinate.
///
/// Motivation (G1 thundering-herd fix): if every born-live coord shares `age_checks = 0`,
/// they all cross the Y→T threshold on the SAME structural collection and promote in one
/// synchronized wave (observed at step 400 in the G1 smoke: y2t=21000 in a single line).
/// The accounting was correct; the *initialization policy* was not. We spread initial ages
/// ~uniformly over `[0, promote_after)` using a keyed hash of the ambient coordinate, so
/// only ~1/promote_after of an otherwise equally-warm cohort is threshold-eligible per
/// collection — an approximately stationary age distribution.
///
/// Key = Keccak-256( DOMAIN || seed || matrix_id || row || col ), first 8 bytes as LE u64.
/// Domain-separated so this coordinate hash never correlates with another policy's use of
/// the same coordinate. Uses NO runtime RNG order ⇒ reproducible and invariant under CSR
/// rebuilds, iteration order, and thread scheduling. Touches metadata ONLY — never the
/// weight, coordinate, optimizer moments, or the CML ring.
pub fn initial_young_age(seed: u64, matrix_id: u64, row: u32, col: u32, promote_after: u16) -> u16 {
    if promote_after == 0 {
        return 0;
    }
    const DOMAIN: &[u8] = b"cml/generation/young-initial-age/v1";
    // This runs once per born-live coordinate. A heap Vec here caused one 64-byte
    // malloc per coordinate (10,000,019 calls in the mini profiling workload).
    // The preimage has a compile-time-fixed width, so keep it on the stack.
    const PREIMAGE_LEN: usize = DOMAIN.len() + 8 + 8 + 4 + 4;
    let mut buf = [0u8; PREIMAGE_LEN];
    let mut off = 0;
    for bytes in [
        DOMAIN,
        &seed.to_le_bytes(),
        &matrix_id.to_le_bytes(),
        &row.to_le_bytes(),
        &col.to_le_bytes(),
    ] {
        buf[off..off + bytes.len()].copy_from_slice(bytes);
        off += bytes.len();
    }
    let d = keccak256(&buf);
    let x = u64::from_le_bytes(d[..8].try_into().unwrap());
    (x % promote_after as u64) as u16
}

const K: usize = 4;
// Gate-telemetry histogram width: cold_checks buckets 0..=15, plus a saturating ≥16 bin.
pub const COLD_BUCKETS: usize = 17;
// Hamming FIR, newest-aligned (index 0 = newest event). Normalised.
const KERNEL: [f32; K] = [0.0471, 0.4529, 0.4529, 0.0471];
const LOG_FLOOR: f32 = -30.0;

// ================= G1: Generational metadata =================
// Three-generation admission control for live sparse coordinates.
//   - Nursery: fresh regrowth, high CML1 pressure (4.0×). Deleted if cold for 4 checks;
//     promoted to Young if hot for 4 checks.
//   - Young: normal CML1 pressure (1.0×). Demoted to Nursery if cold for 8; promoted to
//     Tenured after 16 age with sustained warmth.
//   - Tenured: reduced CML1 pressure (0.25×). Never directly deleted; demoted to Young
//     after 16 cold checks (must then transit Young→Nursery before deletion).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generation {
    Nursery = 0,
    Young = 1,
    Tenured = 2,
}
impl Generation {
    #[inline]
    pub fn to_u8(self) -> u8 {
        self as u8
    }
    #[inline]
    pub fn from_u8(x: u8) -> Self {
        match x {
            0 => Generation::Nursery,
            1 => Generation::Young,
            2 => Generation::Tenured,
            other => panic!("invalid Generation byte {other}"),
        }
    }
}

/// Per-generation CML1 pressure multiplier. Set once and passed to `add_penalty_grad`.
/// The multiplier `a` folds into BOTH the coordinate's gradient AND the returned raw
/// penalty — but λ never does, preserving the RatioController's λ-free penalty contract.
#[derive(Clone, Copy, Debug)]
pub struct GenerationPressure {
    pub nursery: f32,
    pub young: f32,
    pub tenured: f32,
}
impl GenerationPressure {
    /// G1 initial constants per directive.
    pub const G1: Self = Self {
        nursery: 4.0,
        young: 1.0,
        tenured: 0.25,
    };
    #[inline]
    pub fn for_generation(&self, g: u8) -> f32 {
        match Generation::from_u8(g) {
            Generation::Nursery => self.nursery,
            Generation::Young => self.young,
            Generation::Tenured => self.tenured,
        }
    }
}

/// Aggregate stats from one generational collection event. Aggregated across all sparse
/// matrices, logged per structural check for post-hoc analysis.
#[derive(Clone, Copy, Debug, Default)]
pub struct CollectionStats {
    pub ambient: usize,
    pub live_before: usize,
    pub live_after: usize,
    pub nursery_before: usize,
    pub young_before: usize,
    pub tenured_before: usize,
    pub nursery_after: usize,
    pub young_after: usize,
    pub tenured_after: usize,
    pub allocated: usize,
    pub deleted_nursery: usize,
    pub promoted_nursery_to_young: usize,
    pub promoted_young_to_tenured: usize,
    pub demoted_young_to_nursery: usize,
    pub demoted_tenured_to_young: usize,
    // ---- Gate telemetry (instrument-before-tune). Distinguishes WHICH retirement gate
    // is stuck: magnitude gate never opens vs contribution-cold gate never opens vs both
    // open but the consecutive-cold persistence keeps resetting. Indexed [0]=Nursery,
    // [1]=Young, [2]=Tenured; counted over live coords BEFORE this collection's transitions.
    pub gate_mag_cold: [usize; 3],             // |w|      < theta_dead
    pub gate_contrib_cold: [usize; 3],         // √v̂      < cold_v
    pub gate_both_cold: [usize; 3],            // both (Nursery deletion's actual AND-gate)
    pub cold_hist: [[usize; COLD_BUCKETS]; 3], // cold_checks value AFTER update, per gen
    pub eligible_delete_nursery: usize,        // Nursery ∧ cold_checks ≥ 4
    pub eligible_demote_young: usize,          // Young   ∧ cold_checks ≥ 8
    pub eligible_promote_young: usize, // Young   ∧ age ≥ 16 ∧ ¬cold  (sanity: this one fires)
    pub eligible_demote_tenured: usize,
    pub reaped: usize,
    pub condemned_marked: usize,
    pub pardoned: usize, // Tenured ∧ cold_checks ≥ 16
    // ---- G2: rank-normalized keep-score telemetry. keepq_by_gen[gen] = SUM over matrices
    // of [p01,p05,p10,median,p90] of keep = |w|·(√v̂+ε); divide by n_matrices to average.
    // Retirement is rank-relational (per-matrix quantile), so these track the moving cutoffs.
    pub keepq_by_gen: [[f32; 5]; 3],
    pub n_matrices: usize,
    // ---- G3: elastic density-pressure telemetry (summed across matrices; ÷ n_matrices to avg).
    pub requested_alloc: usize, // Σ round(base · admission_scale) before availability clamp
    pub density_err: f64,       // Σ e = log(current_density / preferred_density)
    pub pressure: f64,          // Σ κ · softplus(e/τ)^p
    pub adm_scale: f64,         // Σ exp(−β · pressure)
    pub ret_scale: f64,         // Σ exp(+γ · pressure)
}
impl std::ops::AddAssign for CollectionStats {
    fn add_assign(&mut self, o: Self) {
        self.ambient += o.ambient;
        self.live_before += o.live_before;
        self.live_after += o.live_after;
        self.nursery_before += o.nursery_before;
        self.young_before += o.young_before;
        self.tenured_before += o.tenured_before;
        self.nursery_after += o.nursery_after;
        self.young_after += o.young_after;
        self.tenured_after += o.tenured_after;
        self.allocated += o.allocated;
        self.deleted_nursery += o.deleted_nursery;
        self.promoted_nursery_to_young += o.promoted_nursery_to_young;
        self.promoted_young_to_tenured += o.promoted_young_to_tenured;
        self.demoted_young_to_nursery += o.demoted_young_to_nursery;
        self.demoted_tenured_to_young += o.demoted_tenured_to_young;
        for g in 0..3 {
            self.gate_mag_cold[g] += o.gate_mag_cold[g];
            self.gate_contrib_cold[g] += o.gate_contrib_cold[g];
            self.gate_both_cold[g] += o.gate_both_cold[g];
            for b in 0..COLD_BUCKETS {
                self.cold_hist[g][b] += o.cold_hist[g][b];
            }
        }
        self.eligible_delete_nursery += o.eligible_delete_nursery;
        self.eligible_demote_young += o.eligible_demote_young;
        self.eligible_promote_young += o.eligible_promote_young;
        self.eligible_demote_tenured += o.eligible_demote_tenured;
        self.reaped += o.reaped;
        self.condemned_marked += o.condemned_marked;
        self.pardoned += o.pardoned;
        for g in 0..3 {
            for q in 0..5 {
                self.keepq_by_gen[g][q] += o.keepq_by_gen[g][q];
            }
        }
        self.n_matrices += o.n_matrices;
        self.requested_alloc += o.requested_alloc;
        self.density_err += o.density_err;
        self.pressure += o.pressure;
        self.adm_scale += o.adm_scale;
        self.ret_scale += o.ret_scale;
    }
}

/// Numerically-stable softplus: ln(1+e^x). For large x returns x (avoids overflow).
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Regrowth (admission) count policy for a collection.
/// - `Fraction`: G2 — alloc = frac · post-collection live. Scales with live ⇒ positive
///   feedback: as density rises, admission rises, so the sparse set runs away toward dense.
/// - `Elastic`: G3 — elastically density-biased. `preferred_density` is the KNEE of a smooth
///   one-sided restoring response, not a setpoint. From log-density error e =
///   log(density/preferred) build pressure = κ·softplus(e/τ)^p, then
///   admission_scale = exp(−β·pressure), retirement_scale = exp(+γ·pressure). Admission base
///   is NOT ∝ live (no positive feedback): base = replace_frac·retired + explore_frac·ambient
///   (retirement flow + fixed ambient-opportunity exploration), scaled by admission_scale.
///   Retirement stays persistence-gated + rank-normalized; retirement_scale widens the cold
///   rank quantile and churn caps continuously. No exact live count, no top-k, no pinned
///   convergence — the material just pushes back harder above the preferred sparse regime.
#[derive(Clone, Copy)]
pub enum AllocPolicy {
    Fraction(f32),
    Elastic {
        preferred_density: f32,
        kappa: f32,
        tau: f32,
        p: f32, // pressure shape
        beta: f32,
        gamma: f32,        // admission softening / retirement hardening
        explore_frac: f32, // base exploration ∝ ambient (NOT live)
        replace_frac: f32, // base replacement of just-retired flow
    },
    /// G4: dimension-correct admission. G3's explore term scales with AMBIENT while the
    /// death pipeline scales with LIVE, so the balance point (hence equilibrium density)
    /// drifts up with ambient size: e_eq ≈ τ·sqrt(ln(explore·A/deaths)). Measured at
    /// 50M ambient: pinned 4.2% vs preferred 2.0% (run_50M_v2, 2026-07-18). Here both
    /// admission terms are ∝ live (or ∝ deficit), so the balance point is scale-free.
    Deficit {
        preferred_density: f32,
        kappa: f32,
        tau: f32,
        p: f32, // pressure shape (same curve as Elastic)
        beta: f32,
        gamma: f32,             // admission softening / retirement hardening
        explore_live_frac: f32, // exploration ∝ live (dimension-correct)
        replace_frac: f32,      // replacement of just-retired flow
        fill_rate: f32,         // fraction of density DEFICIT admitted per event
        // G5 budget reap ("overlap the new and the old", Carter 2026-07-19): newborns
        // get reap_grace checks to learn; then the lowest keep-scores population-wide
        // are reaped toward the target, regardless of magnitude or generation.
        reap_grace: u16, // age_checks before a coord is reapable/condemnable
        reap_rate: f32,  // fraction of density SURPLUS marked per event (0 = off)
        reap_cap: f32,   // hard cap as fraction of live, per event
        k_evict: u16,    // 0 = instant reap (G5). >0 = condemned window (G6):
                         //   marked coords carry the L1 boost for k events
                         //   (or until |w| < theta_dead), THEN die.
    },
}

/// Offset-independent stable ordering key for a coordinate:
/// Keccak256("cml/g2/rank-key/v1" || matrix_id || row || col)[..8] as u64.
/// This is the deterministic tiebreak for exact bottom-q rank selection: tied keep-scores
/// resolve identically across CSR rebuilds, iteration order, and thread scheduling, because
/// the key derives from the ambient coordinate (matrix_id,row,col), never the CSR offset.
pub fn stable_coord_key(matrix_id: u64, row: u32, col: u32) -> u64 {
    const DOMAIN: &[u8] = b"cml/g2/rank-key/v1";
    let mut buf = Vec::with_capacity(DOMAIN.len() + 8 + 4 + 4);
    buf.extend_from_slice(DOMAIN);
    buf.extend_from_slice(&matrix_id.to_le_bytes());
    buf.extend_from_slice(&row.to_le_bytes());
    buf.extend_from_slice(&col.to_le_bytes());
    let d = keccak256(&buf);
    u64::from_le_bytes(d[..8].try_into().unwrap())
}

/// Generational hysteresis state update for the consecutive-cold counter.
/// Once accruing (cold>0), only a decisive warm exit (keep > 2× entry quantile) resets it;
/// a coord hovering in the [entry, 2·entry) band keeps accruing (no boundary flapping).
#[inline]
pub fn hysteresis_step(cold: u16, cold_entry: bool, warm_exit: bool) -> u16 {
    if cold == 0 {
        if cold_entry {
            1
        } else {
            0
        }
    } else if warm_exit {
        0
    } else {
        cold.saturating_add(1)
    }
}

/// Total-order rank by (keep_score ascending, stable key ascending). Returns `rank`, a
/// permutation of 0..n where rank[i] is coord i's position. Ties in keep_score are broken
/// deterministically by the offset-independent stable key, so the ranking — and therefore
/// exact bottom-q membership `rank[i] < ceil(q·n)` — is invariant under CSR rebuild,
/// iteration order, and thread scheduling, and yields EXACTLY ceil(q·n) members even when
/// scores are tied (a scalar keep<cutoff cannot).
pub fn rank_by_keep(keep: &[f32], key: &[u64]) -> Vec<usize> {
    let n = keep.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        keep[a]
            .partial_cmp(&keep[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| key[a].cmp(&key[b]))
    });
    let mut rank = vec![0usize; n];
    for (i, &off) in order.iter().enumerate() {
        rank[off] = i;
    }
    rank
}

/// Nearest-rank quantile of a pre-sorted (ascending) slice. `q ∈ [0,1]`.
pub fn quantile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
impl CollectionStats {
    /// Invariants stated in the directive. `assert!` on violation.
    pub fn check_invariants(&self) {
        // Promotions/demotions do not change live count. Only allocations, nursery
        // deletions, and (G5) budget reaps do:
        //   live_after = live_before - deleted_nursery - reaped + allocated
        let expected = self.live_before as i64 - self.deleted_nursery as i64 - self.reaped as i64
            + self.allocated as i64;
        assert_eq!(
            expected, self.live_after as i64,
            "live count invariant: {} - {} - {} + {} != {}",
            self.live_before, self.deleted_nursery, self.reaped, self.allocated, self.live_after
        );
        // Population sums must equal live count.
        let pop = self.nursery_after + self.young_after + self.tenured_after;
        assert_eq!(
            pop, self.live_after,
            "population invariant: N({})+Y({})+T({}) = {} != live_after {}",
            self.nursery_after, self.young_after, self.tenured_after, pop, self.live_after
        );
    }
}
// ================= end G1 metadata =================

const ADJOINT_BLOCK: usize = 16;

/// BLIS/Gustavson-style two-dimensional sparse macro-tiles paired with the
/// canonical CSR state. Tiles are column-block major so a bounded `(x, dx)`
/// panel stays resident; edges inside each tile are row major so `dy` is reused.
/// `csr_offset` is the stable edge identity at the synchronization boundary.
struct BlockedAdjointView {
    tile_ptr: Vec<u32>,
    row_idx: Vec<u32>,
    col_idx: Vec<u32>,
    csr_offset: Vec<u32>,
    val: Vec<f32>,
    grad: Vec<f32>,
}

impl BlockedAdjointView {
    fn from_csr(csr: &Csr) -> Self {
        let row_blocks = (csr.rows as usize + ADJOINT_BLOCK - 1) / ADJOINT_BLOCK;
        let col_blocks = (csr.cols as usize + ADJOINT_BLOCK - 1) / ADJOINT_BLOCK;
        let tile_count = row_blocks * col_blocks;
        let mut tile_ptr = vec![0u32; tile_count + 1];
        for row in 0..csr.rows as usize {
            for offset in csr.row_ptr[row] as usize..csr.row_ptr[row + 1] as usize {
                let column = csr.col_idx[offset] as usize;
                let tile = (column / ADJOINT_BLOCK) * row_blocks + row / ADJOINT_BLOCK;
                tile_ptr[tile + 1] += 1;
            }
        }
        for tile in 0..tile_count {
            tile_ptr[tile + 1] += tile_ptr[tile];
        }
        let mut next = tile_ptr[..tile_count].to_vec();
        let mut row_idx = vec![0u32; csr.nnz()];
        let mut col_idx = vec![0u32; csr.nnz()];
        let mut csr_offset = vec![0u32; csr.nnz()];
        for row in 0..csr.rows as usize {
            for offset in csr.row_ptr[row] as usize..csr.row_ptr[row + 1] as usize {
                let column = csr.col_idx[offset] as usize;
                let tile = (column / ADJOINT_BLOCK) * row_blocks + row / ADJOINT_BLOCK;
                let slot = next[tile] as usize;
                next[tile] += 1;
                row_idx[slot] = row as u32;
                col_idx[slot] = column as u32;
                csr_offset[slot] = offset as u32;
            }
        }
        Self {
            tile_ptr,
            row_idx,
            col_idx,
            csr_offset,
            val: vec![0.0; csr.nnz()],
            grad: vec![0.0; csr.nnz()],
        }
    }

    /// Materialize the current CSR weights in column-major order immediately
    /// before backward. This deliberately makes direct CSR edits observable
    /// without coupling the view to every optimizer/topology mutation.
    fn prepare_backward(&mut self, csr_val: &[f32]) {
        assert_eq!(csr_val.len(), self.csr_offset.len());
        for slot in 0..self.csr_offset.len() {
            self.val[slot] = csr_val[self.csr_offset[slot] as usize];
            self.grad[slot] = 0.0;
        }
    }

    /// Cross the representation boundary once after the column-major kernel.
    fn merge_grad_into(&mut self, csr_grad: &mut [f32]) {
        assert_eq!(csr_grad.len(), self.csr_offset.len());
        for slot in 0..self.csr_offset.len() {
            csr_grad[self.csr_offset[slot] as usize] += self.grad[slot];
        }
    }
}

pub struct SparseMat {
    pub csr: Csr,
    adjoint: BlockedAdjointView,
    pub val: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    ring: Vec<[f32; K]>, // per-coord log(g^2) events
    head: usize,         // global ring head (newest write position)
    grad: Vec<f32>,      // minibatch Σ_b g_b (data gradient); ÷B at finalize = optimizer_grad
    g2acc: Vec<f32>,     // minibatch Σ_b g_b² (data-only energy); ÷B = contribution_event → ring
    gprev: Vec<f32>,     // scratch: grad snapshot before an example (per-example g_b via diff)
    side_row: Vec<f32>,  // EMA of output-adjoint energy  delta_i^2   (len rows)
    side_col: Vec<f32>,  // EMA of input energy           x_j^2       (len cols)
    track_side_energy: bool,
    // G1: three per-coordinate arrays, kept aligned with CSR offsets through all rebuilds.
    generation: Vec<u8>,   // Generation as u8 (Nursery/Young/Tenured)
    age_checks: Vec<u16>,  // structural checks survived in current generation
    cold_checks: Vec<u16>, // consecutive cold checks in current generation
    // G6 (Carter): condemned counter. 0 = free. >0 = marked for eviction; the value
    // counts structural events since condemnation. Condemned coords carry a heavy
    // L1 boost so training squeezes their mass into correlated survivors/newborns
    // (ridge-like spreading); they are evicted once empty or after k_evict events.
    condemned_checks: Vec<u16>,
    // G8 collection-local admission domain. Never serialized.
    path_admission_tiles: Option<(u32, Vec<(u32, u32)>)>,
    pub rows: u32,
    pub cols: u32,
}

impl SparseMat {
    /// Random sparse init: pick `live` distinct ambient coords, variance-corrected std.
    pub fn new_random(rows: u32, cols: u32, live: usize, std: f32, rng: &mut Rng) -> Self {
        assert!(
            rows > 0 && cols > 0,
            "sparse matrix dimensions must be positive"
        );
        let ambient = rows as u64 * cols as u64;
        assert!(
            live as u64 <= ambient,
            "live {live} exceeds ambient {ambient}"
        );
        let mut set = std::collections::HashSet::with_capacity(live * 2);
        let mut coords = Vec::with_capacity(live);
        while coords.len() < live {
            let r = rng.uniform_below(rows as u64) as u32;
            let c = rng.uniform_below(cols as u64) as u32;
            if set.insert((r, c)) {
                coords.push((r, c));
            }
        }
        let (csr, order) = Csr::from_coords(rows, cols, &coords);
        let adjoint = BlockedAdjointView::from_csr(&csr);
        let n = csr.nnz();
        let mut val = vec![0f32; n];
        for (new_off, &k) in order.iter().enumerate() {
            let _ = k;
            val[new_off] = rng.next_normal() * std;
        }
        SparseMat {
            csr,
            adjoint,
            val,
            m: vec![0.0; n],
            v: vec![0.0; n],
            ring: vec![[LOG_FLOOR; K]; n],
            head: 0,
            grad: vec![0.0; n],
            g2acc: vec![0.0; n],
            gprev: vec![0.0; n],
            side_row: vec![0.0; rows as usize],
            side_col: vec![0.0; cols as usize],
            track_side_energy: true,
            // G1: born-live coordinates start as Young (directive: not Nursery, to avoid
            // subjecting the whole init to nursery pressure at step 0).
            generation: vec![Generation::Young.to_u8(); n],
            age_checks: vec![0; n],
            cold_checks: vec![0; n],
            condemned_checks: vec![0; n],
            path_admission_tiles: None,
            rows,
            cols,
        }
    }

    /// Connected-bipartite "matching/tree-union" seed (Carter's cold-start attack).
    /// When the budget is large enough, repeated row/column coverage makes isolated nodes
    /// unlikely; when `live < rows + cols`, complete incidence is mathematically impossible
    /// and this stays within budget rather than pretending otherwise. Top-up is iid and the
    /// returned live count is exact. Generalises union-of-permutations to rectangular.
    pub fn new_structured(rows: u32, cols: u32, live: usize, std: f32, rng: &mut Rng) -> Self {
        assert!(
            rows > 0 && cols > 0,
            "sparse matrix dimensions must be positive"
        );
        let ambient = rows as u64 * cols as u64;
        assert!(
            live as u64 <= ambient,
            "live {live} exceeds ambient {ambient}"
        );
        let mut set = std::collections::HashSet::with_capacity(live * 2);
        let mut coords = Vec::with_capacity(live);
        // budget-aware coverage depth: as many rounds each side as the live budget allows,
        // capped at ~log2(max). Prevents the rectangular big side from blowing past `live`.
        let log2max = (32 - (rows.max(cols)).leading_zeros()).max(1) as usize;
        let k = (live / (rows as usize + cols as usize)).clamp(1, log2max);
        let add = |r: u32,
                   c: u32,
                   set: &mut std::collections::HashSet<(u32, u32)>,
                   coords: &mut Vec<(u32, u32)>| {
            if coords.len() >= live {
                return;
            }
            if set.insert((r, c)) {
                coords.push((r, c));
            }
        };
        for _ in 0..k {
            // every OUTPUT incident (row coverage)
            for r in 0..rows {
                add(
                    r,
                    rng.uniform_below(cols as u64) as u32,
                    &mut set,
                    &mut coords,
                );
            }
        }
        for _ in 0..k {
            // every INPUT incident (col coverage)
            for c in 0..cols {
                add(
                    rng.uniform_below(rows as u64) as u32,
                    c,
                    &mut set,
                    &mut coords,
                );
            }
        }
        while coords.len() < live {
            // top up to matched budget
            let r = rng.uniform_below(rows as u64) as u32;
            let c = rng.uniform_below(cols as u64) as u32;
            add(r, c, &mut set, &mut coords);
        }
        let (csr, order) = Csr::from_coords(rows, cols, &coords);
        let adjoint = BlockedAdjointView::from_csr(&csr);
        let n = csr.nnz();
        let mut val = vec![0f32; n];
        for off in 0..n {
            val[off] = rng.next_normal() * std;
        }
        let _ = order;
        SparseMat {
            csr,
            adjoint,
            val,
            m: vec![0.0; n],
            v: vec![0.0; n],
            ring: vec![[LOG_FLOOR; K]; n],
            head: 0,
            grad: vec![0.0; n],
            g2acc: vec![0.0; n],
            gprev: vec![0.0; n],
            side_row: vec![0.0; rows as usize],
            side_col: vec![0.0; cols as usize],
            track_side_energy: true,
            generation: vec![Generation::Young.to_u8(); n],
            age_checks: vec![0; n],
            cold_checks: vec![0; n],
            condemned_checks: vec![0; n],
            path_admission_tiles: None,
            rows,
            cols,
        }
    }

    /// Apply the deterministic born-live age stagger (see `initial_young_age`) in place.
    /// Only Young coordinates are touched; Nursery/Tenured are left alone. Call ONCE at
    /// construction, before the first collection. Because `age_checks` is carried through
    /// CSR rebuilds coordinate-for-coordinate, the stagger persists correctly thereafter.
    /// Regrown Nursery coords are intentionally NOT staggered: they are allocated across
    /// many distinct collection events and so already enter with spread birth times.
    pub fn stagger_initial_young_ages(&mut self, seed: u64, matrix_id: u64, promote_after: u16) {
        if promote_after == 0 {
            return;
        }
        let n = self.nnz();
        // off -> row (col is csr.col_idx[off]); ambient coordinate is (row, col).
        let mut off_row = vec![0u32; n];
        for r in 0..self.rows as usize {
            for off in self.csr.row_ptr[r] as usize..self.csr.row_ptr[r + 1] as usize {
                off_row[off] = r as u32;
            }
        }
        for off in 0..n {
            if self.generation[off] != Generation::Young.to_u8() {
                continue;
            }
            self.age_checks[off] = initial_young_age(
                seed,
                matrix_id,
                off_row[off],
                self.csr.col_idx[off],
                promote_after,
            );
        }
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.csr.nnz()
    }

    /// Install a collection-local G8 path domain. Duplicate tiles are removed and the
    /// stable order makes admission reproducible across hash-table implementations.
    pub fn set_path_admission_tiles(&mut self, tile_size: u32, mut tiles: Vec<(u32, u32)>) {
        assert!(tile_size > 0, "G8 tile size must be positive");
        tiles.sort_unstable();
        tiles.dedup();
        self.path_admission_tiles = Some((tile_size, tiles));
    }

    #[inline]
    fn path_allows(&self, row: u32, col: u32) -> bool {
        match &self.path_admission_tiles {
            None => true,
            Some((tile, tiles)) => tiles.binary_search(&(row / *tile, col / *tile)).is_ok(),
        }
    }

    fn random_admission_candidate(&self, rng: &mut Rng) -> (u32, u32) {
        if let Some((tile, tiles)) = &self.path_admission_tiles {
            assert!(
                !tiles.is_empty(),
                "zero G8 path capacity must clamp admissions to zero"
            );
            let (rt, ct) = tiles[rng.uniform_below(tiles.len() as u64) as usize];
            let r0 = rt * *tile;
            let c0 = ct * *tile;
            let rn = (*tile).min(self.rows - r0);
            let cn = (*tile).min(self.cols - c0);
            return (
                r0 + rng.uniform_below(rn as u64) as u32,
                c0 + rng.uniform_below(cn as u64) as u32,
            );
        }
        (
            rng.uniform_below(self.rows as u64) as u32,
            rng.uniform_below(self.cols as u64) as u32,
        )
    }

    fn path_free_cells(&self, present: &std::collections::HashSet<(u32, u32)>) -> usize {
        let Some((tile, tiles)) = &self.path_admission_tiles else {
            return (self.rows as usize * self.cols as usize).saturating_sub(present.len());
        };
        let capacity: usize = tiles
            .iter()
            .map(|&(rt, ct)| {
                ((*tile).min(self.rows - rt * *tile) as usize)
                    * ((*tile).min(self.cols - ct * *tile) as usize)
            })
            .sum();
        let occupied = present
            .iter()
            .filter(|&&(r, c)| self.path_allows(r, c))
            .count();
        capacity.saturating_sub(occupied)
    }

    /// Aggregate live-coordinate conductance into projection tiles. Ring energy is the
    /// measured term; a tiny |w|^2 bootstrap keeps the first pre-history solve defined.
    pub fn electrical_tile_conductances(&self, tile_size: u32) -> Vec<(u32, u32, f64)> {
        assert!(tile_size > 0);
        let mut sums = std::collections::HashMap::<(u32, u32), f64>::new();
        for r in 0..self.rows as usize {
            for off in self.csr.row_ptr[r] as usize..self.csr.row_ptr[r + 1] as usize {
                let c = self.csr.col_idx[off];
                let ring = (self.log_vhat(off) as f64).exp();
                let bootstrap = 1.0e-6 * (self.val[off] as f64).powi(2);
                *sums
                    .entry((r as u32 / tile_size, c / tile_size))
                    .or_insert(0.0) += (ring + bootstrap).max(1.0e-18);
            }
        }
        let mut out: Vec<_> = sums.into_iter().map(|((r, c), g)| (r, c, g)).collect();
        out.sort_by_key(|&(r, c, _)| (r, c));
        out
    }

    /// Top absent projection tiles under the separable data-energy proposal. G8 does not
    /// accept this score on faith: it is only the candidate conductance, multiplied later
    /// by an independently sketched effective resistance of the whole functional graph.
    pub fn electrical_candidate_tiles(&self, tile_size: u32, want: usize) -> Vec<(u32, u32, f64)> {
        if want == 0 {
            return Vec::new();
        }
        let nr = self.rows.div_ceil(tile_size) as usize;
        let nc = self.cols.div_ceil(tile_size) as usize;
        let mut re = vec![0.0f64; nr];
        let mut ce = vec![0.0f64; nc];
        for (r, &x) in self.side_row.iter().enumerate() {
            re[r / tile_size as usize] += x as f64;
        }
        for (c, &x) in self.side_col.iter().enumerate() {
            ce[c / tile_size as usize] += x as f64;
        }
        let side = ((4 * want) as f64).sqrt().ceil() as usize;
        let mut rs: Vec<u32> = (0..nr as u32).collect();
        let mut cs: Vec<u32> = (0..nc as u32).collect();
        rs.sort_by(|&a, &b| {
            re[b as usize]
                .partial_cmp(&re[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        cs.sort_by(|&a, &b| {
            ce[b as usize]
                .partial_cmp(&ce[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        rs.truncate(side.min(nr));
        cs.truncate(side.min(nc));
        let present: std::collections::HashSet<(u32, u32)> = self
            .electrical_tile_conductances(tile_size)
            .into_iter()
            .map(|(r, c, _)| (r, c))
            .collect();
        let mut out = Vec::<(u32, u32, f64)>::new();
        for &r in &rs {
            for &c in &cs {
                if !present.contains(&(r, c)) {
                    out.push((r, c, (re[r as usize] * ce[c as usize]).max(1.0e-18)));
                }
            }
        }
        out.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| (a.0, a.1).cmp(&(b.0, b.1)))
        });
        out.truncate(want);
        out
    }

    /// Build the undirected bipartite electrical shadow of this sparse matrix.
    /// Node ordering is inputs `[0, cols)` then outputs `[cols, cols + rows)`; stored edge
    /// orientation remains input -> output for later causal diagnostics. Conductance is the
    /// data-only ring energy `v_hat`, floored solely for numerical conditioning.
    ///
    /// This rejects disconnected support. Production G8 must explicitly choose a bridging
    /// or component policy; silently grounding disconnected pieces would invent routes.
    pub fn electrical_shadow(
        &self,
        conductance_floor: f64,
    ) -> Result<crate::electrical::Network, crate::electrical::Error> {
        if !conductance_floor.is_finite() || conductance_floor <= 0.0 {
            return Err(crate::electrical::Error::InvalidConductance {
                edge: 0,
                conductance: conductance_floor,
            });
        }
        let mut edges = Vec::with_capacity(self.nnz());
        for row in 0..self.rows as usize {
            for off in self.csr.row_ptr[row] as usize..self.csr.row_ptr[row + 1] as usize {
                edges.push(crate::electrical::Edge {
                    u: self.csr.col_idx[off] as usize,
                    v: self.cols as usize + row,
                    conductance: f64::from(self.log_vhat(off).exp()).max(conductance_floor),
                });
            }
        }
        crate::electrical::Network::new(self.cols as usize + self.rows as usize, edges)
    }

    /// Balanced hot-input -> hot-output demand aligned with `electrical_shadow` nodes.
    pub fn electrical_demand(&self) -> Result<Vec<f64>, crate::electrical::Error> {
        crate::electrical::bipartite_terminal_demand(&self.side_col, &self.side_row)
    }

    /// √v̂ from the CML1 Hamming ring — G1 contribution evidence for collection. Reuses
    /// the existing internal `log_vhat` (defined below) so we don't duplicate ring math.
    #[inline]
    pub fn sqrt_vhat(&self, off: usize) -> f32 {
        (0.5 * self.log_vhat(off)).exp()
    }

    #[inline]
    pub fn generation_of(&self, off: usize) -> Generation {
        Generation::from_u8(self.generation[off])
    }

    /// CML1-pure structural sparsifier: physically remove ONLY weights that have stayed
    /// contribution-dead (|w| < theta) for a persistence window of `persist` checks — earned,
    /// not budget-imposed. Then regrow `regrow` fresh δ⊗x-guided coords (orthogonal exploration).
    /// Density EMERGES; it is NOT clamped. Returns (nnz_after, ambient).
    /// G1 generational collection. Applies state transitions per directive:
    ///
    ///   Nursery (age_checks++; cold_checks by hot=|w|≥theta_dead AND √v̂≥cold_v):
    ///     cold_checks >= 4                 → DELETE
    ///     age_checks >= 4 AND hot          → PROMOTE to Young    (reset counters)
    ///
    ///   Young (age_checks++; cold_checks by √v̂<cold_v):
    ///     cold_checks >= 8                 → DEMOTE to Nursery   (reset counters)
    ///     age_checks >= 16 AND √v̂≥cold_v  → PROMOTE to Tenured  (reset counters)
    ///
    ///   Tenured (age_checks++; cold_checks by √v̂<cold_v):
    ///     cold_checks >= 16                → DEMOTE to Young     (reset counters)
    ///     (never directly deleted in G1)
    ///
    /// Then per-matrix regrowth = `regrow_fraction * live_after`, δ⊗x-guided.
    /// New allocations enter Nursery with fresh counters and zeroed Adam/ring state.
    pub fn collect_generational(
        &mut self,
        theta_dead: f32,
        cold_v: f32,
        _nursery_promote_after: u16,
        _young_promote_after: u16,
        _young_demote_after: u16,
        _tenured_demote_after: u16,
        regrow_fraction: f32,
        guided: bool,
        rng: &mut Rng,
    ) -> CollectionStats {
        let n = self.nnz();
        let mut stats = CollectionStats::default();
        stats.ambient = (self.rows as usize) * (self.cols as usize);
        stats.live_before = n;
        // sanity: keep state arrays aligned; if a prior CSR rebuild left them stale, resize.
        if self.generation.len() != n {
            self.generation = vec![Generation::Young.to_u8(); n];
        }
        if self.age_checks.len() != n {
            self.age_checks = vec![0; n];
        }
        if self.cold_checks.len() != n {
            self.cold_checks = vec![0; n];
        }

        // ---- Phase 1: age everyone one check, update cold counters, apply transitions.
        // We record the new generation and a `delete` flag per offset.
        let mut delete = vec![false; n];
        for off in 0..n {
            let g0 = self.generation[off];
            stats.nursery_before += (g0 == Generation::Nursery.to_u8()) as usize;
            stats.young_before += (g0 == Generation::Young.to_u8()) as usize;
            stats.tenured_before += (g0 == Generation::Tenured.to_u8()) as usize;
            self.age_checks[off] = self.age_checks[off].saturating_add(1);
            let sv = self.sqrt_vhat(off);
            let w_abs = self.val[off].abs();
            let is_hot = w_abs >= theta_dead && sv >= cold_v; // nursery hot condition
            let sv_cold = sv < cold_v; // young/tenured cold condition
                                       // Gate telemetry: which gate opened this check, by pre-transition generation.
            let gi = g0 as usize;
            stats.gate_mag_cold[gi] += (w_abs < theta_dead) as usize;
            stats.gate_contrib_cold[gi] += sv_cold as usize;
            stats.gate_both_cold[gi] += (w_abs < theta_dead && sv_cold) as usize;
            match Generation::from_u8(g0) {
                Generation::Nursery => {
                    // Nursery: cold if |w|<theta AND sv<cold; hot if BOTH not cold
                    if w_abs < theta_dead && sv < cold_v {
                        self.cold_checks[off] = self.cold_checks[off].saturating_add(1);
                    } else {
                        self.cold_checks[off] = 0;
                    }
                    let cc = self.cold_checks[off] as usize;
                    stats.cold_hist[0][cc.min(COLD_BUCKETS - 1)] += 1;
                    stats.eligible_delete_nursery += (cc >= 4) as usize;
                    if self.cold_checks[off] >= 4 {
                        delete[off] = true;
                        stats.deleted_nursery += 1;
                    } else if self.age_checks[off] >= 4 && is_hot {
                        self.generation[off] = Generation::Young.to_u8();
                        self.age_checks[off] = 0;
                        self.cold_checks[off] = 0;
                        stats.promoted_nursery_to_young += 1;
                    }
                }
                Generation::Young => {
                    if sv_cold {
                        self.cold_checks[off] = self.cold_checks[off].saturating_add(1);
                    } else {
                        self.cold_checks[off] = 0;
                    }
                    let cc = self.cold_checks[off] as usize;
                    stats.cold_hist[1][cc.min(COLD_BUCKETS - 1)] += 1;
                    stats.eligible_demote_young += (cc >= 8) as usize;
                    stats.eligible_promote_young +=
                        (self.age_checks[off] >= 16 && !sv_cold) as usize;
                    if self.cold_checks[off] >= 8 {
                        self.generation[off] = Generation::Nursery.to_u8();
                        self.age_checks[off] = 0;
                        self.cold_checks[off] = 0;
                        stats.demoted_young_to_nursery += 1;
                    } else if self.age_checks[off] >= 16 && !sv_cold {
                        self.generation[off] = Generation::Tenured.to_u8();
                        self.age_checks[off] = 0;
                        self.cold_checks[off] = 0;
                        stats.promoted_young_to_tenured += 1;
                    }
                }
                Generation::Tenured => {
                    if sv_cold {
                        self.cold_checks[off] = self.cold_checks[off].saturating_add(1);
                    } else {
                        self.cold_checks[off] = 0;
                    }
                    let cc = self.cold_checks[off] as usize;
                    stats.cold_hist[2][cc.min(COLD_BUCKETS - 1)] += 1;
                    stats.eligible_demote_tenured += (cc >= 16) as usize;
                    if self.cold_checks[off] >= 16 {
                        self.generation[off] = Generation::Young.to_u8();
                        self.age_checks[off] = 0;
                        self.cold_checks[off] = 0;
                        stats.demoted_tenured_to_young += 1;
                    }
                    // Tenured is never directly deleted.
                }
            }
        }

        // off -> row
        let mut off_row = vec![0u32; n];
        for r in 0..self.rows as usize {
            for off in self.csr.row_ptr[r] as usize..self.csr.row_ptr[r + 1] as usize {
                off_row[off] = r as u32;
            }
        }

        // ---- Phase 2: gather survivors carrying ALL aligned state.
        let mut coords: Vec<(u32, u32)> = Vec::new();
        let mut sval: Vec<f32> = Vec::new();
        let mut sm: Vec<f32> = Vec::new();
        let mut sv_arr: Vec<f32> = Vec::new();
        let mut sring: Vec<[f32; K]> = Vec::new();
        let mut sgen: Vec<u8> = Vec::new();
        let mut sage: Vec<u16> = Vec::new();
        let mut scond: Vec<u16> = Vec::new();
        let mut scold: Vec<u16> = Vec::new();
        let mut present = std::collections::HashSet::with_capacity(n);
        for off in 0..n {
            if delete[off] {
                continue;
            }
            let (rr, cc) = (off_row[off], self.csr.col_idx[off]);
            if present.insert((rr, cc)) {
                coords.push((rr, cc));
                sval.push(self.val[off]);
                sm.push(self.m[off]);
                sv_arr.push(self.v[off]);
                sring.push(self.ring[off]);
                sgen.push(self.generation[off]);
                sage.push(self.age_checks[off]);
                scond.push(self.condemned_checks[off]);
                scold.push(self.cold_checks[off]);
            }
        }
        let live_after_collect = coords.len();

        // ---- Phase 3: regrowth as a FRACTION of post-collection live. New coords are
        // Nursery with reset counters and zeroed optimizer/ring state.
        // Directive: "regrow per matrix as a fraction". If fraction is zero, skip regrow
        // entirely — the `.max(1)` floor breaks the test-driven "no regrow" case AND
        // conflates fraction=0 with fraction=tiny.
        let mut regrow = if regrow_fraction <= 0.0 {
            0
        } else {
            ((live_after_collect as f32 * regrow_fraction) as usize).max(1)
        };
        regrow = regrow.min(self.path_free_cells(&present));
        let std = 0.02
            / (live_after_collect.max(1) as f32 / (self.rows as f32 * self.cols as f32)).sqrt();
        let cands = if guided {
            self.guided_candidates(regrow, &present)
        } else {
            Vec::new()
        };
        let mut it = cands.into_iter();
        let mut added = 0;
        while added < regrow {
            let (r, c) = match it.next() {
                Some(rc) => rc,
                None => self.random_admission_candidate(rng),
            };
            if present.insert((r, c)) {
                coords.push((r, c));
                sval.push(rng.next_normal() * std * 0.1);
                sm.push(0.0);
                sv_arr.push(0.0);
                sring.push([LOG_FLOOR; K]);
                sgen.push(Generation::Nursery.to_u8());
                sage.push(0);
                scold.push(0);
                scond.push(0);
                added += 1;
            }
        }
        stats.allocated = added;

        // ---- Phase 4: rebuild CSR and permute ALL aligned state arrays consistently.
        let (csr, order) = Csr::from_coords(self.rows, self.cols, &coords);
        let nn = csr.nnz();
        let (mut val, mut m, mut v) = (vec![0f32; nn], vec![0f32; nn], vec![0f32; nn]);
        let mut ring = vec![[LOG_FLOOR; K]; nn];
        let mut generation = vec![Generation::Young.to_u8(); nn];
        let mut age_checks = vec![0u16; nn];
        let mut cold_checks = vec![0u16; nn];
        let mut condemned_checks = vec![0u16; nn];
        for (new_off, &old) in order.iter().enumerate() {
            val[new_off] = sval[old];
            m[new_off] = sm[old];
            v[new_off] = sv_arr[old];
            ring[new_off] = sring[old];
            generation[new_off] = sgen[old];
            age_checks[new_off] = sage[old];
            cold_checks[new_off] = scold[old];
            condemned_checks[new_off] = scond[old];
        }
        self.csr = csr;
        self.adjoint = BlockedAdjointView::from_csr(&self.csr);
        self.val = val;
        self.m = m;
        self.v = v;
        self.ring = ring;
        self.generation = generation;
        self.age_checks = age_checks;
        self.cold_checks = cold_checks;
        self.condemned_checks = condemned_checks;
        self.grad = vec![0.0; nn];
        self.path_admission_tiles = None;

        stats.live_after = nn;
        // Population accounting AFTER all transitions and rebuild.
        for &g in &self.generation {
            match Generation::from_u8(g) {
                Generation::Nursery => stats.nursery_after += 1,
                Generation::Young => stats.young_after += 1,
                Generation::Tenured => stats.tenured_after += 1,
            }
        }
        stats.check_invariants();
        stats
    }

    /// G2: persistent rank-normalized CML keep-score retirement with generational
    /// hysteresis and bounded churn. Retirement evidence is a RELATIONAL low keep-score
    /// rank within THIS matrix (G1 telemetry proved the absolute √v̂<cold_v gate is
    /// structurally dead at this scale). Promotion + the G1 absolute-gate telemetry are
    /// preserved unchanged for cross-arm comparison.
    ///
    /// Cold entry is EXACT bottom-q rank membership (not a scalar keep<cutoff, which cannot
    /// implement bottom-q under ties). Coordinates are ranked by (keep_score, stable key),
    /// the stable key = Keccak(matrix_id,row,col) so ties resolve identically across CSR
    /// rebuilds / iteration order / threads. A coord is rank-cold iff its matrix-wide rank
    /// is below ceil(q_gen · n):
    ///   Nursery: rank < ceil(q_nursery·n) AND |w| < theta_dead → delete after nursery_persist
    ///   Young  : rank < ceil(q_young·n)                        → demote  after young_persist
    ///   Tenured: rank < ceil(q_tenured·n)                      → demote  after tenured_persist
    /// Quantile VALUES are used only for telemetry and the hysteresis exit (keep > 2·Q).
    /// Persistence accrues for every rank-cold coord BEFORE churn caps. When a cap binds,
    /// the LOWEST-RANKED persistent-eligible coords are retired. NOT a top-k density budget.
    /// G2 wrapper: retirement + regrowth as a fixed fraction of live (positive feedback).
    #[allow(clippy::too_many_arguments)]
    pub fn collect_generational_g2(
        &mut self,
        matrix_id: u64,
        theta_dead: f32,
        eps: f32,
        q_nursery: f32,
        q_young: f32,
        q_tenured: f32,
        nursery_persist: u16,
        young_persist: u16,
        tenured_persist: u16,
        cap_del_frac: f32,
        cap_demy_frac: f32,
        cap_demt_frac: f32,
        regrow_fraction: f32,
        guided: bool,
        rng: &mut Rng,
    ) -> CollectionStats {
        self.collect_core(
            matrix_id,
            theta_dead,
            eps,
            q_nursery,
            q_young,
            q_tenured,
            nursery_persist,
            young_persist,
            tenured_persist,
            cap_del_frac,
            cap_demy_frac,
            cap_demt_frac,
            AllocPolicy::Fraction(regrow_fraction),
            guided,
            rng,
        )
    }

    /// G3 wrapper: elastically density-biased admission hardening + retirement pressure.
    #[allow(clippy::too_many_arguments)]
    pub fn collect_generational_g3(
        &mut self,
        matrix_id: u64,
        theta_dead: f32,
        eps: f32,
        q_nursery: f32,
        q_young: f32,
        q_tenured: f32,
        nursery_persist: u16,
        young_persist: u16,
        tenured_persist: u16,
        cap_del_frac: f32,
        cap_demy_frac: f32,
        cap_demt_frac: f32,
        elastic: AllocPolicy,
        guided: bool,
        rng: &mut Rng,
    ) -> CollectionStats {
        self.collect_core(
            matrix_id,
            theta_dead,
            eps,
            q_nursery,
            q_young,
            q_tenured,
            nursery_persist,
            young_persist,
            tenured_persist,
            cap_del_frac,
            cap_demy_frac,
            cap_demt_frac,
            elastic,
            guided,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_core(
        &mut self,
        matrix_id: u64,
        theta_dead: f32,
        eps: f32,
        q_nursery: f32,
        q_young: f32,
        q_tenured: f32,
        nursery_persist: u16,
        young_persist: u16,
        tenured_persist: u16,
        cap_del_frac: f32,
        cap_demy_frac: f32,
        cap_demt_frac: f32,
        alloc_policy: AllocPolicy,
        guided: bool,
        rng: &mut Rng,
    ) -> CollectionStats {
        let n = self.nnz();
        let mut stats = CollectionStats::default();
        stats.ambient = (self.rows as usize) * (self.cols as usize);
        stats.live_before = n;
        stats.n_matrices = 1;
        if self.generation.len() != n {
            self.generation = vec![Generation::Young.to_u8(); n];
        }
        if self.age_checks.len() != n {
            self.age_checks = vec![0; n];
        }
        if self.cold_checks.len() != n {
            self.cold_checks = vec![0; n];
        }

        // off -> row (needed up front for stable keys)
        let mut off_row = vec![0u32; n];
        for r in 0..self.rows as usize {
            for off in self.csr.row_ptr[r] as usize..self.csr.row_ptr[r + 1] as usize {
                off_row[off] = r as u32;
            }
        }

        // Frozen pre-collection keep-scores + offset-independent stable keys.
        let keep: Vec<f32> = (0..n).map(|off| self.keep_score(off, eps)).collect();
        let key: Vec<u64> = (0..n)
            .map(|off| stable_coord_key(matrix_id, off_row[off], self.csr.col_idx[off]))
            .collect();

        // ---- Elastic density pressure (G3). Computed from PRE-collection density; scales
        // admission down and retirement up continuously above the preferred sparse regime.
        // Fraction (G2) has no pressure ⇒ scales are exactly 1.
        let cur_density = if stats.ambient > 0 {
            n as f32 / stats.ambient as f32
        } else {
            0.0
        };
        let (adm_scale, ret_scale) = match alloc_policy {
            AllocPolicy::Fraction(_) => (1.0f32, 1.0f32),
            AllocPolicy::Elastic {
                preferred_density,
                kappa,
                tau,
                p,
                beta,
                gamma,
                ..
            }
            | AllocPolicy::Deficit {
                preferred_density,
                kappa,
                tau,
                p,
                beta,
                gamma,
                ..
            } => {
                let e = (cur_density.max(1e-12) / preferred_density.max(1e-12)).ln();
                // clamp keeps exp(±·pressure) finite; deep in the dense regime the scales
                // already saturate (adm→0, ret→large) so the ceiling changes no behavior.
                let pressure = (kappa * softplus(e / tau).powf(p)).min(60.0);
                stats.density_err = e as f64;
                stats.pressure = pressure as f64;
                let a = (-beta * pressure).exp();
                let r = (gamma * pressure).exp();
                stats.adm_scale = a as f64;
                stats.ret_scale = r as f64;
                (a, r)
            }
        };

        // Exact rank by (keep, stable key). rank[off] ∈ [0,n); deterministic under ties.
        let rank = rank_by_keep(&keep, &key);
        // Per-generation exact cold-count thresholds: ceil(q·ret_scale·n) lowest-ranked.
        // ret_scale ≥ 1 above preferred density widens the cold band (stronger retirement
        // eligibility); q is clamped so it never exceeds a sane fraction of live.
        let ceil_cnt = |q: f32| (((q * ret_scale).clamp(0.0, 0.5) * n as f32).ceil()) as usize;
        let (cnt_n, cnt_y, cnt_t) = (ceil_cnt(q_nursery), ceil_cnt(q_young), ceil_cnt(q_tenured));
        // Hysteresis EXIT counts, rank-consistent with entry (analog of "2× entry quantile"):
        // once accruing, a coord resets only when its rank rises above 2× the entry count.
        // This must scale WITH the entry (both via ret_scale) or the widened cold band flaps.
        let exit_cnt = |c: usize| (2 * c).min(n);
        let (xcnt_n, xcnt_y, xcnt_t) = (exit_cnt(cnt_n), exit_cnt(cnt_y), exit_cnt(cnt_t));

        // per-generation keep quantiles for telemetry (plot #4)
        for (gi, gtag) in [Generation::Nursery, Generation::Young, Generation::Tenured]
            .iter()
            .enumerate()
        {
            let mut gk: Vec<f32> = (0..n)
                .filter(|&o| self.generation[o] == gtag.to_u8())
                .map(|o| keep[o])
                .collect();
            gk.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            stats.keepq_by_gen[gi] = [
                quantile_sorted(&gk, 0.01),
                quantile_sorted(&gk, 0.05),
                quantile_sorted(&gk, 0.10),
                quantile_sorted(&gk, 0.50),
                quantile_sorted(&gk, 0.90),
            ];
        }

        // ---- Phase 1: age, update cold_checks (hysteresis), preserve G1 gate telemetry,
        // gather persistent-eligible retirement candidates as (off, rank) for deterministic
        // lowest-ranked cap selection.
        let mut del_cand: Vec<(usize, usize)> = Vec::new();
        let mut demy_cand: Vec<(usize, usize)> = Vec::new();
        let mut demt_cand: Vec<(usize, usize)> = Vec::new();
        for off in 0..n {
            let g0 = self.generation[off];
            stats.nursery_before += (g0 == Generation::Nursery.to_u8()) as usize;
            stats.young_before += (g0 == Generation::Young.to_u8()) as usize;
            stats.tenured_before += (g0 == Generation::Tenured.to_u8()) as usize;
            self.age_checks[off] = self.age_checks[off].saturating_add(1);
            let sv = self.sqrt_vhat(off);
            let w_abs = self.val[off].abs();
            // G1 absolute-gate telemetry preserved (cold_v = 1e-5) for cross-arm comparison
            let gi = g0 as usize;
            stats.gate_mag_cold[gi] += (w_abs < theta_dead) as usize;
            stats.gate_contrib_cold[gi] += (sv < 1e-5) as usize;
            stats.gate_both_cold[gi] += (w_abs < theta_dead && sv < 1e-5) as usize;
            // EXACT rank-cold membership + rank-consistent hysteresis exit.
            let (rank_cold, warm_exit) = match Generation::from_u8(g0) {
                Generation::Nursery => {
                    (rank[off] < cnt_n && w_abs < theta_dead, rank[off] >= xcnt_n)
                }
                Generation::Young => (rank[off] < cnt_y, rank[off] >= xcnt_y),
                Generation::Tenured => (rank[off] < cnt_t, rank[off] >= xcnt_t),
            };
            self.cold_checks[off] = hysteresis_step(self.cold_checks[off], rank_cold, warm_exit);
            let cc = self.cold_checks[off] as usize;
            stats.cold_hist[gi][cc.min(COLD_BUCKETS - 1)] += 1;
            match Generation::from_u8(g0) {
                Generation::Nursery => {
                    if self.cold_checks[off] >= nursery_persist {
                        stats.eligible_delete_nursery += 1;
                        del_cand.push((off, rank[off]));
                    }
                }
                Generation::Young => {
                    if self.cold_checks[off] >= young_persist {
                        stats.eligible_demote_young += 1;
                        demy_cand.push((off, rank[off]));
                    }
                    stats.eligible_promote_young +=
                        (self.age_checks[off] >= 16 && sv >= 1e-5) as usize;
                }
                Generation::Tenured => {
                    if self.cold_checks[off] >= tenured_persist {
                        stats.eligible_demote_tenured += 1;
                        demt_cand.push((off, rank[off]));
                    }
                }
            }
        }

        // ---- Phase 1b: bounded churn — retire LOWEST-RANKED eligible up to the per-kind cap.
        // Caps scale UP with ret_scale (retirement pushes harder above preferred density).
        let cap = |frac: f32| ((n as f32) * (frac * ret_scale)) as usize;
        let pick = |mut v: Vec<(usize, usize)>, k: usize| -> Vec<usize> {
            v.sort_by_key(|&(_, r)| r);
            v.into_iter().take(k).map(|(o, _)| o).collect()
        };
        let del_set = pick(del_cand, cap(cap_del_frac));
        let demy_set = pick(demy_cand, cap(cap_demy_frac));
        let demt_set = pick(demt_cand, cap(cap_demt_frac));

        let mut delete = vec![false; n];
        for &off in &del_set {
            delete[off] = true;
            stats.deleted_nursery += 1;
        }
        for &off in &demy_set {
            self.generation[off] = Generation::Nursery.to_u8();
            self.age_checks[off] = 0;
            self.cold_checks[off] = 0;
            stats.demoted_young_to_nursery += 1;
        }
        for &off in &demt_set {
            self.generation[off] = Generation::Young.to_u8();
            self.age_checks[off] = 0;
            self.cold_checks[off] = 0;
            stats.demoted_tenured_to_young += 1;
        }

        // ---- Phase 1c: promotions for NON-retired coords (warm advancement; unchanged).

        // ---- Phase 1c (G5): budget-driven reap — deficit-driven DEATHS, dual of
        // Deficit admission. Without it the death flow is gated behind
        // demote -> shrink -> theta_dead and starves (armA: delete_n 80k -> 5.4k
        // while density stalled 3.4% vs target 2.0%). Newborns are exempt until
        // they have had reap_grace checks to learn.
        if let AllocPolicy::Deficit {
            preferred_density,
            reap_grace,
            reap_rate,
            reap_cap,
            k_evict,
            ..
        } = alloc_policy
        {
            if reap_rate > 0.0 {
                // ---- Evict pass (G6): a condemned coord dies once it has carried the
                // boost for k_evict events, or as soon as it is already an empty husk.
                if k_evict > 0 {
                    // Rerank-before-eviction (Carter): expiry is a hearing, not a
                    // sentence. Judge by GLIDE-INVARIANT contribution — ring gradient
                    // energy (g = delta*x is w-independent for a linear map), never by
                    // keep-score, whose |w| factor the glide itself dragged down (a
                    // self-fulfilling conviction). Still in the bottom-|condemned|
                    // energy band => evict. Climbed out => pardon: flag cleared, weight
                    // regrows from wherever the fight left it, with an amnesty of
                    // k_evict collections so magnitude-based marking cannot instantly
                    // re-condemn the recovering coord. Amnesty is encoded in the high
                    // bit of condemned_checks: 0x8000 + rounds_left. Zero new arrays.
                    let cond_count = (0..n)
                        .filter(|&o| {
                            !delete[o]
                                && self.condemned_checks[o] > 0
                                && self.condemned_checks[o] < 0x8000
                        })
                        .count();
                    let energy_thresh = if cond_count > 0 && cond_count < n {
                        let mut e: Vec<f32> = (0..n)
                            .filter(|&o| !delete[o])
                            .map(|o| self.log_vhat(o))
                            .collect();
                        let k = cond_count.min(e.len() - 1);
                        e.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap());
                        e[k]
                    } else {
                        f32::NEG_INFINITY
                    };
                    for o in 0..n {
                        if delete[o] {
                            continue;
                        }
                        let c = self.condemned_checks[o];
                        if c == 0 {
                            continue;
                        }
                        if c >= 0x8000 {
                            // amnesty countdown
                            self.condemned_checks[o] = if c > 0x8000 { c - 1 } else { 0 };
                        } else if c >= k_evict {
                            if self.log_vhat(o) < energy_thresh {
                                delete[o] = true; // still failing after the
                                stats.reaped += 1; // warmed transfer: evict
                            } else {
                                self.condemned_checks[o] = 0x8000 + k_evict; // pardoned
                                stats.pardoned += 1;
                            }
                        } else {
                            self.condemned_checks[o] = c + 1;
                        }
                    }
                }
                // ---- Mark pass: surplus-driven, lowest keep-score, old or new alike,
                // but only after the warmup phase (age_checks >= reap_grace).
                let ambient = (self.rows as f32) * (self.cols as f32);
                let target = preferred_density * ambient;
                let live_now = n - delete.iter().filter(|&&d| d).count();
                let surplus = live_now as f32 - target;
                if surplus > 0.0 {
                    let want = ((surplus * reap_rate).ceil() as usize)
                        .min(((n as f32) * reap_cap) as usize);
                    let mut cand: Vec<(usize, usize)> = (0..n)
                        .filter(|&o| {
                            !delete[o]
                                && self.condemned_checks[o] == 0
                                && self.age_checks[o] >= reap_grace
                        })
                        .map(|o| (o, rank[o]))
                        .collect();
                    cand.sort_by_key(|&(_, r)| r);
                    for &(o, _) in cand.iter().take(want) {
                        if k_evict == 0 {
                            delete[o] = true; // G5: instant reap
                            stats.reaped += 1;
                        } else {
                            self.condemned_checks[o] = 1; // G6: evacuate first
                            stats.condemned_marked += 1;
                        }
                    }
                }
            }
        }

        for off in 0..n {
            if delete[off] {
                continue;
            }
            let g0 = self.generation[off];
            let sv = self.sqrt_vhat(off);
            let w_abs = self.val[off].abs();
            match Generation::from_u8(g0) {
                Generation::Nursery => {
                    if self.age_checks[off] >= 4 && w_abs >= theta_dead && sv >= 1e-5 {
                        self.generation[off] = Generation::Young.to_u8();
                        self.age_checks[off] = 0;
                        self.cold_checks[off] = 0;
                        stats.promoted_nursery_to_young += 1;
                    }
                }
                Generation::Young => {
                    if self.age_checks[off] >= 16 && sv >= 1e-5 {
                        self.generation[off] = Generation::Tenured.to_u8();
                        self.age_checks[off] = 0;
                        self.cold_checks[off] = 0;
                        stats.promoted_young_to_tenured += 1;
                    }
                }
                Generation::Tenured => {}
            }
        }

        // off -> row
        let mut off_row = vec![0u32; n];
        for r in 0..self.rows as usize {
            for off in self.csr.row_ptr[r] as usize..self.csr.row_ptr[r + 1] as usize {
                off_row[off] = r as u32;
            }
        }

        // ---- Phase 2: gather survivors carrying ALL aligned state.
        let mut coords: Vec<(u32, u32)> = Vec::new();
        let mut sval: Vec<f32> = Vec::new();
        let mut sm: Vec<f32> = Vec::new();
        let mut sv_arr: Vec<f32> = Vec::new();
        let mut sring: Vec<[f32; K]> = Vec::new();
        let mut sgen: Vec<u8> = Vec::new();
        let mut sage: Vec<u16> = Vec::new();
        let mut scond: Vec<u16> = Vec::new();
        let mut scold: Vec<u16> = Vec::new();
        let mut present = std::collections::HashSet::with_capacity(n);
        for off in 0..n {
            if delete[off] {
                continue;
            }
            let (rr, cc) = (off_row[off], self.csr.col_idx[off]);
            if present.insert((rr, cc)) {
                coords.push((rr, cc));
                sval.push(self.val[off]);
                sm.push(self.m[off]);
                sv_arr.push(self.v[off]);
                sring.push(self.ring[off]);
                sgen.push(self.generation[off]);
                sage.push(self.age_checks[off]);
                scond.push(self.condemned_checks[off]);
                scold.push(self.cold_checks[off]);
            }
        }
        let live_after_collect = coords.len();

        // ---- Phase 3: admission count per policy. New coords → Nursery.
        //   G2 Fraction: alloc ∝ live (positive feedback).
        //   G3 Elastic: base = replace_frac·retired + explore_frac·ambient (retirement flow +
        //   fixed ambient-opportunity exploration; NOT ∝ live), softened by admission_scale.
        //   retired = live-reducing retirements (nursery deletions; demotions don't cut live).
        let retired = stats.deleted_nursery;
        let mut regrow = match alloc_policy {
            AllocPolicy::Fraction(frac) => {
                if frac <= 0.0 {
                    0
                } else {
                    ((live_after_collect as f32 * frac) as usize).max(1)
                }
            }
            AllocPolicy::Elastic {
                explore_frac,
                replace_frac,
                ..
            } => {
                let ambient = (self.rows as f32) * (self.cols as f32);
                let base = replace_frac * retired as f32 + explore_frac * ambient;
                let requested = base * adm_scale; // elastic soft admission hardening
                stats.requested_alloc = requested.round() as usize;
                requested.round().max(0.0) as usize
            }
            AllocPolicy::Deficit {
                preferred_density,
                explore_live_frac,
                replace_frac,
                fill_rate,
                ..
            } => {
                let ambient = (self.rows as f32) * (self.cols as f32);
                let target = preferred_density * ambient;
                let deficit = (target - live_after_collect as f32).max(0.0);
                let base = replace_frac * retired as f32
                    + fill_rate * deficit
                    + explore_live_frac * live_after_collect as f32;
                let requested = base * adm_scale; // same soft hardening above knee
                stats.requested_alloc = requested.round() as usize;
                requested.round().max(0.0) as usize
            }
        };
        // Safety: never request more coords than free ambient cells (else the insert loop
        // below cannot terminate). Not a top-k density budget — just physical availability.
        let free_cells = stats.ambient.saturating_sub(live_after_collect);
        if regrow > free_cells {
            regrow = free_cells;
        }
        regrow = regrow.min(self.path_free_cells(&present));
        let std = 0.02
            / (live_after_collect.max(1) as f32 / (self.rows as f32 * self.cols as f32)).sqrt();
        let cands = if guided {
            self.guided_candidates(regrow, &present)
        } else {
            Vec::new()
        };
        let mut it = cands.into_iter();
        let mut added = 0;
        while added < regrow {
            let (r, c) = match it.next() {
                Some(rc) => rc,
                None => self.random_admission_candidate(rng),
            };
            if present.insert((r, c)) {
                coords.push((r, c));
                sval.push(rng.next_normal() * std * 0.1);
                sm.push(0.0);
                sv_arr.push(0.0);
                sring.push([LOG_FLOOR; K]);
                sgen.push(Generation::Nursery.to_u8());
                sage.push(0);
                scold.push(0);
                scond.push(0);
                added += 1;
            }
        }
        stats.allocated = added;

        // ---- Phase 4: rebuild CSR + permute ALL aligned state consistently.
        let (csr, order) = Csr::from_coords(self.rows, self.cols, &coords);
        let nn = csr.nnz();
        let (mut val, mut m, mut v) = (vec![0f32; nn], vec![0f32; nn], vec![0f32; nn]);
        let mut ring = vec![[LOG_FLOOR; K]; nn];
        let mut generation = vec![Generation::Young.to_u8(); nn];
        let mut age_checks = vec![0u16; nn];
        let mut cold_checks = vec![0u16; nn];
        let mut condemned_checks = vec![0u16; nn];
        for (new_off, &old) in order.iter().enumerate() {
            val[new_off] = sval[old];
            m[new_off] = sm[old];
            v[new_off] = sv_arr[old];
            ring[new_off] = sring[old];
            generation[new_off] = sgen[old];
            age_checks[new_off] = sage[old];
            cold_checks[new_off] = scold[old];
            condemned_checks[new_off] = scond[old];
        }
        self.csr = csr;
        self.adjoint = BlockedAdjointView::from_csr(&self.csr);
        self.val = val;
        self.m = m;
        self.v = v;
        self.ring = ring;
        self.generation = generation;
        self.age_checks = age_checks;
        self.cold_checks = cold_checks;
        self.condemned_checks = condemned_checks;
        self.grad = vec![0.0; nn];
        self.path_admission_tiles = None;

        stats.live_after = nn;
        for &g in &self.generation {
            match Generation::from_u8(g) {
                Generation::Nursery => stats.nursery_after += 1,
                Generation::Young => stats.young_after += 1,
                Generation::Tenured => stats.tenured_after += 1,
            }
        }
        stats.check_invariants();
        stats
    }

    /// v6 layout: adds generation/age_checks/cold_checks after side_col.
    pub fn save(&self, w: &mut impl Write) {
        wsc(w, self.rows as u64);
        wsc(w, self.cols as u64);
        wsc(w, self.head as u64);
        wu32(w, &self.csr.row_ptr);
        wu32(w, &self.csr.col_idx);
        wf32(w, &self.val);
        wf32(w, &self.m);
        wf32(w, &self.v);
        let ring: Vec<f32> = self.ring.iter().flatten().copied().collect();
        wf32(w, &ring);
        wf32(w, &self.side_row);
        wf32(w, &self.side_col);
        // G1 (v6 addition): three per-coordinate generational arrays.
        let n = self.csr.nnz();
        // generation as u8 -> pack as u32 array to reuse wu32
        let gen32: Vec<u32> = self.generation.iter().map(|&g| g as u32).collect();
        wu32(w, &gen32);
        let age32: Vec<u32> = self.age_checks.iter().map(|&a| a as u32).collect();
        let cold32: Vec<u32> = self.cold_checks.iter().map(|&c| c as u32).collect();
        wu32(w, &age32);
        wu32(w, &cold32);
        let cond32: Vec<u32> = self.condemned_checks.iter().map(|&c| c as u32).collect();
        wu32(w, &cond32); // v7 (G6)
        assert_eq!(gen32.len(), n);
        assert_eq!(age32.len(), n);
        assert_eq!(cold32.len(), n);
    }
    pub fn load_into(&mut self, r: &mut impl Read) {
        self.rows = rsc(r) as u32;
        self.cols = rsc(r) as u32;
        self.head = rsc(r) as usize;
        let row_ptr = ru32(r);
        let col_idx = ru32(r);
        self.csr = Csr {
            rows: self.rows,
            cols: self.cols,
            row_ptr,
            col_idx,
        };
        self.adjoint = BlockedAdjointView::from_csr(&self.csr);
        self.val = rf32(r);
        self.m = rf32(r);
        self.v = rf32(r);
        let ring = rf32(r);
        self.ring = ring.chunks(K).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        self.side_row = rf32(r);
        self.side_col = rf32(r);
        // G1: read the three new arrays; kind check in ckpt.rs prevents loading v5.
        let gen32 = ru32(r);
        self.generation = gen32.iter().map(|&g| g as u8).collect();
        let age32 = ru32(r);
        self.age_checks = age32.iter().map(|&a| a as u16).collect();
        let cold32 = ru32(r);
        self.cold_checks = cold32.iter().map(|&c| c as u16).collect();
        self.condemned_checks = ru32(r).iter().map(|&c| c as u16).collect();
        self.path_admission_tiles = None;
        self.grad = vec![0.0; self.csr.nnz()];
    }

    /// y[row] += sum over live (row,col) of  w * x[col].   Ambient never touched.
    pub fn forward_add(&self, x: &[f32], y: &mut [f32]) {
        for r in 0..self.rows as usize {
            let (lo, hi) = (
                self.csr.row_ptr[r] as usize,
                self.csr.row_ptr[r + 1] as usize,
            );
            let mut acc = 0.0f32;
            for off in lo..hi {
                acc += self.val[off] * x[self.csr.col_idx[off] as usize];
            }
            y[r] += acc;
        }
    }

    /// Apply the same sparse operator to a whole physical token panel. The
    /// support remains scalar CSR; only the activation traversal is blocked.
    pub fn forward_panel(
        &self,
        input: crate::dense_kernels::PanelRead<'_>,
        mut output: crate::dense_kernels::PanelSum<'_>,
    ) {
        assert_eq!(input.features(), self.cols as usize);
        assert_eq!(output.features(), self.rows as usize);
        assert_eq!(input.logical_tokens(), output.logical_tokens());
        assert_eq!(input.physical_tokens(), output.physical_tokens());
        for row in 0..self.rows as usize {
            let (lo, hi) = (
                self.csr.row_ptr[row] as usize,
                self.csr.row_ptr[row + 1] as usize,
            );
            let mut off = lo;
            while off + 4 <= hi {
                let columns = [
                    self.csr.col_idx[off] as usize,
                    self.csr.col_idx[off + 1] as usize,
                    self.csr.col_idx[off + 2] as usize,
                    self.csr.col_idx[off + 3] as usize,
                ];
                output.add_scaled4(
                    row,
                    [
                        self.val[off],
                        self.val[off + 1],
                        self.val[off + 2],
                        self.val[off + 3],
                    ],
                    std::array::from_fn(|lane| input.feature(columns[lane])),
                );
                off += 4;
            }
            for off in off..hi {
                let column = self.csr.col_idx[off] as usize;
                output.add_scaled(row, self.val[off], input.feature(column));
            }
        }
    }

    /// Side-energy EMAs are proposal state for CML regrowth only. Plain
    /// optimizer runs disable them rather than paying a dense token sweep per
    /// sparse projection.
    pub fn set_side_energy_tracking(&mut self, enabled: bool) {
        self.track_side_energy = enabled;
    }

    /// Given dy (len rows), fill self.grad[off] = dy[row]*x[col] and accumulate
    /// dx[col] += w*dy[row]. Returns nothing; dx is the caller's buffer.
    pub fn zero_grad(&mut self) {
        for g in self.grad.iter_mut() {
            *g = 0.0;
        }
        self.ensure_mb();
        for g in self.g2acc.iter_mut() {
            *g = 0.0;
        }
    }
    /// Keep the minibatch scratch buffers sized to nnz (they survive CSR rebuilds lazily).
    fn ensure_mb(&mut self) {
        let n = self.nnz();
        if self.g2acc.len() != n {
            self.g2acc = vec![0.0; n];
        }
        if self.gprev.len() != n {
            self.gprev = vec![0.0; n];
        }
    }
    /// Snapshot the accumulated grad before an example, so the next example's per-coord g_b
    /// can be recovered by difference (grad − gprev). Needed because `loss_and_grad`
    /// accumulates into `grad` and we must NOT lose the running Σg while isolating g_b² .
    pub fn mb_snapshot(&mut self) {
        self.ensure_mb();
        self.gprev.copy_from_slice(&self.grad);
    }
    /// After an example: g2acc += (grad − gprev)²  = this example's g_b²  (data-only).
    pub fn mb_accum(&mut self) {
        for off in 0..self.nnz() {
            let gb = self.grad[off] - self.gprev[off];
            self.g2acc[off] += gb * gb;
        }
    }
    /// Finalize a minibatch of `b` examples: optimizer_grad = Σg/b (in `grad`);
    /// contribution_event = Σg²/b (in `g2acc`). Normalizing by b keeps lr/λ semantics
    /// invariant to --batch. square(mean g) ≠ mean(g²): the ring gets the latter.
    pub fn mb_finalize(&mut self, b: f32) {
        let inv = 1.0 / b;
        for off in 0..self.nnz() {
            self.grad[off] *= inv;
            self.g2acc[off] *= inv;
        }
    }
    /// Scale only the optimizer gradient when contribution tracking/CML is disabled.
    pub fn mb_finalize_grad_only(&mut self, b: f32) {
        let inv = 1.0 / b;
        for gradient in &mut self.grad {
            *gradient *= inv;
        }
        self.g2acc.fill(0.0);
    }
    pub fn grad_ref(&self) -> &[f32] {
        &self.grad
    }

    pub fn backward(&mut self, x: &[f32], dy: &[f32], dx: &mut [f32]) {
        for r in 0..self.rows as usize {
            let d = dy[r];
            let (lo, hi) = (
                self.csr.row_ptr[r] as usize,
                self.csr.row_ptr[r + 1] as usize,
            );
            for off in lo..hi {
                let c = self.csr.col_idx[off] as usize;
                self.grad[off] += d * x[c]; // accumulate over sequence positions
                dx[c] += self.val[off] * d;
            }
            if self.track_side_energy {
                // CML2 separable side energy: output-adjoint delta_i^2 (EMA)
                self.side_row[r] = 0.9 * self.side_row[r] + 0.1 * d * d;
            }
        }
        if self.track_side_energy {
            // input side energy x_j^2 (EMA) — the other factor of G_ij = delta_i * x_j
            for c in 0..self.cols as usize {
                self.side_col[c] = 0.9 * self.side_col[c] + 0.1 * x[c] * x[c];
            }
        }
    }

    /// Panel adjoint for [`Self::forward_panel`]. Gradient reduction includes
    /// only logical tokens because the physical edge is zero-filled. Side
    /// energy keeps the scalar trainer's exact chronological EMA recurrence.
    pub fn backward_panel(
        &mut self,
        input: crate::dense_kernels::PanelRead<'_>,
        output_adjoint: crate::dense_kernels::PanelRead<'_>,
        mut input_adjoint: crate::dense_kernels::PanelSum<'_>,
    ) {
        assert_eq!(input.features(), self.cols as usize);
        assert_eq!(output_adjoint.features(), self.rows as usize);
        assert_eq!(input_adjoint.features(), self.cols as usize);
        assert_eq!(input.logical_tokens(), output_adjoint.logical_tokens());
        assert_eq!(input.logical_tokens(), input_adjoint.logical_tokens());
        // Materialize the blocked payload once. Column-block-major traversal
        // bounds the `(x, dx)` working set; row-major order within a tile reuses
        // each `dy` panel across the tile's incident edges.
        self.adjoint.prepare_backward(&self.val);
        for tile in 0..self.adjoint.tile_ptr.len() - 1 {
            let lo = self.adjoint.tile_ptr[tile] as usize;
            let hi = self.adjoint.tile_ptr[tile + 1] as usize;
            for slot in lo..hi {
                let row = self.adjoint.row_idx[slot] as usize;
                let column = self.adjoint.col_idx[slot] as usize;
                self.adjoint.grad[slot] += input_adjoint.dot_axpy(
                    column,
                    self.adjoint.val[slot],
                    output_adjoint.feature(row),
                    input.feature(column),
                );
            }
        }
        self.adjoint.merge_grad_into(&mut self.grad);
        self.update_panel_side_energy(input, output_adjoint);
    }

    fn update_panel_side_energy(
        &mut self,
        input: crate::dense_kernels::PanelRead<'_>,
        output_adjoint: crate::dense_kernels::PanelRead<'_>,
    ) {
        if self.track_side_energy {
            for row in 0..self.rows as usize {
                let dy = output_adjoint.feature(row);
                for block in 0..dy.token_blocks() {
                    for &value in &dy.block(block)[..dy.valid_lanes(block)] {
                        self.side_row[row] = 0.9 * self.side_row[row] + 0.1 * value * value;
                    }
                }
            }
            for column in 0..self.cols as usize {
                let x = input.feature(column);
                for block in 0..x.token_blocks() {
                    for &value in &x.block(block)[..x.valid_lanes(block)] {
                        self.side_col[column] = 0.9 * self.side_col[column] + 0.1 * value * value;
                    }
                }
            }
        }
    }

    /// Gradient-guided regrowth candidates WITHOUT touching the ambient: the gradient
    /// separates as G_ij = delta_i * x_j, so the largest absent gradients live in the
    /// outer product of the top output-adjoint rows and top input cols. Return up to
    /// `want` fresh (row,col) not already live, ranked by side_row[r]*side_col[c].
    fn guided_candidates(
        &self,
        want: usize,
        present: &std::collections::HashSet<(u32, u32)>,
    ) -> Vec<(u32, u32)> {
        let p = (4 * want).min(self.rows as usize).max(1);
        let q = (4 * want).min(self.cols as usize).max(1);
        let mut rows: Vec<u32> = (0..self.rows).collect();
        rows.sort_by(|&a, &b| {
            self.side_row[b as usize]
                .partial_cmp(&self.side_row[a as usize])
                .unwrap()
        });
        rows.truncate(p);
        let mut cols: Vec<u32> = (0..self.cols).collect();
        cols.sort_by(|&a, &b| {
            self.side_col[b as usize]
                .partial_cmp(&self.side_col[a as usize])
                .unwrap()
        });
        cols.truncate(q);
        let mut cand: Vec<(f32, u32, u32)> = Vec::new();
        for &r in &rows {
            let br = self.side_row[r as usize];
            for &c in &cols {
                if self.path_allows(r, c) && !present.contains(&(r, c)) {
                    cand.push((br * self.side_col[c as usize], r, c));
                }
            }
        }
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        cand.into_iter()
            .take(want)
            .map(|(_, r, c)| (r, c))
            .collect()
    }

    /// Write the current per-coord gradient energy into the CML ring (fresh-write).
    /// Write ONE contribution event per optimizer step (not per example): the ring records
    /// log(contribution_event + floor) where contribution_event = mean_b(g_b²) = g2acc (after
    /// mb_finalize). This is data-only energy — the CML penalty gradient is NOT included
    /// (write_ring is called BEFORE add_penalty_grad in cml_pre_adam).
    pub fn write_ring(&mut self) {
        let pos = self.head % K;
        for off in 0..self.nnz() {
            self.ring[off][pos] = (self.g2acc[off] + (LOG_FLOOR as f32).exp()).ln();
        }
        self.head = self.head.wrapping_add(1);
    }

    /// Contribution estimate log(v_hat) via newest-aligned Hamming logsumexp.
    #[inline]
    fn log_vhat(&self, off: usize) -> f32 {
        let newest = (self.head + K - 1) % K; // last written slot
        let mut mx = f32::NEG_INFINITY;
        let mut terms = [0f32; K];
        for k in 0..K {
            let pos = (newest + K - k) % K; // k=0 -> newest
            let t = KERNEL[k].ln() + self.ring[off][pos];
            terms[k] = t;
            if t > mx {
                mx = t;
            }
        }
        let mut s = 0.0f32;
        for k in 0..K {
            s += (terms[k] - mx).exp();
        }
        mx + s.ln()
    }

    /// Adam update on the live weights. `lam*pen` gradient is folded in by the caller
    /// through `add_penalty_grad` before this call if desired.
    /// G6 log-domain evacuation (Carter: "log domain"): condemned coordinates follow
    /// a multiplicative glidepath  w <- sign(w)·|w|^(1-1/R)·theta^(1/R)  with R the
    /// remaining steps in their window — a geometric decay that lands exactly on
    /// theta_dead at expiry, recomputed each step from the CURRENT |w| so task
    /// gradients can fight back and the path self-corrects. lr-independent (kills
    /// the Adam sign-saturation that made additive L1 husk coords in one collection),
    /// no boost knob. The coordinate keeps computing while it fades — maximal time
    /// for the ridge to spread its mass into correlates.
    pub fn glide_condemned(&mut self, theta: f32, k_evict: u16, check_every: usize) {
        for off in 0..self.nnz() {
            let c = self.condemned_checks[off];
            if c == 0 || c >= 0x8000 {
                continue;
            } // free, or pardoned (amnesty)
            let w = self.val[off];
            let aw = w.abs();
            if aw <= theta {
                continue;
            } // already at the floor; expiry evicts
            let rem = ((k_evict.saturating_sub(c) as usize + 1) * check_every).max(1) as f32;
            let ratio = (theta / aw).powf(1.0 / rem); // per-step geometric factor
            self.val[off] = w * ratio;
        }
    }

    pub fn adam_step(&mut self, lr: f32, b1: f32, b2: f32, eps: f32, t: i32) {
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        for off in 0..self.nnz() {
            let g = self.grad[off];
            self.m[off] = b1 * self.m[off] + (1.0 - b1) * g;
            self.v[off] = b2 * self.v[off] + (1.0 - b2) * g * g;
            let mh = self.m[off] / bc1;
            let vh = self.v[off] / bc2;
            self.val[off] -= lr * mh / (vh.sqrt() + eps);
        }
    }

    /// G1 CML1 penalty with per-generation pressure. `a = pressure.for_generation(gen[off])`.
    ///
    /// Grad update:  grad[off] += lam * a * inv * w / huber
    /// Returned raw penalty: Σ_off  a * inv * huber(w)     (λ-FREE — critical invariant)
    ///
    /// Keeping λ out of the raw penalty preserves the RatioController contract:
    ///     ratio = λ · raw_pen / task_loss
    /// A λ inside raw_pen would create a hidden λ² loop and break the controller.
    pub fn add_penalty_grad(
        &mut self,
        lam: f32,
        pressure: GenerationPressure,
        eps: f32,
        inv_max: f32,
        delta: f32,
        evict_boost: f32,
        l2_spread: f32,
    ) -> f64 {
        let mut pen = 0.0f64;
        // G6 transfer window (Carter): while any coordinate in this matrix is
        // evacuating (condemned), the NON-condemned population carries a ridge term
        // scaled by the evacuating fraction. Ridge splits arriving mass across
        // correlated receivers where pure L1 would hoard it on one; the term
        // vanishes when no transfer is in progress, so steady state pays no tax.
        let n = self.nnz();
        let l2c = if l2_spread > 0.0 && n > 0 {
            let cond = self
                .condemned_checks
                .iter()
                .filter(|&&c| c > 0 && c < 0x8000)
                .count();
            l2_spread * (cond as f32) / (n as f32)
        } else {
            0.0
        };
        for off in 0..n {
            let mut a = pressure.for_generation(self.generation[off]);
            // G6: condemned coords are squeezed hard so their mass migrates into
            // correlated survivors/newborns before eviction (evacuate, then demolish).
            // The high-bit representation is an amnesty countdown, not condemnation.
            // Pardoned coordinates must receive ordinary pressure and may receive flow.
            let is_condemned =
                self.condemned_checks[off] > 0 && self.condemned_checks[off] < 0x8000;
            if is_condemned {
                a *= evict_boost;
            }
            let sqrt_v = (0.5 * self.log_vhat(off)).exp();
            let inv = (1.0 / (sqrt_v + eps)).min(inv_max);
            let w = self.val[off];
            let huber = (w * w + delta * delta).sqrt();
            self.grad[off] += lam * a * inv * w / huber;
            if l2c > 0.0 && !is_condemned {
                let w = self.val[off];
                self.grad[off] += lam * l2c * w; // ridge on receivers only
                pen += 0.5 * (l2c as f64) * (w as f64) * (w as f64); // λ-free raw
            }
            pen += (a * inv * huber) as f64;
        }
        pen
    }

    /// CML keep-score |w|*(sqrt(v_hat)+eps): high for load-bearing (high-contribution) axes.
    pub fn keep_score(&self, off: usize, eps: f32) -> f32 {
        let sqrt_v = (0.5 * self.log_vhat(off)).exp();
        self.val[off].abs() * (sqrt_v + eps)
    }

    /// Decimate to `target_live` by contribution keep-score, then regrow `n_regrow`
    /// fresh random ambient coords (search). Rebuilds the CSR layout + value arrays.
    /// This is the address churn — the only place the live index set changes.
    pub fn regrow_prune(
        &mut self,
        target_live: usize,
        n_regrow: usize,
        eps: f32,
        guided: bool,
        rng: &mut Rng,
    ) {
        let n = self.nnz();
        // rank survivors by keep-score
        let keep = (target_live.saturating_sub(n_regrow)).min(n);
        let mut idx: Vec<usize> = (0..n).collect();
        let scores: Vec<f32> = (0..n).map(|o| self.keep_score(o, eps)).collect();
        idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
        idx.truncate(keep);

        // gather survivor coords+state
        let mut coords: Vec<(u32, u32)> = Vec::with_capacity(target_live);
        let mut sval = Vec::with_capacity(target_live);
        let mut sm = Vec::with_capacity(target_live);
        let mut sv = Vec::with_capacity(target_live);
        let mut sring: Vec<[f32; K]> = Vec::with_capacity(target_live);
        let mut present = std::collections::HashSet::with_capacity(target_live * 2);
        for r in 0..self.rows as usize {
            let (lo, hi) = (
                self.csr.row_ptr[r] as usize,
                self.csr.row_ptr[r + 1] as usize,
            );
            for off in lo..hi {
                let _ = off;
            }
            let _ = (lo, hi);
        }
        // map off -> (row,col)
        let mut off_row = vec![0u32; n];
        for r in 0..self.rows as usize {
            for off in self.csr.row_ptr[r] as usize..self.csr.row_ptr[r + 1] as usize {
                off_row[off] = r as u32;
            }
        }
        let survivor: std::collections::HashSet<usize> = idx.iter().copied().collect();
        for off in 0..n {
            if survivor.contains(&off) {
                let (rr, cc) = (off_row[off], self.csr.col_idx[off]);
                if present.insert((rr, cc)) {
                    coords.push((rr, cc));
                    sval.push(self.val[off]);
                    sm.push(self.m[off]);
                    sv.push(self.v[off]);
                    sring.push(self.ring[off]);
                }
            }
        }
        // regrow fresh coords — GUIDED by separable side energy (delta_i * x_j), or random
        let std = 0.02
            / (target_live as f32 / (self.rows as f32 * self.cols as f32))
                .max(1e-9)
                .sqrt();
        if guided {
            let want = target_live.saturating_sub(coords.len());
            for (r, c) in self.guided_candidates(want, &present) {
                if present.insert((r, c)) {
                    coords.push((r, c));
                    sval.push(rng.next_normal() * std * 0.1);
                    sm.push(0.0);
                    sv.push(0.0);
                    sring.push([LOG_FLOOR; K]);
                }
            }
        }
        let mut tries = 0;
        while coords.len() < target_live && tries < target_live * 20 {
            tries += 1;
            let r = rng.uniform_below(self.rows as u64) as u32;
            let c = rng.uniform_below(self.cols as u64) as u32;
            if present.insert((r, c)) {
                coords.push((r, c));
                sval.push(rng.next_normal() * std * 0.1);
                sm.push(0.0);
                sv.push(0.0);
                sring.push([LOG_FLOOR; K]);
            }
        }
        // rebuild CSR in sorted order, permuting the state arrays to match
        let (csr, order) = Csr::from_coords(self.rows, self.cols, &coords);
        let nn = csr.nnz();
        let mut val = vec![0f32; nn];
        let mut m = vec![0f32; nn];
        let mut v = vec![0f32; nn];
        let mut ring = vec![[LOG_FLOOR; K]; nn];
        for (new_off, &old) in order.iter().enumerate() {
            val[new_off] = sval[old];
            m[new_off] = sm[old];
            v[new_off] = sv[old];
            ring[new_off] = sring[old];
        }
        self.csr = csr;
        self.adjoint = BlockedAdjointView::from_csr(&self.csr);
        self.val = val;
        self.m = m;
        self.v = v;
        self.ring = ring;
        self.grad = vec![0.0; nn];
        // G1: any coord path that survives a rebuild needs its generational state resized too
        self.generation = vec![Generation::Young.to_u8(); nn];
        self.age_checks = vec![0; nn];
        self.cold_checks = vec![0; nn];
    }
}

#[cfg(test)]
mod g1_tests {
    use super::*;

    #[test]
    fn feature_panel_matches_scalar_csr_at_prime_token_count() {
        const TOKENS: usize = 17;
        const ROWS: usize = 11;
        const COLS: usize = 13;

        let mut scalar = SparseMat::new_random(
            ROWS as u32,
            COLS as u32,
            47,
            0.3,
            &mut Rng::new(0x51ca_1ab1_e),
        );
        let mut panel = SparseMat::new_random(
            ROWS as u32,
            COLS as u32,
            47,
            0.3,
            &mut Rng::new(0x51ca_1ab1_e),
        );
        let input: Vec<Vec<f32>> = (0..TOKENS)
            .map(|token| {
                (0..COLS)
                    .map(|feature| ((token * 31 + feature * 17 + 3) as f32 * 0.019).sin())
                    .collect()
            })
            .collect();
        let output_adjoint: Vec<Vec<f32>> = (0..TOKENS)
            .map(|token| {
                (0..ROWS)
                    .map(|feature| ((token * 23 + feature * 29 + 5) as f32 * 0.013).cos())
                    .collect()
            })
            .collect();

        scalar.zero_grad();
        let mut scalar_output = vec![vec![0.0; ROWS]; TOKENS];
        for token in 0..TOKENS {
            scalar.forward_add(&input[token], &mut scalar_output[token]);
        }
        let mut scalar_input_adjoint = vec![vec![0.0; COLS]; TOKENS];
        for token in 0..TOKENS {
            scalar.backward(
                &input[token],
                &output_adjoint[token],
                &mut scalar_input_adjoint[token],
            );
        }

        panel.zero_grad();
        let input_matrix =
            crate::dense_kernels::TokenMatrix::from_fn(TOKENS, COLS, |token, feature| {
                input[token][feature]
            });
        let input_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(&input_matrix);
        assert_eq!(input_panel.logical_tokens(), TOKENS);
        assert_eq!(input_panel.physical_tokens(), 32);
        let mut output_panel = crate::dense_kernels::FeaturePanel::zeros(ROWS, TOKENS);
        panel.forward_panel(input_panel.read(), output_panel.sum());
        let panel_output = output_panel.into_token_matrix();
        let output_adjoint_matrix =
            crate::dense_kernels::TokenMatrix::from_fn(TOKENS, ROWS, |token, feature| {
                output_adjoint[token][feature]
            });
        let output_adjoint_panel =
            crate::dense_kernels::FeaturePanel::from_token_matrix(&output_adjoint_matrix);
        let mut input_adjoint_panel = crate::dense_kernels::FeaturePanel::zeros(COLS, TOKENS);
        panel.backward_panel(
            input_panel.read(),
            output_adjoint_panel.read(),
            input_adjoint_panel.sum(),
        );
        let panel_input_adjoint = input_adjoint_panel.into_token_matrix();

        let close = |left: f32, right: f32| {
            let scale = 1.0_f32.max(left.abs()).max(right.abs());
            (left - right).abs() <= 2.0e-5 * scale
        };
        for token in 0..TOKENS {
            for row in 0..ROWS {
                assert!(
                    close(scalar_output[token][row], panel_output[token][row]),
                    "forward mismatch at token {token}, row {row}: {} vs {}",
                    scalar_output[token][row],
                    panel_output[token][row],
                );
            }
            for column in 0..COLS {
                assert!(
                    close(
                        scalar_input_adjoint[token][column],
                        panel_input_adjoint[token][column],
                    ),
                    "input adjoint mismatch at token {token}, column {column}: {} vs {}",
                    scalar_input_adjoint[token][column],
                    panel_input_adjoint[token][column],
                );
            }
        }
        for off in 0..scalar.nnz() {
            assert!(
                close(scalar.grad[off], panel.grad[off]),
                "weight adjoint mismatch at offset {off}: {} vs {}",
                scalar.grad[off],
                panel.grad[off],
            );
        }
        assert_eq!(scalar.side_row, panel.side_row);
        assert_eq!(scalar.side_col, panel.side_col);
    }

    #[test]
    fn disabled_side_energy_tracking_leaves_proposal_state_untouched() {
        let mut matrix = SparseMat::new_random(11, 13, 47, 0.3, &mut Rng::new(0xc011ec7));
        matrix.set_side_energy_tracking(false);
        let input = crate::dense_kernels::TokenMatrix::from_fn(17, 13, |token, feature| {
            ((token * 31 + feature * 17 + 3) as f32 * 0.019).sin()
        });
        let output_adjoint =
            crate::dense_kernels::TokenMatrix::from_fn(17, 11, |token, feature| {
                ((token * 23 + feature * 29 + 5) as f32 * 0.013).cos()
            });
        let input_panel = crate::dense_kernels::FeaturePanel::from_token_matrix(&input);
        let output_adjoint_panel =
            crate::dense_kernels::FeaturePanel::from_token_matrix(&output_adjoint);
        let mut input_adjoint = crate::dense_kernels::FeaturePanel::zeros(13, 17);
        matrix.backward_panel(
            input_panel.read(),
            output_adjoint_panel.read(),
            input_adjoint.sum(),
        );
        assert!(matrix.side_row.iter().all(|value| *value == 0.0));
        assert!(matrix.side_col.iter().all(|value| *value == 0.0));
        assert!(matrix.grad.iter().any(|value| *value != 0.0));
        assert!(input_adjoint
            .into_token_matrix()
            .rows()
            .flatten()
            .any(|value| *value != 0.0));
    }

    /// Build a tiny SparseMat with `live` known coords and a fresh rng.
    fn tiny(live: usize) -> (SparseMat, Rng) {
        let mut rng = Rng::new(42);
        let m = SparseMat::new_random(8, 8, live.min(60), 0.3, &mut rng);
        (m, rng)
    }

    // --- Pressure multipliers occur in exact 4:1:0.25 ratio --------------------
    #[test]
    fn pressure_multipliers_4_1_025() {
        let (mut m, _) = tiny(3);
        // Force three coords, one per generation, all same |w| and same v̂
        // (freshly-init coords have LOG_FLOOR ring => sqrt_vhat is small but equal).
        m.val[0] = 0.5;
        m.val[1] = 0.5;
        m.val[2] = 0.5;
        m.generation[0] = Generation::Nursery.to_u8();
        m.generation[1] = Generation::Young.to_u8();
        m.generation[2] = Generation::Tenured.to_u8();
        // Zero grad, then add penalty at lam=1.0 with G1 pressure and read grads.
        for g in m.grad.iter_mut() {
            *g = 0.0;
        }
        let pen = m.add_penalty_grad(1.0, GenerationPressure::G1, 1e-4, 1e3, 1e-4, 1.0, 0.0);
        // grad ratio: nursery(4) : young(1) : tenured(0.25) == 16 : 4 : 1
        let (gn, gy, gt) = (m.grad[0], m.grad[1], m.grad[2]);
        let (rn, ry) = (gn / gt, gy / gt);
        // Ratios should be exactly 16 : 4 : 1 (denominator huber is the same for all three)
        assert!(
            (rn - 16.0).abs() < 1e-4,
            "nursery/tenured grad ratio = {}, want 16",
            rn
        );
        assert!(
            (ry - 4.0).abs() < 1e-4,
            "young/tenured grad ratio = {}, want 4",
            ry
        );
        // pen should be positive (all three contribute)
        assert!(pen > 0.0);
    }

    // --- Raw penalty stays λ-free ---------------------------------------------
    #[test]
    fn raw_penalty_is_lambda_free() {
        let (mut m, _) = tiny(5);
        for i in 0..m.nnz() {
            m.val[i] = 0.5;
        }
        for g in m.grad.iter_mut() {
            *g = 0.0;
        }
        let p1 = m.add_penalty_grad(1.0e-3, GenerationPressure::G1, 1e-4, 1e3, 1e-4, 1.0, 0.0);
        for g in m.grad.iter_mut() {
            *g = 0.0;
        }
        let p2 = m.add_penalty_grad(1.0e-6, GenerationPressure::G1, 1e-4, 1e3, 1e-4, 1.0, 0.0);
        // Raw penalty must not scale with λ.
        assert!(
            (p1 - p2).abs() / p1.max(1e-12) < 1e-6,
            "raw penalty changed with λ: {} vs {}",
            p1,
            p2
        );
    }

    #[test]
    fn pardoned_coordinate_is_not_still_condemned_by_penalty() {
        let (mut m, _) = tiny(3);
        for off in 0..3 {
            m.val[off] = 0.5;
            m.ring[off] = [0.0; K];
            m.generation[off] = Generation::Young.to_u8();
            m.grad[off] = 0.0;
        }
        m.condemned_checks[0] = 1; // actively evacuating
        m.condemned_checks[1] = 0x8004; // pardoned, four amnesty rounds remain
        m.condemned_checks[2] = 0; // ordinary free coordinate
        let uniform = GenerationPressure {
            nursery: 1.0,
            young: 1.0,
            tenured: 1.0,
        };
        m.add_penalty_grad(1.0, uniform, 1e-4, 1e3, 1e-4, 8.0, 0.0);
        assert!(
            (m.grad[1] - m.grad[2]).abs() < 1e-6,
            "amnesty retained condemnation boost: {} vs {}",
            m.grad[1],
            m.grad[2]
        );
        assert!(
            (m.grad[0] / m.grad[2] - 8.0).abs() < 1e-4,
            "active condemnation did not receive boost"
        );
    }

    #[test]
    fn packed_sparse_matrix_builds_electrical_shadow_and_demand() {
        let mut rng = Rng::new(17);
        let mut m = SparseMat::new_random(2, 2, 4, 0.1, &mut rng);
        for ring in &mut m.ring {
            *ring = [0.0; K];
        }
        m.side_col = vec![1.0, 3.0];
        m.side_row = vec![2.0, 2.0];
        let network = m.electrical_shadow(1.0e-12).unwrap();
        let demand = m.electrical_demand().unwrap();
        assert_eq!(network.node_count(), 4);
        assert_eq!(network.edges().len(), 4);
        assert_eq!(demand, vec![0.25, 0.75, -0.5, -0.5]);
        let solution = network
            .solve(&demand, crate::electrical::CgConfig::default())
            .unwrap();
        assert!(solution.stats.relative_residual < 1.0e-9);
    }

    #[test]
    fn structured_constructor_obeys_small_budget_exactly() {
        let mut rng = Rng::new(91);
        let m = SparseMat::new_structured(64, 64, 17, 0.1, &mut rng);
        assert_eq!(m.nnz(), 17);
    }

    #[test]
    fn g8_path_tiles_are_a_hard_admission_domain() {
        let mut rng = Rng::new(93);
        let mut m = SparseMat::new_random(32, 32, 20, 0.1, &mut rng);
        m.set_path_admission_tiles(8, vec![(1, 2)]);
        let policy = AllocPolicy::Deficit {
            preferred_density: 0.10,
            kappa: 0.0,
            tau: 1.0,
            p: 1.0,
            beta: 0.0,
            gamma: 0.0,
            explore_live_frac: 0.25,
            replace_frac: 0.0,
            fill_rate: 0.0,
            reap_grace: 4,
            reap_rate: 0.0,
            reap_cap: 0.0,
            k_evict: 0,
        };
        let stats = m.collect_generational_g3(
            7, 1e-6, 1e-8, 0.0, 0.0, 0.0, 4, 8, 16, 0.0, 0.0, 0.0, policy, true, &mut rng,
        );
        assert!(stats.allocated > 0);
        let rows = off_rows(&m);
        for off in 0..m.nnz() {
            if Generation::from_u8(m.generation[off]) == Generation::Nursery {
                assert_eq!((rows[off] / 8, m.csr.col_idx[off] / 8), (1, 2));
            }
        }
    }

    #[test]
    #[should_panic(expected = "exceeds ambient")]
    fn random_constructor_rejects_impossible_live_count() {
        let mut rng = Rng::new(92);
        let _ = SparseMat::new_random(2, 2, 5, 0.1, &mut rng);
    }

    // --- New regrown allocations enter Nursery, zero everything ---------------
    #[test]
    fn regrow_allocates_nursery_with_zeros() {
        let (mut m, mut rng) = tiny(20);
        let stats = m.collect_generational(2e-3, 1e-5, 4, 16, 8, 16, 0.5, false, &mut rng);
        assert!(stats.allocated > 0, "no regrowth happened");
        // The last `allocated` entries in the new CSR are the fresh ones — but rebuild
        // permutes by row/col, so we can't index. Instead check: every Nursery coord
        // has age_checks == 0 (fresh cohort just entered, no check has run for them
        // yet after this collection).
        for off in 0..m.nnz() {
            if Generation::from_u8(m.generation[off]) == Generation::Nursery {
                // At least the freshly-allocated ones must have zero counters.
                // Existing Nursery holdovers (rare on first call) also have 0
                // because we always reset on transitions.
                // We test allocations = zero-counter subset.
                assert_eq!(m.age_checks[off], 0);
                assert_eq!(m.cold_checks[off], 0);
                // m,v,ring init zero/LOG_FLOOR for allocations. Cannot fully separate
                // from holdovers without offset tracking, but holdovers would be rare
                // in an all-Young init model.
            }
        }
    }

    // --- Population + live-count invariants: enforced inside check_invariants --
    #[test]
    fn population_and_live_invariants_across_many_collections() {
        let (mut m, mut rng) = tiny(30);
        for _ in 0..20 {
            let s = m.collect_generational(2e-3, 1e-5, 4, 16, 8, 16, 0.05, false, &mut rng);
            s.check_invariants(); // panic on violation
        }
    }

    // --- Nursery deletion after 4 cold checks ---------------------------------
    #[test]
    fn nursery_dies_after_four_cold_checks() {
        let (mut m, mut rng) = tiny(4);
        // Make all coords Nursery with |w| tiny and stub ring so sqrt_vhat < cold_v
        for off in 0..m.nnz() {
            m.generation[off] = Generation::Nursery.to_u8();
            m.val[off] = 1e-4;
            m.ring[off] = [-50.0; K]; // very cold
            m.age_checks[off] = 0;
            m.cold_checks[off] = 0;
        }
        let live_before = m.nnz();
        for _ in 0..4 {
            m.collect_generational(2e-3, 1e-5, 4, 16, 8, 16, 0.0, false, &mut rng);
        }
        assert!(
            m.nnz() < live_before,
            "expected some nursery coords deleted, but live={} (was {})",
            m.nnz(),
            live_before
        );
    }

    // --- Nursery promotes to Young after 4 hot checks -------------------------
    #[test]
    fn nursery_promotes_after_four_hot_checks() {
        let (mut m, mut rng) = tiny(3);
        for off in 0..m.nnz() {
            m.generation[off] = Generation::Nursery.to_u8();
            m.val[off] = 0.5; // |w| >> theta_dead
            m.ring[off] = [5.0; K]; // large sqrt_vhat
            m.age_checks[off] = 0;
            m.cold_checks[off] = 0;
        }
        // Track a few original offsets; after collections coords may shift by permutation
        // but we can count Young population — must be >0 after 4 checks.
        for _ in 0..4 {
            m.collect_generational(2e-3, 1e-5, 4, 16, 8, 16, 0.0, false, &mut rng);
        }
        let young_count = m
            .generation
            .iter()
            .filter(|&&g| g == Generation::Young.to_u8())
            .count();
        assert!(
            young_count > 0,
            "nursery never promoted; gens = {:?}",
            m.generation
        );
    }

    // --- State-array alignment survives a rebuild -----------------------------
    #[test]
    fn state_arrays_stay_aligned_through_collection() {
        let (mut m, mut rng) = tiny(15);
        // Tag distinguishing values into val[i] = 100 + i so we can identify
        // survivors post-permutation.
        for i in 0..m.nnz() {
            m.val[i] = 100.0 + i as f32;
        }
        // Give one coord high v̂ to bias which survives (not essential; we only test alignment).
        m.ring[0] = [5.0; K];
        let before = m.nnz();
        let _ = m.collect_generational(2e-3, 1e-5, 4, 16, 8, 16, 0.0, false, &mut rng);
        let after = m.nnz();
        assert_eq!(m.val.len(), after);
        assert_eq!(m.m.len(), after);
        assert_eq!(m.v.len(), after);
        assert_eq!(m.ring.len(), after);
        assert_eq!(m.generation.len(), after);
        assert_eq!(m.age_checks.len(), after);
        assert_eq!(m.cold_checks.len(), after);
        assert!(after <= before);
    }

    // --- Checkpoint round-trip preserves generation/age/cold ------------------
    #[test]
    fn ckpt_round_trip_preserves_g1_state() {
        let (mut m, _) = tiny(6);
        for off in 0..m.nnz() {
            m.generation[off] = match off % 3 {
                0 => Generation::Nursery.to_u8(),
                1 => Generation::Young.to_u8(),
                _ => Generation::Tenured.to_u8(),
            };
            m.age_checks[off] = off as u16 + 3;
            m.cold_checks[off] = off as u16 + 1;
        }
        let mut buf = Vec::new();
        m.save(&mut buf);
        let mut m2 = SparseMat::new_random(m.rows, m.cols, m.nnz(), 0.1, &mut Rng::new(99));
        let mut cur = std::io::Cursor::new(buf);
        m2.load_into(&mut cur);
        assert_eq!(m.generation, m2.generation);
        assert_eq!(m.age_checks, m2.age_checks);
        assert_eq!(m.cold_checks, m2.cold_checks);
        assert_eq!(m.val, m2.val);
    }

    // --- Young demotes to Nursery after 8 cold checks -------------------------
    #[test]
    fn young_demotes_to_nursery_after_eight_cold() {
        let (mut m, mut rng) = tiny(4);
        for off in 0..m.nnz() {
            m.generation[off] = Generation::Young.to_u8();
            m.val[off] = 1e-4;
            m.ring[off] = [-50.0; K];
            m.age_checks[off] = 0;
            m.cold_checks[off] = 0;
        }
        for _ in 0..8 {
            m.collect_generational(2e-3, 1e-5, 4, 16, 8, 16, 0.0, false, &mut rng);
        }
        let nursery_count = m
            .generation
            .iter()
            .filter(|&&g| g == Generation::Nursery.to_u8())
            .count();
        assert!(
            nursery_count > 0,
            "no young demoted; gens = {:?}",
            m.generation
        );
    }

    // --- Tenured demotes to Young after 16 cold, is not deleted ---------------
    #[test]
    fn tenured_demotes_to_young_but_survives() {
        let (mut m, mut rng) = tiny(4);
        for off in 0..m.nnz() {
            m.generation[off] = Generation::Tenured.to_u8();
            m.val[off] = 1e-4;
            m.ring[off] = [-50.0; K];
            m.age_checks[off] = 0;
            m.cold_checks[off] = 0;
        }
        let before = m.nnz();
        for _ in 0..16 {
            m.collect_generational(2e-3, 1e-5, 4, 16, 8, 16, 0.0, false, &mut rng);
        }
        // No deletions, but demotions to Young must have happened
        assert!(m.nnz() >= before - 0, "tenured coord got deleted directly");
        let young_count = m
            .generation
            .iter()
            .filter(|&&g| g == Generation::Young.to_u8())
            .count();
        assert!(
            young_count > 0,
            "no tenured demoted to young; gens = {:?}",
            m.generation
        );
    }

    // helper: off -> row from CSR (tests live in-module so csr fields are visible).
    fn off_rows(m: &SparseMat) -> Vec<u32> {
        let mut r = vec![0u32; m.nnz()];
        for row in 0..m.rows as usize {
            for off in m.csr.row_ptr[row] as usize..m.csr.row_ptr[row + 1] as usize {
                r[off] = row as u32;
            }
        }
        r
    }

    // --- Stagger is coordinate-keyed, spread, and metadata-only ----------------
    #[test]
    fn stagger_is_coordinate_keyed_metadata_only_and_spread() {
        let mut rng = Rng::new(7);
        let mut m = SparseMat::new_random(16, 16, 200, 0.3, &mut rng);
        // snapshot everything the stagger must NOT touch
        let (v0, m0, mm0, ring0) = (m.val.clone(), m.m.clone(), m.v.clone(), m.ring.clone());
        let cols0 = m.csr.col_idx.clone();
        let (seed, mid, pa) = (0xC0FFEEu64, 3u64, 16u16);
        m.stagger_initial_young_ages(seed, mid, pa);
        let rows = off_rows(&m);
        // (1) each Young age == pure keyed hash of its ambient coordinate (storage-independent)
        for off in 0..m.nnz() {
            if m.generation[off] != Generation::Young.to_u8() {
                continue;
            }
            let want = initial_young_age(seed, mid, rows[off], m.csr.col_idx[off], pa);
            assert_eq!(
                m.age_checks[off], want,
                "age not coordinate-keyed at off {off}"
            );
            assert!(
                m.age_checks[off] < pa,
                "age {} out of [0,{pa})",
                m.age_checks[off]
            );
        }
        // (2) ages are actually spread (not a single value ⇒ no thundering herd by construction)
        let distinct: std::collections::HashSet<u16> = m.age_checks.iter().copied().collect();
        assert!(
            distinct.len() >= 8,
            "stagger not spread: only {} distinct ages",
            distinct.len()
        );
        // (3) nothing but age_checks changed
        assert_eq!(m.val, v0);
        assert_eq!(m.m, m0);
        assert_eq!(m.v, mm0);
        assert_eq!(m.ring, ring0);
        assert_eq!(m.csr.col_idx, cols0);
    }

    // --- Different matrix_id ⇒ decorrelated ages (domain/id separation works) --
    #[test]
    fn stagger_decorrelates_across_matrix_ids() {
        // Same seed ⇒ identical coordinate sets; only matrix_id differs.
        let mut a = SparseMat::new_random(16, 16, 200, 0.3, &mut Rng::new(11));
        let mut b = SparseMat::new_random(16, 16, 200, 0.3, &mut Rng::new(11));
        assert_eq!(a.csr.col_idx, b.csr.col_idx, "seed determinism broke");
        a.stagger_initial_young_ages(0x1234, 1, 16);
        b.stagger_initial_young_ages(0x1234, 2, 16);
        let same = a
            .age_checks
            .iter()
            .zip(&b.age_checks)
            .filter(|(x, y)| x == y)
            .count();
        // ~1/16 collisions expected by chance; assert nowhere near lockstep-identical.
        assert!(
            same < a.nnz() / 2,
            "matrix_ids not decorrelated: {same}/{} identical",
            a.nnz()
        );
    }

    // --- The actual fix: staggered cohort does NOT promote in one wave ----------
    #[test]
    fn staggered_cohort_promotes_without_thundering_herd() {
        let mut rng = Rng::new(21);
        let mut m = SparseMat::new_random(16, 16, 200, 0.3, &mut rng);
        // Make the whole cohort warm & Young: high v̂ (⇒ sqrt_vhat ≫ cold_v), |w| large.
        for off in 0..m.nnz() {
            m.generation[off] = Generation::Young.to_u8();
            m.val[off] = 1.0;
            m.ring[off] = [5.0; K];
            m.cold_checks[off] = 0;
        }
        let cohort = m.nnz();
        m.stagger_initial_young_ages(0xABCD, 5, 16);
        // Run 16 warm collections with NO regrowth; record per-collection Y→T promotions.
        let mut per_collection = Vec::new();
        for _ in 0..16 {
            let s = m.collect_generational(2e-3, 1e-5, 4, 16, 8, 16, 0.0, false, &mut rng);
            per_collection.push(s.promoted_young_to_tenured);
        }
        let total: usize = per_collection.iter().sum();
        let peak = *per_collection.iter().max().unwrap();
        let active = per_collection.iter().filter(|&&x| x > 0).count();
        // Whole cohort eventually tenures under sustained warmth...
        assert_eq!(
            total, cohort,
            "not all promoted: {total}/{cohort} (per={per_collection:?})"
        );
        // ...but NOT in a single synchronized wave (the bug we fixed): spread over many checks,
        // and no single collection carries a majority of the cohort.
        assert!(
            active >= 8,
            "promotions not spread: only {active} active collections"
        );
        assert!(
            peak < cohort / 2,
            "thundering herd survived: peak {peak} of {cohort}"
        );
    }

    // ===================== G2: keep-score rank retirement =====================

    #[test]
    fn quantile_sorted_nearest_rank() {
        let s: Vec<f32> = (0..=9).map(|x| x as f32).collect();
        assert_eq!(quantile_sorted(&s, 0.0), 0.0);
        assert_eq!(quantile_sorted(&s, 1.0), 9.0);
        assert_eq!(quantile_sorted(&s, 0.10), 1.0); // round(9*0.1)=1
        assert_eq!(quantile_sorted(&s, 0.50), 5.0); // round(9*0.5)=5 (nearest-rank, upper)
        assert_eq!(quantile_sorted(&[], 0.5), 0.0);
    }

    #[test]
    fn hysteresis_no_flap_and_decisive_exit() {
        // fresh coord, in cold band → starts accruing
        assert_eq!(hysteresis_step(0, true, false), 1);
        // fresh coord, warm → stays 0
        assert_eq!(hysteresis_step(0, false, false), 0);
        // accruing, hovering in [entry,2·entry) band (neither fresh-cold nor warm-exit) → keeps accruing
        assert_eq!(hysteresis_step(3, false, false), 4);
        assert_eq!(hysteresis_step(3, true, false), 4);
        // accruing, decisive warm exit (keep>2·entry) → reset
        assert_eq!(hysteresis_step(7, false, true), 0);
    }

    // ---- Exact bottom-q rank selection (the real fix): rank_by_keep + ceil(q·n) --------
    //
    // Helper: how many coords are rank-cold at fraction q (exact bottom-q membership).
    fn cold_count(keep: &[f32], key: &[u64], q: f32) -> usize {
        let n = keep.len();
        let cnt = (q * n as f32).ceil() as usize;
        let rank = rank_by_keep(keep, key);
        rank.iter().filter(|&&r| r < cnt).count()
    }

    #[test]
    fn stable_coord_key_is_deterministic_and_offset_free() {
        // same (matrix_id,row,col) ⇒ same key; independent of any call order
        assert_eq!(stable_coord_key(3, 7, 11), stable_coord_key(3, 7, 11));
        // distinct coordinates ⇒ (overwhelmingly) distinct keys
        assert_ne!(stable_coord_key(3, 7, 11), stable_coord_key(3, 7, 12));
        assert_ne!(stable_coord_key(3, 7, 11), stable_coord_key(4, 7, 11));
    }

    #[test]
    fn rank_exact_count_distinct_scores() {
        let n = 100;
        let keep: Vec<f32> = (0..n).map(|i| i as f32).collect(); // all distinct
        let key: Vec<u64> = (0..n).map(|i| stable_coord_key(0, i as u32, 0)).collect();
        for &q in &[0.01f32, 0.05, 0.10, 0.37] {
            assert_eq!(
                cold_count(&keep, &key, q),
                (q * n as f32).ceil() as usize,
                "distinct: q={q} exact count wrong"
            );
        }
        // and the selected set is the genuine bottom (argsort prefix)
        let rank = rank_by_keep(&keep, &key);
        for i in 0..n {
            assert_eq!(rank[i], i, "distinct ascending keep must rank == index");
        }
    }

    // THE restored boundary test: a tied cluster straddling the q boundary. A scalar
    // keep<cutoff would pick either 0 (all ties == cutoff, strict <) or the whole cluster
    // (<=). Exact-rank picks EXACTLY ceil(q·n), splitting the tie by stable key.
    #[test]
    fn rank_tied_cluster_crossing_boundary_selects_exact_count() {
        let n = 100;
        // 20 coords tied at the low value 1.0 (indices 0..20), the rest strictly higher.
        // q=0.10 ⇒ ceil = 10, which lands INSIDE the tied cluster of 20.
        let mut keep = vec![0f32; n];
        for i in 0..n {
            keep[i] = if i < 20 { 1.0 } else { 2.0 + i as f32 };
        }
        let key: Vec<u64> = (0..n).map(|i| stable_coord_key(0, i as u32, 0)).collect();
        assert_eq!(
            cold_count(&keep, &key, 0.10),
            10,
            "tie boundary: must select exactly 10"
        );
        assert_eq!(
            cold_count(&keep, &key, 0.20),
            20,
            "tie edge: exactly the cluster"
        );
        // the 10 selected are all from the tied cluster (rank < 10 ⇒ among the 1.0's)
        let rank = rank_by_keep(&keep, &key);
        for i in 0..n {
            if rank[i] < 10 {
                assert_eq!(keep[i], 1.0, "selected a non-cold coord");
            }
        }
    }

    #[test]
    fn rank_all_scores_identical_still_exact_count() {
        let n = 100;
        let keep = vec![0.5f32; n]; // everything tied
        let key: Vec<u64> = (0..n)
            .map(|i| stable_coord_key(9, i as u32, i as u32))
            .collect();
        for &q in &[0.01f32, 0.10, 0.50] {
            assert_eq!(
                cold_count(&keep, &key, q),
                (q * n as f32).ceil() as usize,
                "all-identical: q={q} must still select exactly ceil(q·n)"
            );
        }
    }

    #[test]
    fn rank_invariant_under_input_permutation() {
        // Same (keep,key) multiset in two different array orders ⇒ same SELECTED coord set.
        let n = 60;
        let keep0: Vec<f32> = (0..n).map(|i| ((i * 7) % 13) as f32).collect(); // lots of ties
        let key0: Vec<u64> = (0..n).map(|i| stable_coord_key(1, i as u32, 0)).collect();
        // identity: coord "name" travels with its (keep,key) under permutation
        let perm: Vec<usize> = (0..n).map(|i| (i * 37 + 5) % n).collect(); // a permutation
                                                                           // build permuted arrays; remember which original coord sits at each new slot
        let mut keep1 = vec![0f32; n];
        let mut key1 = vec![0u64; n];
        let mut who = vec![0usize; n];
        for new in 0..n {
            let orig = perm[new];
            keep1[new] = keep0[orig];
            key1[new] = key0[orig];
            who[new] = orig;
        }
        let cnt = (0.10 * n as f32).ceil() as usize;
        let r0 = rank_by_keep(&keep0, &key0);
        let r1 = rank_by_keep(&keep1, &key1);
        // selected original-coord sets must match exactly
        let sel0: std::collections::HashSet<usize> = (0..n).filter(|&i| r0[i] < cnt).collect();
        let sel1: std::collections::HashSet<usize> =
            (0..n).filter(|&i| r1[i] < cnt).map(|i| who[i]).collect();
        assert_eq!(sel0, sel1, "rank-cold set changed under input permutation");
    }

    // Cap binds AND retires the LOWEST-RANKED eligible. All-Nursery, all |w|<theta, distinct
    // keeps, persist=1 ⇒ one collection makes bottom-10% eligible; cap(3%) < eligible ⇒ binds.
    #[test]
    fn g2_churn_cap_binds_and_picks_lowest_rank() {
        let mut rng = Rng::new(3);
        let mut m = SparseMat::new_random(32, 32, 400, 0.3, &mut rng);
        let live0 = m.nnz();
        for off in 0..live0 {
            m.generation[off] = Generation::Nursery.to_u8();
            m.ring[off] = [0.0; K]; // uniform v̂ ⇒ keep ∝ |w|
            m.val[off] = 1e-4 + (off as f32) * 1e-7; // all < theta_dead, distinct
            m.cold_checks[off] = 0;
            m.age_checks[off] = 0;
        }
        let mut pre_keeps: Vec<f32> = (0..live0).map(|off| m.keep_score(off, 1e-8)).collect();
        pre_keeps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cap_frac = 0.03f32;
        let cap = ((live0 as f32) * cap_frac).floor() as usize;
        let s = m.collect_generational_g2(
            0, 2e-3, 1e-8, 0.10, 0.05, 0.01, 1, 8, 16, cap_frac, 0.0, 0.0, 0.0, false, &mut rng,
        );
        assert_eq!(
            s.eligible_delete_nursery,
            (0.10 * live0 as f32).ceil() as usize,
            "eligible must be exactly bottom-10% rank-cold"
        );
        assert_eq!(s.deleted_nursery, cap, "cap did not bind");
        assert_eq!(s.live_after, live0 - cap);
        // lowest-ranked picked ⇒ survivors' min keep ≥ the cap-th smallest pre-keep
        let threshold = pre_keeps[cap - 1];
        let surv_min = (0..m.nnz())
            .map(|off| m.keep_score(off, 1e-8))
            .fold(f32::INFINITY, f32::min);
        assert!(
            surv_min >= threshold,
            "survivor min {surv_min} < deleted max {threshold}"
        );
    }

    // Nonzero, stable retirement of persistently-cold coords; invariants across collections.
    #[test]
    fn g2_retires_persistently_cold_and_holds_invariants() {
        let mut rng = Rng::new(9);
        let mut m = SparseMat::new_random(24, 24, 300, 0.3, &mut rng);
        for off in 0..m.nnz() {
            m.generation[off] = Generation::Young.to_u8();
            if off % 40 == 0 {
                m.val[off] = 1e-5;
                m.ring[off] = [LOG_FLOOR; K];
            } else {
                m.val[off] = 0.5;
                m.ring[off] = [2.0; K];
            }
            m.cold_checks[off] = 0;
            m.age_checks[off] = 0;
        }
        let mut total_demoted = 0usize;
        for _ in 0..12 {
            let s = m.collect_generational_g2(
                0, 2e-3, 1e-8, 0.10, 0.05, 0.01, 4, 8, 16, 0.01, 0.01, 0.0025, 0.02, false,
                &mut rng,
            );
            s.check_invariants();
            total_demoted += s.demoted_young_to_nursery;
        }
        assert!(
            total_demoted > 0,
            "G2 never retired any persistently-cold Young coord"
        );
    }

    // Determinism: identical seed+coords ⇒ identical outcome (survivor coordinate set).
    #[test]
    fn g2_deterministic_same_seed_and_coords() {
        let build = || {
            let mut rng = Rng::new(77);
            let mut m = SparseMat::new_random(20, 20, 250, 0.3, &mut rng);
            for off in 0..m.nnz() {
                m.generation[off] = Generation::Nursery.to_u8();
                m.val[off] = 1e-4 + (off % 7) as f32 * 1e-5; // ties present
                m.ring[off] = [0.0; K];
            }
            let mut r2 = Rng::new(1234);
            let s = m.collect_generational_g2(
                5, 2e-3, 1e-8, 0.10, 0.05, 0.01, 1, 8, 16, 0.03, 0.03, 0.0025, 0.0, false, &mut r2,
            );
            // surviving ambient coords
            let mut coords = Vec::new();
            for r in 0..m.rows as usize {
                for off in m.csr.row_ptr[r] as usize..m.csr.row_ptr[r + 1] as usize {
                    coords.push((r as u32, m.csr.col_idx[off]));
                }
            }
            coords.sort();
            (s.deleted_nursery, coords)
        };
        let a = build();
        let b = build();
        assert_eq!(a.0, b.0, "deleted count not reproducible");
        assert_eq!(a.1, b.1, "surviving coordinate set not reproducible");
    }

    // ===================== G3: elastic density bias =====================

    const fn g3_elastic() -> AllocPolicy {
        AllocPolicy::Elastic {
            preferred_density: 0.02,
            kappa: 1.0,
            tau: 0.5,
            p: 2.0,
            beta: 1.0,
            gamma: 0.5,
            explore_frac: 0.004,
            replace_frac: 1.0,
        }
    }

    #[test]
    fn softplus_stable_and_one_sided() {
        assert!((softplus(0.0) - 2f32.ln()).abs() < 1e-6);
        assert_eq!(softplus(50.0), 50.0); // large: returns x (no overflow)
        assert!(softplus(-50.0) < 1e-6); // well below knee: ≈ 0 (one-sided)
    }

    // Scales move monotonically with density: below/near preferred ⇒ adm≈1, ret≈1, pressure≈0;
    // above preferred ⇒ admission softens (<1) and retirement hardens (>1).
    #[test]
    fn g3_scales_monotone_in_density() {
        let run_at = |live: usize| -> CollectionStats {
            let mut rng = Rng::new(4);
            let mut m = SparseMat::new_random(16, 16, live, 0.3, &mut rng);
            for off in 0..m.nnz() {
                m.generation[off] = Generation::Young.to_u8();
                m.ring[off] = [2.0; K];
            }
            m.collect_generational_g3(
                0,
                2e-3,
                1e-8,
                0.10,
                0.05,
                0.01,
                4,
                8,
                16,
                0.01,
                0.01,
                0.0025,
                g3_elastic(),
                false,
                &mut rng,
            )
        };
        let lo = run_at(6); // ambient 256 ⇒ ~2.3% ≈ preferred knee
        let hi = run_at(180); // ~70% ≫ preferred
        assert!(
            hi.pressure > lo.pressure,
            "pressure not increasing with density"
        );
        assert!(
            hi.adm_scale < lo.adm_scale && hi.adm_scale < 1.0,
            "admission not softened when dense"
        );
        assert!(
            hi.ret_scale > lo.ret_scale && hi.ret_scale >= 1.0,
            "retirement not hardened when dense"
        );
        assert!(
            hi.density_err > 0.0 && lo.density_err <= hi.density_err,
            "log-density error sign wrong"
        );
    }

    // No runaway: started dense with a cold subset, elastic pressure drives density DOWN
    // (admission suppressed, retirement hardened) — not the G2 positive-feedback blowup.
    #[test]
    fn g3_dense_start_does_not_run_away() {
        let mut rng = Rng::new(8);
        let ambient = 24 * 24;
        let mut m = SparseMat::new_random(24, 24, 350, 0.3, &mut rng); // ~60% density
        for off in 0..m.nnz() {
            m.generation[off] = Generation::Young.to_u8();
            if off % 8 == 0 {
                m.val[off] = 1e-5;
                m.ring[off] = [LOG_FLOOR; K];
            }
            // cold subset
            else {
                m.val[off] = 0.5;
                m.ring[off] = [2.0; K];
            }
        }
        let d0 = m.nnz() as f32 / ambient as f32;
        for _ in 0..30 {
            let s = m.collect_generational_g3(
                0,
                2e-3,
                1e-8,
                0.10,
                0.05,
                0.01,
                4,
                8,
                16,
                0.01,
                0.01,
                0.0025,
                g3_elastic(),
                false,
                &mut rng,
            );
            s.check_invariants();
        }
        let d1 = m.nnz() as f32 / ambient as f32;
        assert!(d1 < d0, "elastic failed to reduce density: {d0} -> {d1}");
    }

    // Admission is NOT ∝ live: at the SAME high density, doubling live does not ~double the
    // requested admission (base is retirement-flow + ambient exploration, softened to ~0).
    #[test]
    fn g3_admission_not_proportional_to_live() {
        let req_at = |rows: u32, live: usize| -> usize {
            let mut rng = Rng::new(2);
            let mut m = SparseMat::new_random(rows, rows, live, 0.3, &mut rng);
            for off in 0..m.nnz() {
                m.generation[off] = Generation::Young.to_u8();
                m.ring[off] = [2.0; K];
            }
            let s = m.collect_generational_g3(
                0,
                2e-3,
                1e-8,
                0.10,
                0.05,
                0.01,
                4,
                8,
                16,
                0.01,
                0.01,
                0.0025,
                g3_elastic(),
                false,
                &mut rng,
            );
            s.requested_alloc
        };
        // both ~70% density; live differs 4× (ambient differs 4×). Positive-feedback (∝ live)
        // would make requested scale with live; elastic keeps it suppressed near 0.
        let small = req_at(16, 180); // ambient 256
        let big = req_at(32, 720); // ambient 1024, 4× live
        assert!(
            small < 20 && big < 60,
            "admission looks live-proportional: {small} vs {big}"
        );
    }

    #[test]
    fn g2_state_arrays_aligned_through_collection() {
        let mut rng = Rng::new(5);
        let mut m = SparseMat::new_random(20, 20, 250, 0.3, &mut rng);
        let s = m.collect_generational_g2(
            0, 2e-3, 1e-8, 0.10, 0.05, 0.01, 4, 8, 16, 0.01, 0.01, 0.0025, 0.02, false, &mut rng,
        );
        let after = m.nnz();
        assert_eq!(s.live_after, after);
        for arr_len in [
            m.val.len(),
            m.m.len(),
            m.v.len(),
            m.ring.len(),
            m.generation.len(),
            m.age_checks.len(),
            m.cold_checks.len(),
        ] {
            assert_eq!(arr_len, after, "state array misaligned after g2 collection");
        }
    }

    // ===================== Minibatch: two-accumulator CML statistics =====================

    /// Simulate a minibatch on a SparseMat: apply per-example uniform grads `gs` to all
    /// coords (mb_snapshot → add g_b → mb_accum), then finalize. Returns (optimizer_grad,
    /// contribution_event) read from coord 0.
    fn run_minibatch(m: &mut SparseMat, gs: &[f32]) -> (f32, f32) {
        m.zero_grad();
        for &g in gs {
            m.mb_snapshot();
            for off in 0..m.nnz() {
                m.grad[off] += g;
            }
            m.mb_accum();
        }
        m.mb_finalize(gs.len() as f32);
        (m.grad[0], m.g2acc[0])
    }

    #[test]
    fn mb_equal_sign_gradients_agree() {
        let mut rng = Rng::new(1);
        let mut m = SparseMat::new_random(8, 8, 20, 0.3, &mut rng);
        let (opt, energy) = run_minibatch(&mut m, &[2.0, 2.0]);
        assert!((opt - 2.0).abs() < 1e-6, "optimizer grad = {opt}, want 2");
        assert!(
            (energy - 4.0).abs() < 1e-6,
            "contribution energy = {energy}, want 4"
        );
        // equal-sign: mean(g²) == (mean g)²
        assert!(
            (energy - opt * opt).abs() < 1e-6,
            "equal-sign: energy should equal mean²"
        );
    }

    #[test]
    fn mb_opposite_sign_optimizer_cancels_energy_positive() {
        let mut rng = Rng::new(2);
        let mut m = SparseMat::new_random(8, 8, 20, 0.3, &mut rng);
        let (opt, energy) = run_minibatch(&mut m, &[2.0, -2.0]);
        assert!(opt.abs() < 1e-6, "optimizer grad should cancel, got {opt}");
        assert!(
            (energy - 4.0).abs() < 1e-6,
            "contribution energy should stay 4, got {energy}"
        );
        // the whole point: square(mean)=0 but mean(square)=4
        assert!(
            energy > opt * opt + 1.0,
            "energy must exceed square-of-mean"
        );
    }

    #[test]
    fn mb_b1_reproduces_current_behavior_exactly() {
        let mut rng = Rng::new(3);
        let mut m = SparseMat::new_random(8, 8, 20, 0.3, &mut rng);
        let g = 3.0f32;
        let (opt, energy) = run_minibatch(&mut m, &[g]);
        assert!((opt - g).abs() < 1e-6, "B=1 optimizer grad must equal g");
        assert!((energy - g * g).abs() < 1e-6, "B=1 energy must equal g²");
        // ring event must match the pre-minibatch formula log(g² + floor)
        let head0 = m.head;
        m.write_ring();
        let pos = head0 % K;
        let want = (g * g + (LOG_FLOOR as f32).exp()).ln();
        assert!(
            (m.ring[0][pos] - want).abs() < 1e-6,
            "B=1 ring event changed: {} vs {want}",
            m.ring[0][pos]
        );
    }

    #[test]
    fn mb_duplicated_examples_unchanged() {
        let mut rng = Rng::new(4);
        let mut m = SparseMat::new_random(8, 8, 20, 0.3, &mut rng);
        let single = run_minibatch(&mut m, &[3.0]);
        let dup = run_minibatch(&mut m, &[3.0, 3.0]);
        assert!(
            (single.0 - dup.0).abs() < 1e-6,
            "duplicated example changed optimizer grad"
        );
        assert!(
            (single.1 - dup.1).abs() < 1e-6,
            "duplicated example changed contribution event"
        );
    }

    #[test]
    fn mb_one_ring_event_per_step_not_per_example() {
        let mut rng = Rng::new(5);
        let mut m = SparseMat::new_random(8, 8, 20, 0.3, &mut rng);
        let head0 = m.head;
        // a minibatch of 3 examples...
        run_minibatch(&mut m, &[1.0, 2.0, 3.0]);
        // ...then ONE optimizer step writes exactly one ring event.
        m.write_ring();
        assert_eq!(
            m.head,
            head0 + 1,
            "ring must advance by exactly 1 per optimizer step"
        );
    }
}
