//! Linear branch algebra: the trait factoring out the discipline that every
//! additive branch of a Layer implements.
//!
//! A Layer is a MERGE of linear branches: `y = A x ⊕ B x` (currently
//! `A = U Vᵀ`, `B = S`, but the algebra is not fixed to two branches or those
//! two operator kinds). Following `AD_AS_DUALITY.md`:
//!
//! - primal MERGE (`y = a ⊕ b`) has dual SPLIT (`dy → a, dy → b`);
//! - primal SPLIT/DUP (`x → a, b`) has dual MERGE (`dx = da + db`).
//!
//! Every branch carries this same discipline. This module's traits ARE that
//! discipline, made structural. The trait hierarchy follows the numerical-layout
//! extension-pyramid style (`Layout` → `RectilinearLayout`): minimal contract
//! first, training-specific extension separately.
//!
//! - [`LinearBranch`] — the pure algebraic contract: shape + forward-add + panel
//!   dispatch. Enough to *use* a branch (inference, sequence-batched forward).
//! - [`TrainableBranch`] — extends [`LinearBranch`] with the mutable adjoint
//!   accumulation, minibatch machinery, optimizer step, and serialization. This
//!   is what a training loop requires; inference-only code needs only the base.
//!
//! Both traits stay object-unsafe-friendly in practice (we take static
//! polymorphism via impls, not `dyn`), matching kit's zero-vtable convention.
//!
//! ## Merge-target discipline
//!
//! Every accumulating output is a *uniquely-owned* sum view: either `&mut [f32]`
//! (scalar) or [`PanelSum<'_>`] (panel). Neither can be aliased between two
//! callers, which is exactly what makes MERGE well-typed. The trait can't be
//! misused into feeding one branch into forward and forgetting it in backward,
//! because forward and backward take structurally-linked adjoint views.

use crate::dense_kernels::{PanelRead, PanelSum};

/// One branch of a Layer's additive algebra.
///
/// A branch is a linear operator `y = W x` from `cols` inputs to `rows` outputs.
/// It provides a MERGE (`forward_add`) that ADDS its contribution into a uniquely
/// owned sum view. Panel dispatch is the same operation at panel granularity.
///
/// Every branch in a Layer must agree on both `rows()` and `cols()`. This is
/// asserted at Layer construction time (see [`crate::layer::Layer::new`]).
pub trait LinearBranch {
    /// Output size (equal across all branches in a Layer).
    fn rows(&self) -> usize;

    /// Input size (equal across all branches in a Layer).
    fn cols(&self) -> usize;

    /// Scalar MERGE: `y_acc += W x`. Uniquely-owned merge target `y_acc`.
    ///
    /// This is an *add*, not a *set*; siblings in a merged Layer add into the
    /// same buffer.
    fn forward_add(&self, x: &[f32], y_acc: &mut [f32]);

    /// Panel MERGE: same operation, panel granularity.
    fn forward_panel_add(&self, x: PanelRead<'_>, y_acc: PanelSum<'_>);
}

/// A [`LinearBranch`] with mutable parameter adjoints, minibatch machinery,
/// optimizer step, and serialization. This is the training-time contract.
///
/// # Minibatch discipline
///
/// The Sparse arm uses a per-example *snapshot / accumulate / finalize* pattern
/// to compute both the mean gradient (for the update) and the contribution
/// event `mean_b(g_b²)` (for the turnover laws). The Low-Rank arm just scales
/// its accumulated gradient by `1/B`. Both are expressible through this trait:
///
/// ```text
///     branch.zero_grad();              // once per batch
///     for example in batch {
///         branch.mb_snapshot();         // sparse: snapshot pre-example state
///         branch.backward_add(x, dy, dx_acc);
///         branch.mb_accum();            // sparse: fold g_b² into contribution ring
///     }
///     branch.mb_finalize(B as f32);    // sparse: mean-g + mean-g²; lowrank: 1/B
///     branch.adam(lr, b1, b2, eps, t);
/// ```
///
/// A branch that has no per-example state (like the current low-rank arm) makes
/// [`mb_snapshot`](Self::mb_snapshot) and [`mb_accum`](Self::mb_accum) no-ops.
pub trait TrainableBranch: LinearBranch {
    /// Scalar dual of `forward_add`: given the primal input `x` and the output
    /// adjoint `dy`, accumulate the input adjoint `dx_acc += Wᵀ dy` AND
    /// accumulate the parameter gradient into self.
    fn backward_add(&mut self, x: &[f32], dy: &[f32], dx_acc: &mut [f32]);

    /// Panel dual of `forward_panel_add`.
    fn backward_panel_add(
        &mut self,
        x: PanelRead<'_>,
        dy: PanelRead<'_>,
        dx_acc: PanelSum<'_>,
    );

    /// Zero every parameter-gradient accumulator. Called once at the start of a
    /// minibatch.
    fn zero_grad(&mut self);

    /// Per-example snapshot (sparse arm needs it to isolate g_b for the
    /// contribution event; low-rank arm no-ops).
    fn mb_snapshot(&mut self);

    /// Fold the current per-example squared-gradient into the branch's
    /// contribution ring. No-op for branches with no per-example state.
    fn mb_accum(&mut self);

    /// Finalize the minibatch. `b` is the batch size. Sparse writes both the
    /// optimizer gradient (`Σg/B`) and the contribution event (`Σg²/B`);
    /// low-rank scales its accumulated gradient by `1/B`.
    fn mb_finalize(&mut self, b: f32);

    /// Adam step over this branch's parameters, using its own optimizer state.
    fn adam(&mut self, lr: f32, b1: f32, b2: f32, eps: f32, t: i32);

    /// Serialize this branch's parameters. Ordering must match `load_into`.
    fn save(&self, w: &mut dyn std::io::Write);

    /// Deserialize this branch's parameters. Shape must match; asserts inside
    /// the concrete impls verify.
    fn load_into(&mut self, r: &mut dyn std::io::Read);
}

// -----------------------------------------------------------------------------
// Grad-check adapter: any `TrainableBranch` impl's hand-VJP can be checked
// against the exact reference gradient without needing to see the branch's
// internal parameter structure.
//
// The trait's contract guarantees the operator is LINEAR (`y = Wx`). For a
// linear operator the column `W_col_j` equals `forward_add(e_j, 0)`, so we can
// materialize `W` column-by-column via probes and compute the exact analytical
// input adjoint `dx_ref[j] = ⟨dy, W_col_j⟩`. No finite-difference step-size
// error, no tape needed on the branch's internals.
//
// Compare that reference to what the hand `backward_add` produces and return
// the worst relative error. This is the general shape of what
// `crate::autodiff::check_layer` does for the concrete `Layer` type, lifted to
// any trainable branch via the trait.
// -----------------------------------------------------------------------------

/// Result of a linearity/gradient grad-check for a `TrainableBranch`.
#[derive(Clone, Copy, Debug)]
pub struct BranchCheck {
    /// Max ‖forward(a x1 + b x2) − a·forward(x1) − b·forward(x2)‖∞ / scale.
    /// Should be ~0 if the branch is truly linear.
    pub linearity_error: f32,
    /// Max relative error of `backward_add` against the reference gradient
    /// assembled from probes of `forward_add`.
    pub adjoint_error: f32,
}

/// Grad-check a `TrainableBranch` against its exact adjoint.
///
/// Runs three probes:
///
/// 1. Linearity: `forward(a x1 + b x2) ≟ a·forward(x1) + b·forward(x2)` with
///    random `a, b`. Any structural non-linearity shows up here.
/// 2. Column probe: for each `j`, `W_col_j = forward(e_j)`. Assemble `W`.
/// 3. Adjoint: `dx_ref[j] = ⟨dy, W_col_j⟩`, compare to `backward_add`'s
///    output. Also verifies the hand-VJP against the exact reference.
///
/// Cost is `O(cols)` forward calls plus one backward call, which is fine at
/// grad-check scales (cols ≤ 128).
pub fn check_trainable_branch<B: TrainableBranch>(
    branch: &mut B,
    x: &[f32],
    dy: &[f32],
) -> BranchCheck {
    let rows = branch.rows();
    let cols = branch.cols();
    assert_eq!(x.len(), cols, "x length must equal branch cols");
    assert_eq!(dy.len(), rows, "dy length must equal branch rows");

    // ---- linearity probe -----------------------------------------------
    let x1: Vec<f32> = x.to_vec();
    // A second, independent-ish direction. Doesn't need to be random for the
    // linearity check; a simple integer sequence works.
    let x2: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.137 - 0.4).collect();
    let a: f32 = 0.7;
    let b: f32 = -0.3;
    let mut yx1 = vec![0f32; rows];
    branch.forward_add(&x1, &mut yx1);
    let mut yx2 = vec![0f32; rows];
    branch.forward_add(&x2, &mut yx2);
    let combo: Vec<f32> = x1.iter().zip(&x2).map(|(u, v)| a * u + b * v).collect();
    let mut y_combo = vec![0f32; rows];
    branch.forward_add(&combo, &mut y_combo);
    let mut lin_worst = 0f32;
    for i in 0..rows {
        let ref_v = a * yx1[i] + b * yx2[i];
        let got = y_combo[i];
        let scale = ref_v.abs().max(got.abs()).max(1e-6);
        let e = (ref_v - got).abs() / scale;
        if e > lin_worst {
            lin_worst = e;
        }
    }

    // ---- assemble W column by column via probes ------------------------
    let mut w = vec![0f32; rows * cols]; // row-major (rows, cols)
    let mut e_j = vec![0f32; cols];
    for j in 0..cols {
        e_j.iter_mut().for_each(|v| *v = 0.0);
        e_j[j] = 1.0;
        let mut y_col = vec![0f32; rows];
        branch.forward_add(&e_j, &mut y_col);
        for i in 0..rows {
            w[i * cols + j] = y_col[i];
        }
    }

    // ---- reference input adjoint dx_ref = Wᵀ dy -----------------------
    let mut dx_ref = vec![0f32; cols];
    for j in 0..cols {
        let mut acc = 0f32;
        for i in 0..rows {
            acc += dy[i] * w[i * cols + j];
        }
        dx_ref[j] = acc;
    }

    // ---- hand VJP: backward_add on this (x, dy) ------------------------
    // `backward_add` also mutates gradient state, but we don't inspect that
    // here — the linearity + adjoint match already implies the hand VJP is
    // consistent with what forward_add exposes.
    branch.zero_grad();
    let mut dx_hand = vec![0f32; cols];
    branch.backward_add(x, dy, &mut dx_hand);
    let mut adj_worst = 0f32;
    for j in 0..cols {
        let a = dx_hand[j];
        let r = dx_ref[j];
        let scale = a.abs().max(r.abs());
        let e = if scale > 1e-3 {
            (a - r).abs() / scale
        } else {
            (a - r).abs()
        };
        if e > adj_worst {
            adj_worst = e;
        }
    }

    BranchCheck {
        linearity_error: lin_worst,
        adjoint_error: adj_worst,
    }
}

// -----------------------------------------------------------------------------
// assert_branch_contract — the standard battery every TrainableBranch impl
// should pass. Matches the semantic-cells `assert_cell_contract` shape: one
// call to grad-check across multiple (x, dy) probes at multiple seeds, with
// tunable tolerances.
// -----------------------------------------------------------------------------

/// Options for the branch contract battery.
#[derive(Clone, Debug)]
pub struct BranchContractOpts {
    /// Number of seeds to sweep.
    pub n_seeds: usize,
    /// Number of (x, dy) probe pairs per seed.
    pub n_probes: usize,
    /// Maximum acceptable linearity error.
    pub linearity_tol: f32,
    /// Maximum acceptable adjoint error.
    pub adjoint_tol: f32,
}

impl Default for BranchContractOpts {
    fn default() -> Self {
        Self {
            n_seeds: 4,
            n_probes: 3,
            linearity_tol: 1e-4,
            adjoint_tol: 1e-3,
        }
    }
}

/// Run the standard contract battery on a `TrainableBranch`.
///
/// `branch_factory(seed)` builds a fresh branch keyed on `seed`. This lets
/// the sweep exercise different parameter draws — a single fixed branch would
/// only prove correctness for that one instance.
///
/// For each seed × probe combination, calls [`check_trainable_branch`] and
/// asserts the linearity and adjoint errors fall inside the configured
/// tolerances. Panics on the first violation with a descriptive message.
pub fn assert_branch_contract<B, F>(branch_factory: F, opts: &BranchContractOpts)
where
    B: TrainableBranch,
    F: Fn(u64) -> B,
{
    for seed in 0..opts.n_seeds as u64 {
        let mut branch = branch_factory(seed);
        let rows = branch.rows();
        let cols = branch.cols();

        for probe_i in 0..opts.n_probes as u64 {
            let x = seeded_uniform_local(seed * 100 + probe_i * 2, cols);
            let dy = seeded_uniform_local(seed * 100 + probe_i * 2 + 1, rows);
            let check = check_trainable_branch(&mut branch, &x, &dy);
            assert!(
                check.linearity_error < opts.linearity_tol,
                "branch contract: linearity error {} exceeded tol {} (seed {}, probe {})",
                check.linearity_error, opts.linearity_tol, seed, probe_i,
            );
            assert!(
                check.adjoint_error < opts.adjoint_tol,
                "branch contract: adjoint error {} exceeded tol {} (seed {}, probe {})",
                check.adjoint_error, opts.adjoint_tol, seed, probe_i,
            );
        }
    }
}

/// LCG-based seeded uniform in `[-0.5, 0.5)`. Matches the semantic-cells
/// `test_util::seeded_uniform` convention. Duplicated here rather than shared
/// so `crate::layer` remains independent of the semantic-cells crate.
fn seeded_uniform_local(seed: u64, n: usize) -> Vec<f32> {
    let mut st = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (st >> 32) as u32;
        let x = (bits as f32) / (u32::MAX as f32) - 0.5;
        out.push(x);
    }
    out
}

