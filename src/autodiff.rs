//! Minimal reverse-mode AD tape (the "reverse graph") — an exact gradient oracle so we can
//! drop finite differences. Index-based Wengert list: each node stores its value and up to
//! two (parent, local-derivative) edges. backward() = one reverse sweep (nodes are pushed in
//! topological order, so parents always have smaller index). This is the concrete form of the
//! adjoint program from AD_AS_DUALITY.md: reverse the let-binding order, Merge†=split.

pub const NONE: usize = usize::MAX;

pub struct Tape {
    pub val: Vec<f32>,
    par: Vec<[(usize, f32); 2]>,
}

impl Tape {
    pub fn new() -> Self { Tape { val: Vec::new(), par: Vec::new() } }
    pub fn leaf(&mut self, v: f32) -> usize {
        self.val.push(v); self.par.push([(NONE, 0.0), (NONE, 0.0)]); self.val.len() - 1
    }
    fn push(&mut self, v: f32, e0: (usize, f32), e1: (usize, f32)) -> usize {
        self.val.push(v); self.par.push([e0, e1]); self.val.len() - 1
    }
    pub fn add(&mut self, a: usize, b: usize) -> usize { let v = self.val[a] + self.val[b]; self.push(v, (a, 1.0), (b, 1.0)) }
    pub fn sub(&mut self, a: usize, b: usize) -> usize { let v = self.val[a] - self.val[b]; self.push(v, (a, 1.0), (b, -1.0)) }
    pub fn mul(&mut self, a: usize, b: usize) -> usize { let v = self.val[a] * self.val[b]; self.push(v, (a, self.val[b]), (b, self.val[a])) }
    pub fn muls(&mut self, a: usize, s: f32) -> usize { let v = self.val[a] * s; self.push(v, (a, s), (NONE, 0.0)) }
    pub fn exp(&mut self, a: usize) -> usize { let v = self.val[a].exp(); self.push(v, (a, v), (NONE, 0.0)) }
    pub fn ln(&mut self, a: usize) -> usize { let v = self.val[a].ln(); self.push(v, (a, 1.0 / self.val[a]), (NONE, 0.0)) }
    pub fn sqrt(&mut self, a: usize) -> usize { let v = self.val[a].sqrt(); self.push(v, (a, 0.5 / v), (NONE, 0.0)) }
    pub fn recip(&mut self, a: usize) -> usize { let v = 1.0 / self.val[a]; self.push(v, (a, -v * v), (NONE, 0.0)) }
    pub fn relu(&mut self, a: usize) -> usize { let x = self.val[a]; let v = if x > 0.0 { x } else { 0.0 }; self.push(v, (a, if x > 0.0 { 1.0 } else { 0.0 }), (NONE, 0.0)) }
    pub fn silu(&mut self, a: usize) -> usize {
        let x = self.val[a]; let s = 1.0 / (1.0 + (-x).exp()); let v = x * s;
        self.push(v, (a, s * (1.0 + x * (1.0 - s))), (NONE, 0.0))
    }

    /// Reverse sweep from `root`; returns grad w.r.t. every node.
    pub fn backward(&self, root: usize) -> Vec<f32> {
        let mut g = vec![0.0f32; self.val.len()];
        g[root] = 1.0;
        for i in (0..self.val.len()).rev() {
            let gi = g[i];
            if gi == 0.0 { continue; }
            for &(p, d) in &self.par[i] {
                if p != NONE { g[p] += gi * d; }
            }
        }
        g
    }
}

/// EXACT gradient check of the core operator Layer = U Vᵀ + S against the reverse-mode tape.
/// Builds y = Sx + U(Vᵀx) on the tape, L = ⟨dy, y⟩, backprops, and compares node grads to the
/// hand-written Layer.backward. Replaces finite differences — agreement is to float roundoff.
pub fn check_layer(seed: u64) -> f32 {
    use crate::layer::{Layer, TrainableBranch};
    use crate::rng::Rng;
    let mut rng = Rng::new(seed);
    let (rows, cols, rank) = (24u32, 16u32, 4usize);
    let live = 120usize;
    let mut lyr = Layer::new(rows, cols, live, rank, 0.3, false, &mut rng);
    let x: Vec<f32> = (0..cols).map(|_| rng.next_normal()).collect();
    let dy: Vec<f32> = (0..rows).map(|_| rng.next_normal()).collect();

    // ---- hand reverse-mode (the code under test) ----
    lyr.zero_grad();
    let dx_hand = lyr.backward(&x, &dy);
    let gval_hand = lyr.s.grad_ref().to_vec();
    let gu_hand = lyr.lr.gu_ref().to_vec();
    let gv_hand = lyr.lr.gv_ref().to_vec();

    // ---- tape oracle ----
    let mut t = Tape::new();
    let xn: Vec<usize> = x.iter().map(|&v| t.leaf(v)).collect();
    let valn: Vec<usize> = lyr.s.val.iter().map(|&v| t.leaf(v)).collect();
    let un: Vec<usize> = lyr.lr.u_ref().iter().map(|&v| t.leaf(v)).collect();
    let vn: Vec<usize> = lyr.lr.v_ref().iter().map(|&v| t.leaf(v)).collect();
    let r = rank;
    // y[row] accumulator nodes
    let zero = t.leaf(0.0);
    let mut y: Vec<usize> = vec![zero; rows as usize];
    // sparse: Sx
    for row in 0..rows as usize {
        let (lo, hi) = (lyr.s.csr.row_ptr[row] as usize, lyr.s.csr.row_ptr[row + 1] as usize);
        let mut acc = zero;
        for off in lo..hi {
            let c = lyr.s.csr.col_idx[off] as usize;
            let term = t.mul(valn[off], xn[c]);
            acc = t.add(acc, term);
        }
        y[row] = acc;
    }
    // low-rank: z = Vᵀx ; U z
    let mut z: Vec<usize> = vec![zero; r];
    for k in 0..r {
        let mut acc = zero;
        for j in 0..cols as usize { let term = t.mul(vn[j * r + k], xn[j]); acc = t.add(acc, term); }
        z[k] = acc;
    }
    for row in 0..rows as usize {
        let mut acc = y[row];
        for k in 0..r { let term = t.mul(un[row * r + k], z[k]); acc = t.add(acc, term); }
        y[row] = acc;
    }
    // L = Σ dy[row]*y[row]
    let mut l = zero;
    for row in 0..rows as usize { let w = t.muls(y[row], dy[row]); l = t.add(l, w); }
    let g = t.backward(l);

    // ---- compare: relative error only where the gradient is non-tiny (else abs error) ----
    let mut worst = 0.0f32;
    let cmp = |a: f32, b: f32, w: &mut f32| {
        let scale = a.abs().max(b.abs());
        let e = if scale > 1e-3 { (a - b).abs() / scale } else { (a - b).abs() }; // abs err for ~0 grads
        if e > *w { *w = e; }
    };
    for c in 0..cols as usize { cmp(dx_hand[c], g[xn[c]], &mut worst); }
    for off in 0..valn.len() { cmp(gval_hand[off], g[valn[off]], &mut worst); }
    for i in 0..un.len() { cmp(gu_hand[i], g[un[i]], &mut worst); }
    for i in 0..vn.len() { cmp(gv_hand[i], g[vn[i]], &mut worst); }
    worst
}

/// Grad-check every branch of a Layer through the generic `check_trainable_branch`
/// oracle. Verifies each linear branch (LowRank, SparseMat, and the merged Layer
/// itself) satisfies both the linearity contract and the hand-VJP correctness
/// against an exact reference gradient assembled from column probes.
///
/// This is the trait-generic sibling of [`check_layer`]. Where `check_layer`
/// grad-checks the concrete `Layer` type via a hand-written tape mirror,
/// `check_layer_branches` treats each branch as opaque and probes it through
/// the `TrainableBranch` interface alone. Same guarantee (up to float
/// roundoff), zero coupling to internal parameter shape.
#[cfg(test)]
pub fn check_layer_branches(seed: u64) -> crate::layer::BranchCheck {
    use crate::layer::{check_trainable_branch, Layer};
    use crate::rng::Rng;
    let mut rng = Rng::new(seed);
    let (rows, cols, rank) = (24u32, 16u32, 4usize);
    let live = 120usize;
    let mut lyr = Layer::new(rows, cols, live, rank, 0.3, false, &mut rng);
    let x: Vec<f32> = (0..cols).map(|_| rng.next_normal()).collect();
    let dy: Vec<f32> = (0..rows).map(|_| rng.next_normal()).collect();

    check_trainable_branch(&mut lyr, &x, &dy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer::{assert_branch_contract, BranchContractOpts, Layer};
    use crate::lowrank::LowRank;
    use crate::rng::Rng;
    use crate::sparse::SparseMat;

    #[test]
    fn check_layer_tape_matches_hand_vjp() {
        let worst = check_layer(0xDEADBEEF);
        assert!(worst < 1e-4, "Layer tape mismatch: worst {}", worst);
    }

    #[test]
    fn lowrank_passes_branch_contract() {
        assert_branch_contract(
            |seed| {
                let mut rng = Rng::new(seed);
                LowRank::new(20, 12, 3, &mut rng)
            },
            &BranchContractOpts {
                linearity_tol: 5e-5,
                adjoint_tol: 1e-4,
                ..BranchContractOpts::default()
            },
        );
    }

    #[test]
    fn sparsemat_passes_branch_contract() {
        assert_branch_contract(
            |seed| {
                let mut rng = Rng::new(seed);
                SparseMat::new_random(18, 10, 80, 0.3, &mut rng)
            },
            &BranchContractOpts {
                linearity_tol: 5e-5,
                adjoint_tol: 1e-4,
                ..BranchContractOpts::default()
            },
        );
    }

    #[test]
    fn layer_passes_branch_contract() {
        assert_branch_contract(
            |seed| {
                let mut rng = Rng::new(seed);
                Layer::new(16, 12, 40, 2, 0.3, false, &mut rng)
            },
            &BranchContractOpts {
                linearity_tol: 5e-5,
                adjoint_tol: 1e-4,
                ..BranchContractOpts::default()
            },
        );
    }

    #[test]
    fn many_seeds_all_check() {
        for seed in 0..8u64 {
            let worst = check_layer(seed);
            assert!(worst < 1e-4, "check_layer seed {seed} worst {worst}");
        }
    }
}
