//! Electrical-flow substrate for path admission.
//!
//! This module deliberately models an undirected, non-negative functional shadow graph.
//! The neural dataflow graph may remain directed and signed; those semantics must not be
//! smuggled into a symmetric graph Laplacian.  Given conductances `c_e > 0` and a balanced
//! terminal demand `b`, it solves
//!
//! ```text
//! L(c) phi = b
//! ```
//!
//! with grounded conjugate gradients and either normalized-Jacobi or reusable randomized
//! approximate-Cholesky preconditioning. Existing-route paths are
//! sampled from positive electrical current.  Candidate-edge novelty is the pre-insertion
//! quantity `c_candidate * R_eff(u,v)`; the candidate's leverage after insertion is
//! `novelty / (1 + novelty)`.

use crate::sampling::Rng;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub u: usize,
    pub v: usize,
    pub conductance: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct CgConfig {
    pub relative_tolerance: f64,
    pub max_iterations: usize,
}

impl Default for CgConfig {
    fn default() -> Self {
        Self {
            relative_tolerance: 1.0e-9,
            max_iterations: 2_000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveStats {
    pub iterations: usize,
    pub relative_residual: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ElectricalSolution {
    pub potential: Vec<f64>,
    /// Signed current in the stored edge orientation `u -> v`.
    pub edge_current: Vec<f64>,
    pub stats: SolveStats,
}

/// One executable route through the stored neural edge orientations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CurrentPath {
    pub nodes: Vec<usize>,
    pub edges: Vec<usize>,
}

/// The union of sampled complete routes. `edge_mask[e]` is the proposed sparse linear
/// support; retaining the individual paths makes coverage and redundancy auditable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathSupport {
    pub edge_mask: Vec<bool>,
    pub paths: Vec<CurrentPath>,
}

/// Compact path-membership labels for functional-graph nodes. Two covered nodes form a
/// cross-path pair when they occur in sampled routes but share no route identifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathMembership {
    node_count: usize,
    words_per_node: usize,
    bits: Vec<u64>,
}

impl PathMembership {
    pub fn is_covered(&self, node: usize) -> bool {
        node < self.node_count
            && self.bits[node * self.words_per_node..(node + 1) * self.words_per_node]
                .iter()
                .any(|&word| word != 0)
    }

    pub fn share_path(&self, u: usize, v: usize) -> bool {
        if u >= self.node_count || v >= self.node_count {
            return false;
        }
        let a = &self.bits[u * self.words_per_node..(u + 1) * self.words_per_node];
        let b = &self.bits[v * self.words_per_node..(v + 1) * self.words_per_node];
        a.iter().zip(b).any(|(&x, &y)| x & y != 0)
    }

    pub fn is_cross_path_pair(&self, u: usize, v: usize) -> bool {
        self.is_covered(u) && self.is_covered(v) && !self.share_path(u, v)
    }
}

impl PathSupport {
    /// Label every covered node by all sampled paths that visit it. The bitset scales past
    /// 64 paths without hashing, and its layout is deterministic for reproducible arms.
    pub fn node_membership(&self, node_count: usize) -> Result<PathMembership, Error> {
        let words_per_node = self.paths.len().div_ceil(64).max(1);
        let mut bits = vec![0u64; node_count * words_per_node];
        for (path_id, path) in self.paths.iter().enumerate() {
            for &node in &path.nodes {
                if node >= node_count {
                    return Err(Error::BadPathNode {
                        path: path_id,
                        node,
                    });
                }
                bits[node * words_per_node + path_id / 64] |= 1u64 << (path_id % 64);
            }
        }
        Ok(PathMembership {
            node_count,
            words_per_node,
            bits,
        })
    }
}

/// Johnson--Lindenstrauss embedding of resistance distance. For each random Rademacher
/// edge vector q, solve `L z = B^T C^(1/2) q / sqrt(k)`. Then
/// `||z_u-z_v||^2` is an unbiased estimator of effective resistance.
#[derive(Clone, Debug)]
pub struct ResistanceSketch {
    node_count: usize,
    dimensions: usize,
    coordinates: Vec<f64>, // dimension-major
    pub total_solve_iterations: usize,
    pub worst_relative_residual: f64,
}

impl ResistanceSketch {
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }
    pub fn estimate(&self, u: usize, v: usize) -> Result<f64, Error> {
        if u >= self.node_count || v >= self.node_count || u == v {
            return Err(Error::InvalidCandidate {
                u,
                v,
                conductance: 1.0,
            });
        }
        Ok((0..self.dimensions)
            .map(|k| {
                let d = self.coordinates[k * self.node_count + u]
                    - self.coordinates[k * self.node_count + v];
                d * d
            })
            .sum())
    }
    pub fn novelty(&self, u: usize, v: usize, candidate_conductance: f64) -> Result<f64, Error> {
        if !candidate_conductance.is_finite() || candidate_conductance <= 0.0 {
            return Err(Error::InvalidCandidate {
                u,
                v,
                conductance: candidate_conductance,
            });
        }
        Ok(candidate_conductance * self.estimate(u, v)?)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    EmptyGraph,
    BadEndpoint {
        edge: usize,
        endpoint: usize,
    },
    SelfLoop {
        edge: usize,
        node: usize,
    },
    InvalidConductance {
        edge: usize,
        conductance: f64,
    },
    Disconnected,
    DemandLength {
        expected: usize,
        actual: usize,
    },
    NonFiniteDemand {
        node: usize,
        value: f64,
    },
    NonFinitePotential {
        node: usize,
        value: f64,
    },
    NonFiniteEnergy {
        side: &'static str,
        index: usize,
        value: f32,
    },
    UnbalancedDemand {
        sum: f64,
    },
    InvalidSolverConfig,
    ApproxChol(String),
    SolverBreakdown {
        iteration: usize,
    },
    DidNotConverge {
        iterations: usize,
        relative_residual: f64,
    },
    InvalidCandidate {
        u: usize,
        v: usize,
        conductance: f64,
    },
    ZeroTerminalMass {
        side: &'static str,
    },
    NoSource,
    PathStalled {
        node: usize,
    },
    PathTooLong,
    ZeroPathBudget,
    BadPathNode {
        path: usize,
        node: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Debug)]
pub struct Network {
    node_count: usize,
    edges: Vec<Edge>,
    /// Flat symmetric adjacency in compressed sparse row form. Each undirected edge has
    /// two adjacency entries; `adjacent_node[k]` and `adjacent_edge[k]` are parallel.
    row_ptr: Vec<usize>,
    adjacent_node: Vec<usize>,
    adjacent_edge: Vec<usize>,
    degree: Vec<f64>,
}

/// Reusable randomized approximate-Cholesky factor for the graph Laplacian.
///
/// This is the Kyng--Sachdeva / Gao--Kyng--Spielman elimination path: it avoids a
/// low-stretch spanning tree and is reused across the terminal solve and every
/// resistance-sketch right-hand side in one G8 collection.
#[derive(Clone, Debug)]
pub struct ApproxCholPreconditioner {
    factor: approx_chol::Factor<f64>,
    pub split_merge: Option<u32>,
}

impl ApproxCholPreconditioner {
    pub fn node_count(&self) -> usize {
        self.factor.original_n()
    }
    pub fn factor_steps(&self) -> usize {
        self.factor.n_steps()
    }

    fn apply_grounded(&self, residual: &[f64], ground: usize) -> Result<Vec<f64>, Error> {
        // A grounded residual omits the ground equation. Restore its balancing entry before
        // applying a singular-Laplacian pseudoinverse, then choose the grounded gauge.
        let mut balanced = residual.to_vec();
        balanced[ground] = -balanced
            .iter()
            .enumerate()
            .filter(|(u, _)| *u != ground)
            .map(|(_, &x)| x)
            .sum::<f64>();
        let mut z = self
            .factor
            .solve(&balanced)
            .map_err(|e| Error::ApproxChol(e.to_string()))?;
        let shift = z[ground];
        for x in &mut z {
            *x -= shift;
        }
        z[ground] = 0.0;
        Ok(z)
    }
}

enum Preconditioner<'a> {
    Tree(&'a TreePreconditioner),
    ApproxChol(&'a ApproxCholPreconditioner),
}

/// Exact inverse of a sampled spanning-tree Laplacian, used as a PCG preconditioner.
/// `total_stretch` is measured against the full graph; the sampler returns the lowest
/// measured tree among its trials. This is a practical low-stretch heuristic, not the
/// Abraham--Neiman worst-case construction.
#[derive(Clone, Debug)]
pub struct TreePreconditioner {
    parent: Vec<usize>,
    parent_conductance: Vec<f64>,
    order: Vec<usize>,
    root: usize,
    pub tree_edges: Vec<usize>,
    pub total_stretch: f64,
}

impl TreePreconditioner {
    pub fn node_count(&self) -> usize {
        self.parent.len()
    }

    fn apply(&self, rhs: &[f64]) -> Vec<f64> {
        let mut flow = rhs.to_vec();
        flow[self.root] = 0.0;
        for &u in self.order.iter().rev() {
            if u != self.root {
                flow[self.parent[u]] += flow[u];
            }
        }
        let mut z = vec![0.0; rhs.len()];
        for &u in &self.order {
            if u != self.root {
                z[u] = z[self.parent[u]] + flow[u] / self.parent_conductance[u];
            }
        }
        z
    }
}

struct Dsu {
    p: Vec<usize>,
    rank: Vec<u8>,
}
impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            p: (0..n).collect(),
            rank: vec![0; n],
        }
    }
    fn find(&mut self, x: usize) -> usize {
        if self.p[x] != x {
            let r = self.find(self.p[x]);
            self.p[x] = r;
        }
        self.p[x]
    }
    fn union(&mut self, a: usize, b: usize) -> bool {
        let (mut a, mut b) = (self.find(a), self.find(b));
        if a == b {
            return false;
        }
        if self.rank[a] < self.rank[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.p[b] = a;
        if self.rank[a] == self.rank[b] {
            self.rank[a] += 1;
        }
        true
    }
}

impl Network {
    pub fn new(node_count: usize, edges: Vec<Edge>) -> Result<Self, Error> {
        if node_count == 0 {
            return Err(Error::EmptyGraph);
        }
        let mut adjacency_count = vec![0usize; node_count];
        let mut degree = vec![0.0; node_count];
        for (index, edge) in edges.iter().enumerate() {
            if edge.u >= node_count {
                return Err(Error::BadEndpoint {
                    edge: index,
                    endpoint: edge.u,
                });
            }
            if edge.v >= node_count {
                return Err(Error::BadEndpoint {
                    edge: index,
                    endpoint: edge.v,
                });
            }
            if edge.u == edge.v {
                return Err(Error::SelfLoop {
                    edge: index,
                    node: edge.u,
                });
            }
            if !edge.conductance.is_finite() || edge.conductance <= 0.0 {
                return Err(Error::InvalidConductance {
                    edge: index,
                    conductance: edge.conductance,
                });
            }
            adjacency_count[edge.u] += 1;
            adjacency_count[edge.v] += 1;
            degree[edge.u] += edge.conductance;
            degree[edge.v] += edge.conductance;
        }
        let mut row_ptr = vec![0usize; node_count + 1];
        for u in 0..node_count {
            row_ptr[u + 1] = row_ptr[u] + adjacency_count[u];
        }
        let mut adjacent_node = vec![0usize; row_ptr[node_count]];
        let mut adjacent_edge = vec![0usize; row_ptr[node_count]];
        let mut cursor = row_ptr[..node_count].to_vec();
        for (index, edge) in edges.iter().enumerate() {
            let uv = cursor[edge.u];
            adjacent_node[uv] = edge.v;
            adjacent_edge[uv] = index;
            cursor[edge.u] += 1;
            let vu = cursor[edge.v];
            adjacent_node[vu] = edge.u;
            adjacent_edge[vu] = index;
            cursor[edge.v] += 1;
        }
        let network = Self {
            node_count,
            edges,
            row_ptr,
            adjacent_node,
            adjacent_edge,
            degree,
        };
        if !network.is_connected() {
            return Err(Error::Disconnected);
        }
        Ok(network)
    }

    pub fn node_count(&self) -> usize {
        self.node_count
    }

    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    pub fn packed_storage_bytes(&self) -> usize {
        self.edges.len() * std::mem::size_of::<Edge>()
            + self.row_ptr.len() * std::mem::size_of::<usize>()
            + self.adjacent_node.len() * std::mem::size_of::<usize>()
            + self.adjacent_edge.len() * std::mem::size_of::<usize>()
            + self.degree.len() * std::mem::size_of::<f64>()
    }

    /// Build an approximate-Cholesky Laplacian factor. `split_merge=None` selects AC;
    /// `Some(k)` selects the denser AC2(k) factor.
    pub fn approx_chol_preconditioner(
        &self,
        seed: u64,
        split_merge: Option<u32>,
    ) -> Result<ApproxCholPreconditioner, Error> {
        if split_merge == Some(0) {
            return Err(Error::InvalidSolverConfig);
        }
        if self.node_count > u32::MAX as usize {
            return Err(Error::ApproxChol(
                "node count exceeds approximate-Cholesky u32 index space".to_string(),
            ));
        }
        let mut row_ptrs = Vec::<u32>::with_capacity(self.node_count + 1);
        let mut col_indices = Vec::<u32>::with_capacity(self.adjacent_node.len() + self.node_count);
        let mut values = Vec::<f64>::with_capacity(self.adjacent_node.len() + self.node_count);
        row_ptrs.push(0);
        for u in 0..self.node_count {
            col_indices.push(u as u32);
            values.push(self.degree[u]);
            for k in self.row_ptr[u]..self.row_ptr[u + 1] {
                col_indices.push(self.adjacent_node[k] as u32);
                values.push(-self.edges[self.adjacent_edge[k]].conductance);
            }
            let end = u32::try_from(col_indices.len()).map_err(|_| {
                Error::ApproxChol(
                    "Laplacian nonzero count exceeds approximate-Cholesky u32 index space"
                        .to_string(),
                )
            })?;
            row_ptrs.push(end);
        }
        let csr =
            approx_chol::CsrRef::new(&row_ptrs, &col_indices, &values, self.node_count as u32)
                .map_err(|e| Error::ApproxChol(e.to_string()))?;
        let factor = approx_chol::factorize_with(csr, approx_chol::Config { seed, split_merge })
            .map_err(|e| Error::ApproxChol(e.to_string()))?;
        Ok(ApproxCholPreconditioner {
            factor,
            split_merge,
        })
    }

    /// Sample conductance-biased spanning trees and retain the one with least measured
    /// total stretch. Trial zero is the deterministic maximum-conductance tree; later
    /// trials use exponential clocks `-ln(U)/c_e`. The measured objective is exact.
    pub fn sample_low_stretch_tree(
        &self,
        trials: usize,
        rng: &mut Rng,
    ) -> Result<TreePreconditioner, Error> {
        if trials == 0 {
            return Err(Error::ZeroPathBudget);
        }
        let mut best: Option<TreePreconditioner> = None;
        for trial in 0..trials {
            let mut ranked: Vec<(f64, usize)> = self
                .edges
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    let key = if trial == 0 {
                        -e.conductance
                    } else {
                        -(rng.next_f32() as f64).max(1e-12).ln() / e.conductance
                    };
                    (key, i)
                })
                .collect();
            ranked.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });
            let mut dsu = Dsu::new(self.node_count);
            let mut tree_edges = Vec::with_capacity(self.node_count - 1);
            for (_, ei) in ranked {
                let e = self.edges[ei];
                if dsu.union(e.u, e.v) {
                    tree_edges.push(ei);
                }
                if tree_edges.len() + 1 == self.node_count {
                    break;
                }
            }
            if tree_edges.len() + 1 != self.node_count {
                return Err(Error::Disconnected);
            }
            let candidate = self.build_tree(tree_edges);
            if best
                .as_ref()
                .map(|b| candidate.total_stretch < b.total_stretch)
                .unwrap_or(true)
            {
                best = Some(candidate);
            }
        }
        Ok(best.expect("trials > 0"))
    }

    fn build_tree(&self, tree_edges: Vec<usize>) -> TreePreconditioner {
        let root = self.node_count - 1;
        let mut adj = vec![Vec::<(usize, f64)>::new(); self.node_count];
        for &ei in &tree_edges {
            let e = self.edges[ei];
            adj[e.u].push((e.v, e.conductance));
            adj[e.v].push((e.u, e.conductance));
        }
        let mut parent = vec![root; self.node_count];
        let mut parent_conductance = vec![f64::INFINITY; self.node_count];
        let mut depth = vec![0usize; self.node_count];
        let mut resistance_depth = vec![0.0; self.node_count];
        let mut order = vec![root];
        let mut cursor = 0;
        while cursor < order.len() {
            let u = order[cursor];
            cursor += 1;
            for &(v, c) in &adj[u] {
                if v == parent[u] || v == root {
                    continue;
                }
                parent[v] = u;
                parent_conductance[v] = c;
                depth[v] = depth[u] + 1;
                resistance_depth[v] = resistance_depth[u] + 1.0 / c;
                order.push(v);
            }
        }
        let levels = (usize::BITS - self.node_count.max(1).leading_zeros()) as usize;
        let mut up = vec![parent.clone()];
        for k in 1..levels {
            let prev = &up[k - 1];
            up.push((0..self.node_count).map(|u| prev[prev[u]]).collect());
        }
        let lca = |mut a: usize, mut b: usize| -> usize {
            if depth[a] < depth[b] {
                std::mem::swap(&mut a, &mut b);
            }
            let diff = depth[a] - depth[b];
            for k in 0..levels {
                if (diff >> k) & 1 == 1 {
                    a = up[k][a];
                }
            }
            if a == b {
                return a;
            }
            for k in (0..levels).rev() {
                if up[k][a] != up[k][b] {
                    a = up[k][a];
                    b = up[k][b];
                }
            }
            parent[a]
        };
        let total_stretch = self
            .edges
            .iter()
            .map(|e| {
                let w = lca(e.u, e.v);
                e.conductance
                    * (resistance_depth[e.u] + resistance_depth[e.v] - 2.0 * resistance_depth[w])
            })
            .sum();
        TreePreconditioner {
            parent,
            parent_conductance,
            order,
            root,
            tree_edges,
            total_stretch,
        }
    }

    fn is_connected(&self) -> bool {
        let mut seen = vec![false; self.node_count];
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(u) = stack.pop() {
            for k in self.row_ptr[u]..self.row_ptr[u + 1] {
                let v = self.adjacent_node[k];
                if !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
        seen.into_iter().all(|x| x)
    }

    fn validate_demand(&self, demand: &[f64]) -> Result<(), Error> {
        if demand.len() != self.node_count {
            return Err(Error::DemandLength {
                expected: self.node_count,
                actual: demand.len(),
            });
        }
        let mut sum = 0.0;
        let mut l1 = 0.0;
        for (node, &value) in demand.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::NonFiniteDemand { node, value });
            }
            sum += value;
            l1 += value.abs();
        }
        if sum.abs() > 1.0e-12 * l1.max(1.0) {
            return Err(Error::UnbalancedDemand { sum });
        }
        Ok(())
    }

    fn laplacian_mul(&self, x: &[f64], out: &mut [f64], ground: usize) {
        out.fill(0.0);
        for edge in &self.edges {
            let drop = edge.conductance * (x[edge.u] - x[edge.v]);
            out[edge.u] += drop;
            out[edge.v] -= drop;
        }
        // The grounded variable is excluded from the reduced system.
        out[ground] = 0.0;
    }

    /// Multiply by the symmetrically normalized reduced Laplacian
    /// `D^-1/2 L D^-1/2`.  Solving in these coordinates is algebraically the
    /// Jacobi-preconditioned electrical problem, but avoids forming enormous potentials
    /// beside high-conductance tiles and then losing their small residual by subtraction.
    fn normalized_laplacian_mul(
        &self,
        y: &[f64],
        out: &mut [f64],
        ground: usize,
        scratch: &mut [f64],
    ) {
        for u in 0..self.node_count {
            scratch[u] = if u == ground {
                0.0
            } else {
                y[u] / self.degree[u].sqrt()
            };
        }
        self.laplacian_mul(scratch, out, ground);
        for u in 0..self.node_count {
            if u != ground {
                out[u] /= self.degree[u].sqrt();
            }
        }
    }

    pub fn solve(&self, demand: &[f64], config: CgConfig) -> Result<ElectricalSolution, Error> {
        self.solve_normalized(demand, &vec![0.0; self.node_count], config)
    }

    /// Warm-started solve. Reusing the previous collection's potential is the production
    /// path; rebuilding from zero every collection discards temporal coherence.
    pub fn solve_with_initial(
        &self,
        demand: &[f64],
        initial_potential: &[f64],
        config: CgConfig,
    ) -> Result<ElectricalSolution, Error> {
        self.solve_normalized(demand, initial_potential, config)
    }

    fn solve_normalized(
        &self,
        demand: &[f64],
        initial_potential: &[f64],
        config: CgConfig,
    ) -> Result<ElectricalSolution, Error> {
        self.validate_demand(demand)?;
        if initial_potential.len() != self.node_count {
            return Err(Error::DemandLength {
                expected: self.node_count,
                actual: initial_potential.len(),
            });
        }
        if !config.relative_tolerance.is_finite()
            || config.relative_tolerance <= 0.0
            || config.max_iterations == 0
        {
            return Err(Error::InvalidSolverConfig);
        }
        for (node, &value) in initial_potential.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::NonFinitePotential { node, value });
            }
        }
        let ground = self.node_count - 1;
        let shift = initial_potential[ground];
        let mut potential: Vec<f64> = initial_potential.iter().map(|x| x - shift).collect();
        potential[ground] = 0.0;
        let mut y: Vec<f64> = (0..self.node_count)
            .map(|u| {
                if u == ground {
                    0.0
                } else {
                    potential[u] * self.degree[u].sqrt()
                }
            })
            .collect();
        let rhs: Vec<f64> = (0..self.node_count)
            .map(|u| {
                if u == ground {
                    0.0
                } else {
                    demand[u] / self.degree[u].sqrt()
                }
            })
            .collect();
        let norm_b = demand
            .iter()
            .enumerate()
            .filter(|(u, _)| *u != ground)
            .map(|(_, x)| x * x)
            .sum::<f64>()
            .sqrt();
        if norm_b == 0.0 {
            return Ok(ElectricalSolution {
                potential: vec![0.0; self.node_count],
                edge_current: vec![0.0; self.edges.len()],
                stats: SolveStats {
                    iterations: 0,
                    relative_residual: 0.0,
                },
            });
        }
        let mut product = vec![0.0; self.node_count];
        let mut scratch = vec![0.0; self.node_count];
        self.normalized_laplacian_mul(&y, &mut product, ground, &mut scratch);
        let mut residual: Vec<f64> = rhs.iter().zip(&product).map(|(b, ay)| b - ay).collect();
        residual[ground] = 0.0;
        let initial_relative = residual
            .iter()
            .enumerate()
            .filter(|(u, _)| *u != ground)
            .map(|(u, r)| (r * self.degree[u].sqrt()).powi(2))
            .sum::<f64>()
            .sqrt()
            / norm_b;
        if initial_relative <= config.relative_tolerance {
            return Ok(ElectricalSolution {
                edge_current: self.currents(&potential),
                potential,
                stats: SolveStats {
                    iterations: 0,
                    relative_residual: initial_relative,
                },
            });
        }
        let mut direction = residual.clone();
        let mut rr = dot(&residual, &residual);
        for iteration in 1..=config.max_iterations {
            self.normalized_laplacian_mul(&direction, &mut product, ground, &mut scratch);
            let curvature = dot(&direction, &product);
            if !curvature.is_finite() || curvature <= 0.0 || !rr.is_finite() {
                return Err(Error::SolverBreakdown { iteration });
            }
            let alpha = rr / curvature;
            for u in 0..self.node_count {
                y[u] += alpha * direction[u];
                residual[u] -= alpha * product[u];
            }
            y[ground] = 0.0;
            residual[ground] = 0.0;

            // Verify against the physical equation, not merely the CG recurrence.
            if iteration % 512 == 0
                || dot(&residual, &residual).sqrt()
                    <= config.relative_tolerance * dot(&rhs, &rhs).sqrt()
            {
                for u in 0..self.node_count {
                    potential[u] = if u == ground {
                        0.0
                    } else {
                        y[u] / self.degree[u].sqrt()
                    };
                }
                self.laplacian_mul(&potential, &mut product, ground);
                let physical: Vec<f64> = demand
                    .iter()
                    .zip(&product)
                    .enumerate()
                    .map(|(u, (b, ax))| if u == ground { 0.0 } else { b - ax })
                    .collect();
                let relative = dot(&physical, &physical).sqrt() / norm_b;
                if relative <= config.relative_tolerance {
                    return Ok(ElectricalSolution {
                        edge_current: self.currents(&potential),
                        potential,
                        stats: SolveStats {
                            iterations: iteration,
                            relative_residual: relative,
                        },
                    });
                }
                // Reliable restart in normalized coordinates.
                for u in 0..self.node_count {
                    residual[u] = if u == ground {
                        0.0
                    } else {
                        physical[u] / self.degree[u].sqrt()
                    };
                }
                direction.clone_from(&residual);
                rr = dot(&residual, &residual);
                continue;
            }
            let next_rr = dot(&residual, &residual);
            if !next_rr.is_finite() || rr == 0.0 {
                return Err(Error::SolverBreakdown { iteration });
            }
            let beta = next_rr / rr;
            for u in 0..self.node_count {
                direction[u] = residual[u] + beta * direction[u];
            }
            direction[ground] = 0.0;
            rr = next_rr;
        }
        for u in 0..self.node_count {
            potential[u] = if u == ground {
                0.0
            } else {
                y[u] / self.degree[u].sqrt()
            };
        }
        self.laplacian_mul(&potential, &mut product, ground);
        let relative = demand
            .iter()
            .zip(&product)
            .enumerate()
            .filter(|(u, _)| *u != ground)
            .map(|(_, (b, ax))| (b - ax) * (b - ax))
            .sum::<f64>()
            .sqrt()
            / norm_b;
        Err(Error::DidNotConverge {
            iterations: config.max_iterations,
            relative_residual: relative,
        })
    }

    /// PCG with an exact sampled-tree Laplacian inverse. The tree must come from this
    /// network (node count is checked; callers retain edge/stretches for provenance).
    pub fn solve_with_tree(
        &self,
        demand: &[f64],
        initial_potential: &[f64],
        config: CgConfig,
        tree: &TreePreconditioner,
    ) -> Result<ElectricalSolution, Error> {
        if tree.node_count() != self.node_count {
            return Err(Error::DemandLength {
                expected: self.node_count,
                actual: tree.node_count(),
            });
        }
        self.solve_preconditioned(
            demand,
            initial_potential,
            config,
            Preconditioner::Tree(tree),
        )
    }

    /// PCG with a reusable approximate-Cholesky factor.
    pub fn solve_with_approx_chol(
        &self,
        demand: &[f64],
        initial_potential: &[f64],
        config: CgConfig,
        factor: &ApproxCholPreconditioner,
    ) -> Result<ElectricalSolution, Error> {
        if factor.node_count() != self.node_count {
            return Err(Error::DemandLength {
                expected: self.node_count,
                actual: factor.node_count(),
            });
        }
        self.solve_preconditioned(
            demand,
            initial_potential,
            config,
            Preconditioner::ApproxChol(factor),
        )
    }

    fn solve_preconditioned(
        &self,
        demand: &[f64],
        initial_potential: &[f64],
        config: CgConfig,
        preconditioner: Preconditioner<'_>,
    ) -> Result<ElectricalSolution, Error> {
        self.validate_demand(demand)?;
        if initial_potential.len() != self.node_count {
            return Err(Error::DemandLength {
                expected: self.node_count,
                actual: initial_potential.len(),
            });
        }
        for (node, &value) in initial_potential.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::NonFinitePotential { node, value });
            }
        }
        if !config.relative_tolerance.is_finite()
            || config.relative_tolerance <= 0.0
            || config.max_iterations == 0
        {
            return Err(Error::InvalidSolverConfig);
        }

        let ground = self.node_count - 1;
        let mut potential = initial_potential.to_vec();
        let ground_shift = potential[ground];
        for value in &mut potential {
            *value -= ground_shift;
        }
        let mut product = vec![0.0; self.node_count];
        self.laplacian_mul(&potential, &mut product, ground);
        let mut residual: Vec<f64> = demand.iter().zip(&product).map(|(b, ax)| b - ax).collect();
        residual[ground] = 0.0;
        let mut reduced_demand = demand.to_vec();
        reduced_demand[ground] = 0.0;
        let norm_b = dot(&reduced_demand, &reduced_demand).sqrt();
        if norm_b == 0.0 {
            potential.fill(0.0);
            return Ok(ElectricalSolution {
                edge_current: vec![0.0; self.edges.len()],
                potential,
                stats: SolveStats {
                    iterations: 0,
                    relative_residual: 0.0,
                },
            });
        }
        let initial_relative_residual = dot(&residual, &residual).sqrt() / norm_b;
        if initial_relative_residual <= config.relative_tolerance {
            return Ok(ElectricalSolution {
                edge_current: self.currents(&potential),
                potential,
                stats: SolveStats {
                    iterations: 0,
                    relative_residual: initial_relative_residual,
                },
            });
        }

        let apply = |residual: &[f64]| -> Result<Vec<f64>, Error> {
            match preconditioner {
                Preconditioner::Tree(t) => Ok(t.apply(residual)),
                Preconditioner::ApproxChol(f) => f.apply_grounded(residual, ground),
            }
        };
        let mut z = apply(&residual)?;
        let mut direction = z.clone();
        let mut rz = dot(&residual, &z);
        let mut relative_residual;

        for iteration in 1..=config.max_iterations {
            self.laplacian_mul(&direction, &mut product, ground);
            let curvature = dot(&direction, &product);
            if !curvature.is_finite() || curvature <= 0.0 || !rz.is_finite() {
                return Err(Error::SolverBreakdown { iteration });
            }
            let alpha = rz / curvature;
            for u in 0..self.node_count {
                potential[u] += alpha * direction[u];
                residual[u] -= alpha * product[u];
            }
            potential[ground] = 0.0;
            residual[ground] = 0.0;
            relative_residual = dot(&residual, &residual).sqrt() / norm_b;
            // Long, high-dynamic-range functional graphs lose conjugacy if the residual
            // is updated only by recurrence.  Periodically replace it with b-Ax and
            // restart PCG.  This changes no electrical objective; it prevents roundoff
            // from turning a converging solve into the false divergence observed after
            // ring conductances had several training collections of history. A claimed
            // convergence is always checked the same way; recurrence residuals are not
            // accepted as physical KCL evidence.
            if relative_residual <= config.relative_tolerance || iteration % 64 == 0 {
                self.laplacian_mul(&potential, &mut product, ground);
                for u in 0..self.node_count {
                    residual[u] = demand[u] - product[u];
                }
                residual[ground] = 0.0;
                relative_residual = dot(&residual, &residual).sqrt() / norm_b;
                if relative_residual <= config.relative_tolerance {
                    let edge_current = self.currents(&potential);
                    return Ok(ElectricalSolution {
                        potential,
                        edge_current,
                        stats: SolveStats {
                            iterations: iteration,
                            relative_residual,
                        },
                    });
                }
                z = apply(&residual)?;
                direction.clone_from(&z);
                direction[ground] = 0.0;
                rz = dot(&residual, &z);
                if !rz.is_finite() || rz <= 0.0 {
                    return Err(Error::SolverBreakdown { iteration });
                }
                continue;
            }
            z = apply(&residual)?;
            let next_rz = dot(&residual, &z);
            if !next_rz.is_finite() || rz == 0.0 {
                return Err(Error::SolverBreakdown { iteration });
            }
            let beta = next_rz / rz;
            for u in 0..self.node_count {
                direction[u] = z[u] + beta * direction[u];
            }
            direction[ground] = 0.0;
            rz = next_rz;
        }

        // Report a true residual, rather than the recursively accumulated estimate.
        self.laplacian_mul(&potential, &mut product, ground);
        for u in 0..self.node_count {
            residual[u] = demand[u] - product[u];
        }
        residual[ground] = 0.0;
        relative_residual = dot(&residual, &residual).sqrt() / norm_b;
        Err(Error::DidNotConverge {
            iterations: config.max_iterations,
            relative_residual,
        })
    }

    pub fn currents(&self, potential: &[f64]) -> Vec<f64> {
        assert_eq!(potential.len(), self.node_count);
        self.edges
            .iter()
            .map(|edge| edge.conductance * (potential[edge.u] - potential[edge.v]))
            .collect()
    }

    /// Fraction of absolute electrical current that opposes the stored edge orientation.
    /// The Laplacian is intentionally undirected; a neural path sampler must separately
    /// check that its electrical flow respects causal dataflow. Zero is perfectly aligned.
    pub fn reverse_current_fraction(&self, edge_current: &[f64]) -> f64 {
        assert_eq!(edge_current.len(), self.edges.len());
        let total: f64 = edge_current.iter().map(|x| x.abs()).sum();
        if total == 0.0 {
            0.0
        } else {
            edge_current.iter().map(|&x| (-x).max(0.0)).sum::<f64>() / total
        }
    }

    /// Exact resistance query: one solve per endpoint pair.  Production G8 should replace
    /// many such calls with a resistance embedding/sketch, not pretend one terminal-flow
    /// solve supplies every candidate resistance.
    pub fn effective_resistance(
        &self,
        u: usize,
        v: usize,
        config: CgConfig,
    ) -> Result<(f64, SolveStats), Error> {
        if u >= self.node_count || v >= self.node_count || u == v {
            return Err(Error::InvalidCandidate {
                u,
                v,
                conductance: 1.0,
            });
        }
        let mut demand = vec![0.0; self.node_count];
        demand[u] = 1.0;
        demand[v] = -1.0;
        let solution = self.solve(&demand, config)?;
        Ok((
            (solution.potential[u] - solution.potential[v]).max(0.0),
            solution.stats,
        ))
    }

    pub fn candidate_novelty(
        &self,
        u: usize,
        v: usize,
        candidate_conductance: f64,
        config: CgConfig,
    ) -> Result<(f64, SolveStats), Error> {
        if !candidate_conductance.is_finite() || candidate_conductance <= 0.0 {
            return Err(Error::InvalidCandidate {
                u,
                v,
                conductance: candidate_conductance,
            });
        }
        let (resistance, stats) = self.effective_resistance(u, v, config)?;
        Ok((candidate_conductance * resistance, stats))
    }

    /// Build a batched resistance-distance sketch. This is the production-scale alternative
    /// to one exact Laplacian solve per birth candidate; accuracy is controlled explicitly
    /// by `dimensions`, not hidden behind a heuristic label.
    pub fn resistance_sketch(
        &self,
        dimensions: usize,
        config: CgConfig,
        rng: &mut Rng,
    ) -> Result<ResistanceSketch, Error> {
        self.resistance_sketch_impl(dimensions, config, rng, None)
    }

    /// Resistance sketch sharing one approximate-Cholesky factor across all dimensions.
    pub fn resistance_sketch_with_approx_chol(
        &self,
        dimensions: usize,
        config: CgConfig,
        rng: &mut Rng,
        factor: &ApproxCholPreconditioner,
    ) -> Result<ResistanceSketch, Error> {
        if factor.node_count() != self.node_count {
            return Err(Error::DemandLength {
                expected: self.node_count,
                actual: factor.node_count(),
            });
        }
        self.resistance_sketch_impl(dimensions, config, rng, Some(factor))
    }

    fn resistance_sketch_impl(
        &self,
        dimensions: usize,
        config: CgConfig,
        rng: &mut Rng,
        factor: Option<&ApproxCholPreconditioner>,
    ) -> Result<ResistanceSketch, Error> {
        if dimensions == 0 {
            return Err(Error::ZeroPathBudget);
        }
        let scale = 1.0 / (dimensions as f64).sqrt();
        let mut coordinates = Vec::with_capacity(dimensions * self.node_count);
        let mut total_solve_iterations = 0usize;
        let mut worst_relative_residual = 0.0f64;
        for _ in 0..dimensions {
            let mut demand = vec![0.0; self.node_count];
            for e in &self.edges {
                let sign = if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 };
                let flow = sign * e.conductance.sqrt() * scale;
                demand[e.u] += flow;
                demand[e.v] -= flow;
            }
            let solution = if let Some(f) = factor {
                self.solve_with_approx_chol(&demand, &vec![0.0; self.node_count], config, f)?
            } else {
                self.solve(&demand, config)?
            };
            total_solve_iterations += solution.stats.iterations;
            worst_relative_residual = worst_relative_residual.max(solution.stats.relative_residual);
            coordinates.extend(solution.potential);
        }
        Ok(ResistanceSketch {
            node_count: self.node_count,
            dimensions,
            coordinates,
            total_solve_iterations,
            worst_relative_residual,
        })
    }

    pub fn post_insertion_leverage(novelty: f64) -> Result<f64, Error> {
        if !novelty.is_finite() || novelty < 0.0 {
            return Err(Error::InvalidCandidate {
                u: 0,
                v: 0,
                conductance: novelty,
            });
        }
        Ok(novelty / (1.0 + novelty))
    }

    /// Sample one coherent source-to-sink route from the positive electrical flow.
    /// Local sink demand is an explicit stopping mass, so this remains correct when a
    /// sink node also forwards part of its incoming current to a lower-potential sink.
    pub fn sample_current_path(
        &self,
        demand: &[f64],
        potential: &[f64],
        rng: &mut Rng,
    ) -> Result<Vec<usize>, Error> {
        self.validate_demand(demand)?;
        if potential.len() != self.node_count {
            return Err(Error::DemandLength {
                expected: self.node_count,
                actual: potential.len(),
            });
        }

        let source_mass: f64 = demand.iter().map(|&x| x.max(0.0)).sum();
        if source_mass <= 0.0 {
            return Err(Error::NoSource);
        }
        let mut draw = rng.next_f32() as f64 * source_mass;
        let mut node = 0usize;
        for (u, &mass) in demand.iter().enumerate() {
            let mass = mass.max(0.0);
            if draw < mass {
                node = u;
                break;
            }
            draw -= mass;
        }

        let mut path = vec![node];
        for _ in 0..=self.node_count {
            let stop_mass = (-demand[node]).max(0.0);
            let mut choices: Vec<(usize, f64)> = Vec::new();
            let mut total = stop_mass;
            for k in self.row_ptr[node]..self.row_ptr[node + 1] {
                let neighbor = self.adjacent_node[k];
                let edge_index = self.adjacent_edge[k];
                let edge = self.edges[edge_index];
                let current = edge.conductance * (potential[node] - potential[neighbor]);
                if current > 1.0e-12 {
                    choices.push((neighbor, current));
                    total += current;
                }
            }
            if total <= 1.0e-14 {
                return Err(Error::PathStalled { node });
            }
            let mut local = rng.next_f32() as f64 * total;
            if local < stop_mass {
                return Ok(path);
            }
            local -= stop_mass;
            let mut next = None;
            for (neighbor, mass) in choices {
                if local < mass {
                    next = Some(neighbor);
                    break;
                }
                local -= mass;
            }
            node = next.ok_or(Error::PathStalled { node })?;
            path.push(node);
        }
        Err(Error::PathTooLong)
    }

    /// Sample a complete route while respecting the stored `u -> v` neural orientation.
    ///
    /// The Laplacian solve itself is undirected. This method is the semantic firewall:
    /// only positive current on an edge whose stored tail is the current node may be used.
    /// A stall therefore exposes an incompatible electrical demand/orientation instead of
    /// silently inserting a backward neural edge. Returned edge indices preserve parallel
    /// coordinates, unlike a node-only path.
    pub fn sample_causal_path(
        &self,
        demand: &[f64],
        solution: &ElectricalSolution,
        rng: &mut Rng,
    ) -> Result<CurrentPath, Error> {
        self.validate_demand(demand)?;
        if solution.potential.len() != self.node_count {
            return Err(Error::DemandLength {
                expected: self.node_count,
                actual: solution.potential.len(),
            });
        }
        if solution.edge_current.len() != self.edges.len() {
            return Err(Error::DemandLength {
                expected: self.edges.len(),
                actual: solution.edge_current.len(),
            });
        }

        let source_mass: f64 = demand.iter().map(|&x| x.max(0.0)).sum();
        if source_mass <= 0.0 {
            return Err(Error::NoSource);
        }
        let mut draw = rng.next_f32() as f64 * source_mass;
        let mut node = 0usize;
        for (u, &mass) in demand.iter().enumerate() {
            let mass = mass.max(0.0);
            if draw < mass {
                node = u;
                break;
            }
            draw -= mass;
        }

        let mut path = CurrentPath {
            nodes: vec![node],
            edges: Vec::new(),
        };
        for _ in 0..=self.node_count {
            let stop_mass = (-demand[node]).max(0.0);
            let mut choices: Vec<(usize, usize, f64)> = Vec::new();
            let mut total = stop_mass;
            for k in self.row_ptr[node]..self.row_ptr[node + 1] {
                let edge_index = self.adjacent_edge[k];
                let edge = self.edges[edge_index];
                let current = solution.edge_current[edge_index];
                if edge.u == node && current > 1.0e-12 {
                    choices.push((edge.v, edge_index, current));
                    total += current;
                }
            }
            if total <= 1.0e-14 {
                return Err(Error::PathStalled { node });
            }
            let mut local = rng.next_f32() as f64 * total;
            if local < stop_mass {
                return Ok(path);
            }
            local -= stop_mass;
            let mut next = None;
            for (neighbor, edge_index, mass) in choices {
                if local < mass {
                    next = Some((neighbor, edge_index));
                    break;
                }
                local -= mass;
            }
            let (next_node, edge_index) = next.ok_or(Error::PathStalled { node })?;
            path.edges.push(edge_index);
            path.nodes.push(next_node);
            node = next_node;
        }
        Err(Error::PathTooLong)
    }

    /// Construct a sparse linear support as the union of `path_budget` complete causal
    /// routes. Existing edges can appear in many paths but consume one support coordinate.
    pub fn sample_causal_support(
        &self,
        demand: &[f64],
        solution: &ElectricalSolution,
        path_budget: usize,
        rng: &mut Rng,
    ) -> Result<PathSupport, Error> {
        if path_budget == 0 {
            return Err(Error::ZeroPathBudget);
        }
        let mut support = PathSupport {
            edge_mask: vec![false; self.edges.len()],
            paths: Vec::with_capacity(path_budget),
        };
        for _ in 0..path_budget {
            let path = self.sample_causal_path(demand, solution, rng)?;
            for &edge in &path.edges {
                support.edge_mask[edge] = true;
            }
            support.paths.push(path);
        }
        Ok(support)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Build a unit-balanced demand for a bipartite functional graph whose node ordering is
/// `[input channels..., output channels...]`. Input energy injects current; output-adjoint
/// energy removes it. This normalization makes the solve invariant to common rescaling of
/// either measurement stream while preserving the within-side distribution.
pub fn bipartite_terminal_demand(
    input_energy: &[f32],
    output_energy: &[f32],
) -> Result<Vec<f64>, Error> {
    for (index, &value) in input_energy.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::NonFiniteEnergy {
                side: "input",
                index,
                value,
            });
        }
    }
    for (index, &value) in output_energy.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::NonFiniteEnergy {
                side: "output",
                index,
                value,
            });
        }
    }
    let input_total: f64 = input_energy.iter().map(|&x| f64::from(x.max(0.0))).sum();
    let output_total: f64 = output_energy.iter().map(|&x| f64::from(x.max(0.0))).sum();
    if !input_total.is_finite() || input_total <= 0.0 {
        return Err(Error::ZeroTerminalMass { side: "input" });
    }
    if !output_total.is_finite() || output_total <= 0.0 {
        return Err(Error::ZeroTerminalMass { side: "output" });
    }
    let mut demand = Vec::with_capacity(input_energy.len() + output_energy.len());
    demand.extend(
        input_energy
            .iter()
            .map(|&x| f64::from(x.max(0.0)) / input_total),
    );
    demand.extend(
        output_energy
            .iter()
            .map(|&x| -f64::from(x.max(0.0)) / output_total),
    );
    Ok(demand)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line() -> Network {
        Network::new(
            3,
            vec![
                Edge {
                    u: 0,
                    v: 1,
                    conductance: 1.0,
                },
                Edge {
                    u: 1,
                    v: 2,
                    conductance: 1.0,
                },
            ],
        )
        .unwrap()
    }

    #[test]
    fn line_voltage_current_resistance_and_path_are_exact() {
        let network = line();
        let demand = [1.0, 0.0, -1.0];
        let solution = network.solve(&demand, CgConfig::default()).unwrap();
        assert!((solution.potential[0] - 2.0).abs() < 1.0e-10);
        assert!((solution.potential[1] - 1.0).abs() < 1.0e-10);
        assert_eq!(solution.potential[2], 0.0);
        for current in solution.edge_current {
            assert!((current - 1.0).abs() < 1.0e-10);
        }
        assert_eq!(network.reverse_current_fraction(&[1.0, 1.0]), 0.0);
        assert_eq!(network.reverse_current_fraction(&[-1.0, -1.0]), 1.0);
        let (resistance, _) = network
            .effective_resistance(0, 2, CgConfig::default())
            .unwrap();
        assert!((resistance - 2.0).abs() < 1.0e-10);
        let path = network
            .sample_current_path(&demand, &solution.potential, &mut Rng::new(7))
            .unwrap();
        assert_eq!(path, vec![0, 1, 2]);
        let warm = network
            .solve_with_initial(&demand, &solution.potential, CgConfig::default())
            .unwrap();
        assert_eq!(warm.stats.iterations, 0);
        assert!(warm.stats.relative_residual < 1.0e-12);
    }

    #[test]
    fn sampled_tree_preconditioner_is_exact_on_a_tree() {
        let network = line();
        let mut rng = Rng::new(17);
        let tree = network.sample_low_stretch_tree(4, &mut rng).unwrap();
        assert_eq!(tree.tree_edges.len(), 2);
        assert!((tree.total_stretch - 2.0).abs() < 1.0e-12);
        let demand = [1.0, 0.0, -1.0];
        let solution = network
            .solve_with_tree(&demand, &[0.0; 3], CgConfig::default(), &tree)
            .unwrap();
        assert_eq!(solution.stats.iterations, 1);
        assert!((solution.potential[0] - 2.0).abs() < 1.0e-10);
    }

    #[test]
    fn approximate_cholesky_pcg_reports_physical_residual() {
        let network = Network::new(
            5,
            vec![
                Edge {
                    u: 0,
                    v: 1,
                    conductance: 3.0,
                },
                Edge {
                    u: 1,
                    v: 2,
                    conductance: 0.2,
                },
                Edge {
                    u: 2,
                    v: 3,
                    conductance: 7.0,
                },
                Edge {
                    u: 3,
                    v: 4,
                    conductance: 0.4,
                },
                Edge {
                    u: 0,
                    v: 3,
                    conductance: 1.5,
                },
                Edge {
                    u: 1,
                    v: 4,
                    conductance: 2.0,
                },
            ],
        )
        .unwrap();
        let factor = network.approx_chol_preconditioner(29, Some(2)).unwrap();
        assert_eq!(factor.node_count(), 5);
        let demand = [0.75, 0.25, 0.0, -0.4, -0.6];
        let solution = network
            .solve_with_approx_chol(
                &demand,
                &[0.0; 5],
                CgConfig {
                    relative_tolerance: 1.0e-10,
                    max_iterations: 100,
                },
                &factor,
            )
            .unwrap();
        assert!(
            solution.stats.relative_residual <= 1.0e-10,
            "physical residual = {}",
            solution.stats.relative_residual
        );
        let direct = network
            .solve(
                &demand,
                CgConfig {
                    relative_tolerance: 1.0e-10,
                    max_iterations: 100,
                },
            )
            .unwrap();
        for (a, b) in solution.potential.iter().zip(&direct.potential) {
            assert!((a - b).abs() < 1.0e-8, "AC-PCG={a}, normalized-CG={b}");
        }
    }

    #[test]
    fn parallel_routes_reduce_candidate_novelty() {
        let network = Network::new(
            2,
            vec![
                Edge {
                    u: 0,
                    v: 1,
                    conductance: 1.0,
                },
                Edge {
                    u: 0,
                    v: 1,
                    conductance: 1.0,
                },
            ],
        )
        .unwrap();
        let (novelty, _) = network
            .candidate_novelty(0, 1, 1.0, CgConfig::default())
            .unwrap();
        assert!((novelty - 0.5).abs() < 1.0e-10);
        let leverage = Network::post_insertion_leverage(novelty).unwrap();
        assert!((leverage - 1.0 / 3.0).abs() < 1.0e-10);
    }

    #[test]
    fn branched_flow_samples_only_complete_current_paths() {
        let network = Network::new(
            3,
            vec![
                Edge {
                    u: 0,
                    v: 1,
                    conductance: 1.0,
                },
                Edge {
                    u: 0,
                    v: 2,
                    conductance: 1.0,
                },
            ],
        )
        .unwrap();
        let demand = [1.0, -0.5, -0.5];
        let solution = network.solve(&demand, CgConfig::default()).unwrap();
        let mut rng = Rng::new(99);
        for _ in 0..100 {
            let path = network
                .sample_current_path(&demand, &solution.potential, &mut rng)
                .unwrap();
            assert!(path == [0, 1] || path == [0, 2], "bad path: {path:?}");
        }

        let support = network
            .sample_causal_support(&demand, &solution, 100, &mut Rng::new(99))
            .unwrap();
        assert_eq!(support.paths.len(), 100);
        assert_eq!(support.edge_mask, vec![true, true]);
        for path in support.paths {
            assert_eq!(path.nodes.first(), Some(&0));
            assert!(matches!(path.nodes.last(), Some(1 | 2)));
            assert_eq!(path.edges.len(), 1);
        }
    }

    #[test]
    fn causal_sampler_rejects_electrically_useful_backward_edge() {
        let network = Network::new(
            3,
            vec![
                Edge {
                    u: 1,
                    v: 0,
                    conductance: 1.0,
                },
                Edge {
                    u: 1,
                    v: 2,
                    conductance: 1.0,
                },
            ],
        )
        .unwrap();
        let demand = [1.0, 0.0, -1.0];
        let solution = network.solve(&demand, CgConfig::default()).unwrap();
        assert!(network.reverse_current_fraction(&solution.edge_current) > 0.49);
        assert!(matches!(
            network.sample_causal_path(&demand, &solution, &mut Rng::new(3)),
            Err(Error::PathStalled { node: 0 })
        ));
    }

    #[test]
    fn path_membership_identifies_cross_links_not_opposite_ranked_paths() {
        let support = PathSupport {
            edge_mask: vec![true, true, true, true, false],
            paths: vec![
                CurrentPath {
                    nodes: vec![0, 2, 4],
                    edges: vec![0, 1],
                },
                CurrentPath {
                    nodes: vec![1, 3, 5],
                    edges: vec![2, 3],
                },
            ],
        };
        let membership = support.node_membership(6).unwrap();
        assert!(membership.share_path(0, 4));
        assert!(!membership.is_cross_path_pair(0, 4));
        assert!(membership.is_cross_path_pair(2, 3));
        assert!(membership.is_cross_path_pair(0, 5));
        assert!(!membership.is_cross_path_pair(0, 99));
    }

    #[test]
    fn rejects_disconnected_or_unbalanced_problems() {
        assert!(matches!(
            Network::new(
                3,
                vec![Edge {
                    u: 0,
                    v: 1,
                    conductance: 1.0
                }]
            ),
            Err(Error::Disconnected)
        ));
        assert!(matches!(
            line().solve(&[1.0, 0.0, 0.0], CgConfig::default()),
            Err(Error::UnbalancedDemand { .. })
        ));
    }

    #[test]
    fn bipartite_demand_is_balanced_and_scale_invariant() {
        let a = bipartite_terminal_demand(&[1.0, 3.0], &[2.0, 2.0]).unwrap();
        let b = bipartite_terminal_demand(&[10.0, 30.0], &[8.0, 8.0]).unwrap();
        assert_eq!(a, b);
        assert!(a.iter().sum::<f64>().abs() < 1.0e-12);
        assert_eq!(a, vec![0.25, 0.75, -0.5, -0.5]);
        assert!(matches!(
            bipartite_terminal_demand(&[f32::NAN], &[1.0]),
            Err(Error::NonFiniteEnergy { side: "input", .. })
        ));
    }

    #[test]
    fn resistance_sketch_is_exact_for_a_single_tree_edge() {
        let network = Network::new(
            2,
            vec![Edge {
                u: 0,
                v: 1,
                conductance: 4.0,
            }],
        )
        .unwrap();
        let sketch = network
            .resistance_sketch(7, CgConfig::default(), &mut Rng::new(44))
            .unwrap();
        assert_eq!(sketch.dimensions(), 7);
        assert!((sketch.estimate(0, 1).unwrap() - 0.25).abs() < 1.0e-12);
        assert!((sketch.novelty(0, 1, 2.0).unwrap() - 0.5).abs() < 1.0e-12);
    }

    #[test]
    #[ignore] // explicit science probe: cargo test --release bench_packed_cg -- --ignored --nocapture
    fn bench_packed_cg_100k_nodes() {
        let mut perf = crate::perf::Profiler::new(true);
        let node_count = 100_000usize;
        let mut edges = Vec::with_capacity(4 * node_count);
        for u in 0..node_count {
            edges.push(Edge {
                u,
                v: (u + 1) % node_count,
                conductance: 1.0,
            });
            let mut x = (u as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            for _ in 0..3 {
                x ^= x >> 30;
                x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                x ^= x >> 27;
                x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
                x ^= x >> 31;
                let mut v = x as usize % node_count;
                if v == u {
                    v = (v + 1) % node_count;
                }
                edges.push(Edge {
                    u,
                    v,
                    conductance: 0.25,
                });
            }
        }
        let build_start = std::time::Instant::now();
        let network = Network::new(node_count, edges).unwrap();
        let build_s = build_start.elapsed().as_secs_f64();
        let mut demand = vec![0.0; node_count];
        demand[0] = 1.0;
        demand[node_count / 2] = -1.0;
        perf.start("electrical_tree");
        let tree_start = std::time::Instant::now();
        let tree = network
            .sample_low_stretch_tree(4, &mut Rng::new(0x5157))
            .unwrap();
        let tree_s = tree_start.elapsed().as_secs_f64();
        perf.stop("electrical_tree");
        let solve_start = std::time::Instant::now();
        perf.start("electrical_solve");
        let solution = network
            .solve(
                &demand,
                CgConfig {
                    relative_tolerance: 1.0e-6,
                    max_iterations: 500,
                },
            )
            .unwrap();
        perf.stop("electrical_solve");
        let solve_s = solve_start.elapsed().as_secs_f64();
        perf.start("electrical_solve");
        let tree_solve_start = std::time::Instant::now();
        let tree_solution = network.solve_with_tree(
            &demand,
            &vec![0.0; node_count],
            CgConfig {
                relative_tolerance: 1.0e-6,
                max_iterations: 500,
            },
            &tree,
        );
        let tree_solve_s = tree_solve_start.elapsed().as_secs_f64();
        perf.stop("electrical_solve");
        let (tree_iterations, tree_relres, tree_status) = match &tree_solution {
            Ok(s) => (s.stats.iterations, s.stats.relative_residual, "ok"),
            Err(Error::DidNotConverge {
                iterations,
                relative_residual,
            }) => (*iterations, *relative_residual, "did_not_converge"),
            Err(e) => panic!("tree PCG failed structurally: {e}"),
        };
        let warm_start = std::time::Instant::now();
        let warm = network
            .solve_with_initial(
                &demand,
                &solution.potential,
                CgConfig {
                    relative_tolerance: 1.0e-6,
                    max_iterations: 500,
                },
            )
            .unwrap();
        let warm_s = warm_start.elapsed().as_secs_f64();
        let mut shifted_demand = vec![0.0; node_count];
        shifted_demand[0] = 1.0;
        shifted_demand[node_count / 2 + 1] = -1.0;
        let shifted_start = std::time::Instant::now();
        let shifted = network
            .solve_with_initial(
                &shifted_demand,
                &solution.potential,
                CgConfig {
                    relative_tolerance: 1.0e-6,
                    max_iterations: 500,
                },
            )
            .unwrap();
        let shifted_s = shifted_start.elapsed().as_secs_f64();
        println!(
            "packed electrical: nodes={} edges={} storage={:.1}MiB build={:.1}ms jacobi={:.1}ms/{}it tree_build={:.1}ms stretch={:.3e} tree_pcg={:.1}ms/{}it/{:.2e}/{} warm={:.1}ms/{}it shifted={:.1}ms/{}it relres={:.2e}",
            node_count,
            network.edges().len(),
            network.packed_storage_bytes() as f64 / (1024.0 * 1024.0),
            1.0e3 * build_s,
            1.0e3 * solve_s,
            solution.stats.iterations,
            1.0e3 * tree_s,
            tree.total_stretch,
            1.0e3 * tree_solve_s,
            tree_iterations,
            tree_relres,
            tree_status,
            1.0e3 * warm_s,
            warm.stats.iterations,
            1.0e3 * shifted_s,
            shifted.stats.iterations,
            shifted.stats.relative_residual,
        );
        perf.report();
        assert!(solution.stats.relative_residual <= 1.0e-6);
        // The sampled-tree heuristic is measured, not presumed: this benchmark records
        // non-convergence so it cannot be mistaken for an Abraham--Neiman implementation.
        assert_eq!(warm.stats.iterations, 0);
        assert!(shifted.stats.relative_residual <= 1.0e-6);
    }
}
