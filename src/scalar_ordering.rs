//! Scalar graph ordering probe for block-banded sparse storage experiments.
//!
//! The ordering is computed on scalar coordinates.  Fixed-width tiles are formed only
//! afterward, so coarse blocking cannot hide a better scalar permutation.

use std::collections::{HashMap, VecDeque};

#[derive(Clone, Debug)]
pub struct Graph {
    adjacency: Vec<Vec<u32>>,
    edges: Vec<(u32, u32)>,
    namespaces: Option<Vec<u32>>,
}

#[derive(Clone, Copy, Debug)]
pub struct OrderMetrics {
    pub bandwidth: usize,
    pub edge_p95: usize,
    pub edge_p99: usize,
    pub edge_p999: usize,
    pub profile: u64,
    pub vertex_separation: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct TileMetrics {
    pub width: usize,
    pub tile_bandwidth: usize,
    pub edge_tile_p95: usize,
    pub edge_tile_p99: usize,
    pub edge_tile_p999: usize,
    pub occupied_tiles: usize,
    pub mean_occupancy: f64,
    pub occupancy_p10: f64,
    pub occupancy_p50: f64,
    pub occupancy_p90: f64,
    pub bitmap_payload_inflation: f64,
    pub packed_band_inflation: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct NamespacedMetrics {
    pub bandwidth: usize,
    pub edge_p95: usize,
    pub edge_p99: usize,
    pub edge_p999: usize,
    /// Nonzeros divided by all scalar slots in the rectangular namespace pairs.
    pub matrix_density: f64,
    /// Nonzeros divided by the scalar slots inside each pair's measured diagonal envelope.
    pub band_envelope_density: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct NamespacedTileMetrics {
    pub width: usize,
    pub tile_bandwidth: usize,
    pub edge_tile_p95: usize,
    pub edge_tile_p99: usize,
    pub edge_tile_p999: usize,
    pub occupied_tiles: usize,
    pub mean_occupancy: f64,
    pub occupancy_p50: f64,
    pub occupancy_p90: f64,
    pub bitmap_payload_inflation: f64,
    pub packed_band_inflation: f64,
}

impl Graph {
    pub fn from_edges(node_count: usize, edges: Vec<(u32, u32)>) -> Self {
        Self::from_edges_and_stages(node_count, edges, None)
    }

    pub fn from_namespaced_edges(
        node_count: usize,
        edges: Vec<(u32, u32)>,
        namespaces: Vec<u32>,
    ) -> Self {
        assert_eq!(namespaces.len(), node_count);
        Self::from_edges_and_stages(node_count, edges, Some(namespaces))
    }

    fn from_edges_and_stages(
        node_count: usize,
        edges: Vec<(u32, u32)>,
        stages: Option<Vec<u32>>,
    ) -> Self {
        let mut adjacency = vec![Vec::<u32>::new(); node_count];
        for &(u, v) in &edges {
            assert!((u as usize) < node_count && (v as usize) < node_count);
            if u == v {
                continue;
            }
            adjacency[u as usize].push(v);
            adjacency[v as usize].push(u);
        }
        for neighbors in &mut adjacency {
            neighbors.sort_unstable();
            neighbors.dedup();
        }
        let mut unique = Vec::with_capacity(edges.len());
        for (u, neighbors) in adjacency.iter().enumerate() {
            for &v in neighbors {
                if u < v as usize {
                    unique.push((u as u32, v));
                }
            }
        }
        Self {
            adjacency,
            edges: unique,
            namespaces: stages,
        }
    }

    pub fn node_count(&self) -> usize {
        self.adjacency.len()
    }
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn identity_order(&self) -> Vec<u32> {
        (0..self.node_count() as u32).collect()
    }

    /// Component-wise BFS.  Roots are minimum-degree unseen vertices and neighbor ties
    /// retain scalar coordinate order.  This is the direct frontier-packing baseline.
    pub fn bfs_order(&self) -> Vec<u32> {
        self.component_bfs(false, false)
    }

    /// Reverse Cuthill--McKee: pseudo-peripheral roots, degree-ordered BFS, then reverse
    /// each connected component's enumeration.
    pub fn rcm_order(&self) -> Vec<u32> {
        self.component_bfs(true, true)
    }

    fn component_bfs(&self, pseudo_peripheral: bool, reverse: bool) -> Vec<u32> {
        let n = self.node_count();
        let mut unseen = vec![true; n];
        let mut order = Vec::with_capacity(n);
        while order.len() < n {
            let start = (0..n)
                .filter(|&v| unseen[v])
                .min_by_key(|&v| (self.adjacency[v].len(), v))
                .unwrap();
            let component = self.component(start, &unseen);
            let root = if pseudo_peripheral {
                self.pseudo_peripheral(component[0], &unseen)
            } else {
                start
            };
            let mut part = self.bfs_component(root, &unseen, pseudo_peripheral);
            if reverse {
                part.reverse();
            }
            for &v in &part {
                unseen[v as usize] = false;
            }
            order.extend(part);
        }
        order
    }

    fn component(&self, start: usize, allowed: &[bool]) -> Vec<usize> {
        let mut seen = vec![false; self.node_count()];
        let mut queue = VecDeque::from([start]);
        let mut out = Vec::new();
        seen[start] = true;
        while let Some(u) = queue.pop_front() {
            out.push(u);
            for &v in &self.adjacency[u] {
                let v = v as usize;
                if allowed[v] && !seen[v] {
                    seen[v] = true;
                    queue.push_back(v);
                }
            }
        }
        out
    }

    fn levels(&self, start: usize, allowed: &[bool]) -> Vec<Vec<usize>> {
        let mut distance = vec![usize::MAX; self.node_count()];
        let mut queue = VecDeque::from([start]);
        distance[start] = 0;
        let mut levels = vec![vec![start]];
        while let Some(u) = queue.pop_front() {
            let next = distance[u] + 1;
            for &v in &self.adjacency[u] {
                let v = v as usize;
                if allowed[v] && distance[v] == usize::MAX {
                    distance[v] = next;
                    if levels.len() == next {
                        levels.push(Vec::new());
                    }
                    levels[next].push(v);
                    queue.push_back(v);
                }
            }
        }
        levels
    }

    fn pseudo_peripheral(&self, start: usize, allowed: &[bool]) -> usize {
        let mut root = start;
        loop {
            let levels = self.levels(root, allowed);
            let candidate = *levels
                .last()
                .unwrap()
                .iter()
                .min_by_key(|&&v| (self.adjacency[v].len(), v))
                .unwrap();
            let candidate_depth = self.levels(candidate, allowed).len();
            if candidate_depth <= levels.len() {
                return candidate;
            }
            root = candidate;
        }
    }

    fn bfs_component(&self, root: usize, allowed: &[bool], degree_ties: bool) -> Vec<u32> {
        let mut seen = vec![false; self.node_count()];
        let mut queue = VecDeque::from([root]);
        let mut out = Vec::new();
        seen[root] = true;
        while let Some(u) = queue.pop_front() {
            out.push(u as u32);
            let mut fresh: Vec<usize> = self.adjacency[u]
                .iter()
                .map(|&v| v as usize)
                .filter(|&v| allowed[v] && !seen[v])
                .collect();
            if degree_ties {
                fresh.sort_unstable_by_key(|&v| (self.adjacency[v].len(), v));
            }
            for v in fresh {
                if !seen[v] {
                    seen[v] = true;
                    queue.push_back(v);
                }
            }
        }
        out
    }

    pub fn positions(&self, order: &[u32]) -> Vec<usize> {
        assert_eq!(order.len(), self.node_count());
        let mut position = vec![usize::MAX; order.len()];
        for (p, &v) in order.iter().enumerate() {
            assert!((v as usize) < order.len() && position[v as usize] == usize::MAX);
            position[v as usize] = p;
        }
        position
    }

    pub fn order_metrics(&self, order: &[u32]) -> OrderMetrics {
        let position = self.positions(order);
        let mut distances: Vec<usize> = self
            .edges
            .iter()
            .map(|&(u, v)| position[u as usize].abs_diff(position[v as usize]))
            .collect();
        distances.sort_unstable();
        let bandwidth = distances.last().copied().unwrap_or(0);
        let mut row_min: Vec<usize> = (0..self.node_count()).map(|v| position[v]).collect();
        let mut last = vec![0usize; self.node_count()];
        for v in 0..self.node_count() {
            last[v] = position[v];
        }
        for &(u, v) in &self.edges {
            let (pu, pv) = (position[u as usize], position[v as usize]);
            row_min[u as usize] = row_min[u as usize].min(pv);
            row_min[v as usize] = row_min[v as usize].min(pu);
            last[u as usize] = last[u as usize].max(pv);
            last[v as usize] = last[v as usize].max(pu);
        }
        let profile = (0..self.node_count())
            .map(|v| (position[v] - row_min[v]) as u64)
            .sum();
        let mut delta = vec![0isize; self.node_count() + 1];
        for v in 0..self.node_count() {
            let begin = position[v];
            if last[v] > begin {
                delta[begin] += 1;
                delta[last[v]] -= 1;
            }
        }
        let mut active = 0isize;
        let mut vertex_separation = 0usize;
        for change in delta {
            active += change;
            vertex_separation = vertex_separation.max(active as usize);
        }
        OrderMetrics {
            bandwidth,
            edge_p95: percentile_usize(&distances, 0.95),
            edge_p99: percentile_usize(&distances, 0.99),
            edge_p999: percentile_usize(&distances, 0.999),
            profile,
            vertex_separation,
        }
    }

    pub fn tile_metrics(&self, order: &[u32], width: usize) -> TileMetrics {
        assert!(width > 0);
        let position = self.positions(order);
        let block_count = self.node_count().div_ceil(width);
        let mut blocks = HashMap::<(usize, usize), usize>::new();
        let mut distances = Vec::with_capacity(self.edges.len());
        for &(u, v) in &self.edges {
            let (bu, bv) = (position[u as usize] / width, position[v as usize] / width);
            distances.push(bu.abs_diff(bv));
            *blocks.entry((bu, bv)).or_default() += 1;
            *blocks.entry((bv, bu)).or_default() += 1;
        }
        distances.sort_unstable();
        let tile_bandwidth = distances.last().copied().unwrap_or(0);
        let mut occupancies: Vec<f64> = blocks
            .values()
            .map(|&count| count as f64 / (width * width) as f64)
            .collect();
        occupancies.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let directed_nnz = (2 * self.edge_count()).max(1) as f64;
        let tile_payload = blocks.len() as f64 * (width * width) as f64;
        let band_slots = if block_count == 0 {
            0
        } else {
            (0..block_count)
                .map(|row| {
                    let lo = row.saturating_sub(tile_bandwidth);
                    let hi = (row + tile_bandwidth + 1).min(block_count);
                    hi - lo
                })
                .sum::<usize>()
        };
        TileMetrics {
            width,
            tile_bandwidth,
            edge_tile_p95: percentile_usize(&distances, 0.95),
            edge_tile_p99: percentile_usize(&distances, 0.99),
            edge_tile_p999: percentile_usize(&distances, 0.999),
            occupied_tiles: blocks.len(),
            mean_occupancy: directed_nnz / tile_payload.max(1.0),
            occupancy_p10: percentile_f64(&occupancies, 0.10),
            occupancy_p50: percentile_f64(&occupancies, 0.50),
            occupancy_p90: percentile_f64(&occupancies, 0.90),
            bitmap_payload_inflation: tile_payload / directed_nnz,
            packed_band_inflation: band_slots as f64 * (width * width) as f64 / directed_nnz,
        }
    }

    fn namespaced_positions(&self, order: &[u32]) -> Option<(Vec<usize>, Vec<usize>)> {
        let namespaces = self.namespaces.as_ref()?;
        self.positions(order);
        let namespace_count = namespaces.iter().copied().max().unwrap_or(0) as usize + 1;
        let mut counts = vec![0usize; namespace_count];
        let mut local_position = vec![0usize; self.node_count()];
        for &vertex in order {
            let namespace = namespaces[vertex as usize] as usize;
            local_position[vertex as usize] = counts[namespace];
            counts[namespace] += 1;
        }
        Some((local_position, counts))
    }

    /// Distance after restricting a whole-graph scalar ordering independently into every
    /// coordinate namespace.  These are the row/column distances seen by each rectangular
    /// relation after its source and destination permutations are applied.
    pub fn namespaced_metrics(&self, order: &[u32]) -> Option<NamespacedMetrics> {
        let namespaces = self.namespaces.as_ref()?;
        let (local, namespace_sizes) = self.namespaced_positions(order)?;
        let mut pair_bandwidth = HashMap::<(u32, u32), usize>::new();
        let mut pair_nnz = HashMap::<(u32, u32), usize>::new();
        let mut distances = Vec::with_capacity(self.edge_count());
        for &(u0, v0) in &self.edges {
            let (mut u, mut v) = (u0, v0);
            if namespaces[u as usize] > namespaces[v as usize] {
                std::mem::swap(&mut u, &mut v);
            }
            let pair = (namespaces[u as usize], namespaces[v as usize]);
            let distance = local[u as usize].abs_diff(local[v as usize]);
            distances.push(distance);
            pair_bandwidth
                .entry(pair)
                .and_modify(|band| *band = (*band).max(distance))
                .or_insert(distance);
            *pair_nnz.entry(pair).or_default() += 1;
        }
        distances.sort_unstable();
        let mut matrix_slots = 0usize;
        let mut band_slots = 0usize;
        for (&(source_namespace, target_namespace), &band) in &pair_bandwidth {
            let source_size = namespace_sizes[source_namespace as usize];
            let target_size = namespace_sizes[target_namespace as usize];
            matrix_slots += source_size * target_size;
            for row in 0..source_size {
                let lo = row.saturating_sub(band);
                let hi = (row + band + 1).min(target_size);
                band_slots += hi.saturating_sub(lo);
            }
        }
        let nnz = pair_nnz.values().sum::<usize>() as f64;
        Some(NamespacedMetrics {
            bandwidth: distances.last().copied().unwrap_or(0),
            edge_p95: percentile_usize(&distances, 0.95),
            edge_p99: percentile_usize(&distances, 0.99),
            edge_p999: percentile_usize(&distances, 0.999),
            matrix_density: nnz / matrix_slots.max(1) as f64,
            band_envelope_density: nnz / band_slots.max(1) as f64,
        })
    }

    pub fn namespaced_tile_metrics(
        &self,
        order: &[u32],
        width: usize,
    ) -> Option<NamespacedTileMetrics> {
        assert!(width > 0);
        let namespaces = self.namespaces.as_ref()?;
        let (local, namespace_sizes) = self.namespaced_positions(order)?;
        let mut blocks = HashMap::<(u32, u32, usize, usize), usize>::new();
        let mut pair_bandwidth = HashMap::<(u32, u32), usize>::new();
        let mut distances = Vec::with_capacity(self.edge_count());
        for &(u0, v0) in &self.edges {
            let (mut u, mut v) = (u0, v0);
            if namespaces[u as usize] > namespaces[v as usize] {
                std::mem::swap(&mut u, &mut v);
            }
            let (source_namespace, target_namespace) =
                (namespaces[u as usize], namespaces[v as usize]);
            let (source_block, target_block) =
                (local[u as usize] / width, local[v as usize] / width);
            let distance = source_block.abs_diff(target_block);
            distances.push(distance);
            *blocks
                .entry((
                    source_namespace,
                    target_namespace,
                    source_block,
                    target_block,
                ))
                .or_default() += 1;
            pair_bandwidth
                .entry((source_namespace, target_namespace))
                .and_modify(|band| *band = (*band).max(distance))
                .or_insert(distance);
        }
        distances.sort_unstable();
        let mut occupancies: Vec<f64> = blocks
            .values()
            .map(|&count| count as f64 / (width * width) as f64)
            .collect();
        occupancies.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut band_slots = 0usize;
        for (&(source_namespace, target_namespace), &band) in &pair_bandwidth {
            let source_blocks = namespace_sizes[source_namespace as usize].div_ceil(width);
            let target_blocks = namespace_sizes[target_namespace as usize].div_ceil(width);
            for row in 0..source_blocks {
                let lo = row.saturating_sub(band);
                let hi = (row + band + 1).min(target_blocks);
                band_slots += hi.saturating_sub(lo);
            }
        }
        let nnz = self.edge_count().max(1) as f64;
        let payload = blocks.len() as f64 * (width * width) as f64;
        Some(NamespacedTileMetrics {
            width,
            tile_bandwidth: distances.last().copied().unwrap_or(0),
            edge_tile_p95: percentile_usize(&distances, 0.95),
            edge_tile_p99: percentile_usize(&distances, 0.99),
            edge_tile_p999: percentile_usize(&distances, 0.999),
            occupied_tiles: blocks.len(),
            mean_occupancy: nnz / payload.max(1.0),
            occupancy_p50: percentile_f64(&occupancies, 0.50),
            occupancy_p90: percentile_f64(&occupancies, 0.90),
            bitmap_payload_inflation: payload / nnz,
            packed_band_inflation: band_slots as f64 * (width * width) as f64 / nnz,
        })
    }
}

fn percentile_usize(sorted: &[usize], fraction: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    sorted[((sorted.len() - 1) as f64 * fraction).ceil() as usize]
}

fn percentile_f64(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * fraction).ceil() as usize]
}

pub fn print_report(graph: &Graph, tile_widths: &[usize]) {
    println!(
        "ORDER_GRAPH nodes={} edges={}",
        graph.node_count(),
        graph.edge_count()
    );
    let bfs = graph.bfs_order();
    let rcm = graph.rcm_order();
    let orders = [
        ("identity", graph.identity_order()),
        ("bfs", bfs),
        ("rcm", rcm),
    ];
    for (name, order) in orders {
        let m = graph.order_metrics(&order);
        println!("ORDER name={} bandwidth={} edge_p95={} edge_p99={} edge_p999={} profile={} vertex_separation={}",
            name, m.bandwidth, m.edge_p95, m.edge_p99, m.edge_p999, m.profile,
            m.vertex_separation);
        if let Some(namespaced) = graph.namespaced_metrics(&order) {
            println!("ORDER_NAMESPACED name={} bandwidth={} edge_p95={} edge_p99={} edge_p999={} matrix_density={:.6} band_envelope_density={:.6}",
                name, namespaced.bandwidth, namespaced.edge_p95, namespaced.edge_p99,
                namespaced.edge_p999, namespaced.matrix_density,
                namespaced.band_envelope_density);
        }
        for &width in tile_widths {
            let t = graph.tile_metrics(&order, width);
            println!("ORDER_TILE name={} width={} tile_bandwidth={} edge_tile_p95={} edge_tile_p99={} edge_tile_p999={} occupied_tiles={} mean_occupancy={:.6} occupancy_p10={:.6} occupancy_p50={:.6} occupancy_p90={:.6} bitmap_payload_inflation={:.3} packed_band_inflation={:.3}",
                name, t.width, t.tile_bandwidth, t.edge_tile_p95, t.edge_tile_p99,
                t.edge_tile_p999, t.occupied_tiles, t.mean_occupancy, t.occupancy_p10,
                t.occupancy_p50, t.occupancy_p90, t.bitmap_payload_inflation,
                t.packed_band_inflation);
            if let Some(namespaced) = graph.namespaced_tile_metrics(&order, width) {
                println!("ORDER_NAMESPACED_TILE name={} width={} tile_bandwidth={} edge_tile_p95={} edge_tile_p99={} edge_tile_p999={} occupied_tiles={} mean_occupancy={:.6} occupancy_p50={:.6} occupancy_p90={:.6} bitmap_payload_inflation={:.3} packed_band_inflation={:.3}",
                    name, namespaced.width, namespaced.tile_bandwidth,
                    namespaced.edge_tile_p95, namespaced.edge_tile_p99,
                    namespaced.edge_tile_p999, namespaced.occupied_tiles,
                    namespaced.mean_occupancy, namespaced.occupancy_p50,
                    namespaced.occupancy_p90, namespaced.bitmap_payload_inflation,
                    namespaced.packed_band_inflation);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_order_precedes_tile_measurement() {
        let graph = Graph::from_edges(
            8,
            vec![(0, 7), (7, 1), (1, 6), (6, 2), (2, 5), (5, 3), (3, 4)],
        );
        let identity = graph.order_metrics(&graph.identity_order());
        let bfs_order = graph.bfs_order();
        let bfs = graph.order_metrics(&bfs_order);
        assert_eq!(identity.bandwidth, 7);
        assert_eq!(bfs.bandwidth, 1);
        assert_eq!(graph.tile_metrics(&bfs_order, 2).tile_bandwidth, 1);
    }

    #[test]
    fn rcm_is_a_permutation_across_components() {
        let graph = Graph::from_edges(7, vec![(0, 2), (2, 4), (1, 3)]);
        let order = graph.rcm_order();
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..7).collect::<Vec<u32>>());
    }
}
