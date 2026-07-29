//! Square AVX2/FMA kernels for dense attention inside a statically sized
//! prime page.
//!
//! The logical page width remains `P`.  Both token axes are physically rounded
//! to eight and feature axes are required to be multiples of eight.  Q/K and
//! their cotangents use feature-major 8x8 tiles; V/O and their cotangents use
//! token-major 8x8 tiles.  Construction from token-major slices is an adapter
//! for tests and benchmarks, not part of the kernel contract.

#[derive(Clone)]
pub struct PrimeAttention8<const P: usize> {
    tokens: usize,
    heads: usize,
    lanes: usize,
    token_tiles: usize,
    lane_tiles: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

#[derive(Clone)]
pub struct PrimeOutput8<const P: usize> {
    tokens: usize,
    heads: usize,
    lanes: usize,
    token_tiles: usize,
    lane_tiles: usize,
    values: Vec<f32>,
}

pub struct PrimeTape8<const P: usize> {
    tokens: usize,
    heads: usize,
    physical_tokens: usize,
    probabilities: Vec<f32>,
}

pub struct PrimeAdjoint8<const P: usize> {
    pub dq: Vec<f32>,
    pub dk: Vec<f32>,
    pub dv: Vec<f32>,
}

pub struct PrimeBackwardWorkspace8<const P: usize> {
    physical_tokens: usize,
    dp: Vec<f32>,
    ds: Vec<f32>,
}

impl<const P: usize> PrimeAttention8<P> {
    pub fn from_token_major(
        tokens: usize,
        heads: usize,
        lanes: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> Self {
        assert!(P > 0 && tokens > 0 && heads > 0 && lanes > 0);
        assert_eq!(lanes % 8, 0, "MR8xNR8 requires an eight-lane feature extent");
        let logical = tokens * heads * lanes;
        assert_eq!(q.len(), logical);
        assert_eq!(k.len(), logical);
        assert_eq!(v.len(), logical);
        let token_tiles = P.div_ceil(8);
        let lane_tiles = lanes / 8;
        let pages = tokens.div_ceil(P);
        let physical = pages * heads * lane_tiles * token_tiles * 64;
        let mut packed_q = vec![0.0; physical];
        let mut packed_k = vec![0.0; physical];
        let mut packed_v = vec![0.0; physical];
        for token in 0..tokens {
            let page = token / P;
            let local = token % P;
            let token_tile = local / 8;
            let token_lane = local % 8;
            for head in 0..heads {
                for lane in 0..lanes {
                    let lane_tile = lane / 8;
                    let lane_lane = lane % 8;
                    let base =
                        (((page * heads + head) * lane_tiles + lane_tile) * token_tiles
                            + token_tile)
                            * 64;
                    let source = (token * heads + head) * lanes + lane;
                    packed_q[base + lane_lane * 8 + token_lane] = q[source];
                    packed_k[base + lane_lane * 8 + token_lane] = k[source];
                    packed_v[base + token_lane * 8 + lane_lane] = v[source];
                }
            }
        }
        Self {
            tokens,
            heads,
            lanes,
            token_tiles,
            lane_tiles,
            q: packed_q,
            k: packed_k,
            v: packed_v,
        }
    }

    #[inline]
    pub fn physical_tokens(&self) -> usize {
        self.token_tiles * 8
    }

    #[inline]
    fn tile_base(&self, page: usize, head: usize, lane_tile: usize, token_tile: usize) -> usize {
        (((page * self.heads + head) * self.lane_tiles + lane_tile) * self.token_tiles
            + token_tile)
            * 64
    }

    pub fn forward(&self, scale: f32) -> (PrimeOutput8<P>, PrimeTape8<P>) {
        let pages = self.tokens.div_ceil(P);
        let physical_tokens = self.physical_tokens();
        let mut output = PrimeOutput8 {
            tokens: self.tokens,
            heads: self.heads,
            lanes: self.lanes,
            token_tiles: self.token_tiles,
            lane_tiles: self.lane_tiles,
            values: vec![0.0; self.v.len()],
        };
        let mut tape = PrimeTape8 {
            tokens: self.tokens,
            heads: self.heads,
            physical_tokens,
            probabilities: vec![
                0.0;
                pages * self.heads * physical_tokens * physical_tokens
            ],
        };
        self.forward_into(scale, &mut output, &mut tape);
        (output, tape)
    }

    pub fn forward_into(
        &self,
        scale: f32,
        output: &mut PrimeOutput8<P>,
        tape: &mut PrimeTape8<P>,
    ) -> f32 {
        assert_eq!(
            (output.tokens, output.heads, output.lanes),
            (self.tokens, self.heads, self.lanes)
        );
        assert_eq!(
            (tape.tokens, tape.heads, tape.physical_tokens),
            (self.tokens, self.heads, self.physical_tokens())
        );
        output.values.fill(0.0);
        tape.probabilities.fill(0.0);
        let pages = self.tokens.div_ceil(P);
        let physical_tokens = self.physical_tokens();
        for page in 0..pages {
            let logical = (self.tokens - page * P).min(P);
            for head in 0..self.heads {
                let probability_base =
                    (page * self.heads + head) * physical_tokens * physical_tokens;
                let probabilities = &mut tape.probabilities
                    [probability_base..probability_base + physical_tokens * physical_tokens];
                for query_tile in 0..self.token_tiles {
                    for source_tile in 0..self.token_tiles {
                        let q = self.tile_base(page, head, 0, query_tile);
                        let k = self.tile_base(page, head, 0, source_tile);
                        let scores = unsafe {
                            probabilities
                                .as_mut_ptr()
                                .add(query_tile * 8 * physical_tokens + source_tile * 8)
                        };
                        qk_dispatch(
                            self.q[q..].as_ptr(),
                            self.k[k..].as_ptr(),
                            self.lane_tiles,
                            self.token_tiles * 64,
                            scale,
                            scores,
                            physical_tokens,
                        );
                    }
                }
                for query in 0..physical_tokens {
                    let row =
                        &mut probabilities[query * physical_tokens..(query + 1) * physical_tokens];
                    if query >= logical {
                        row.fill(0.0);
                        continue;
                    }
                    row[logical..].fill(f32::NEG_INFINITY);
                    let maximum = row[..logical]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for value in &mut row[..logical] {
                        *value = (*value - maximum).exp();
                        sum += *value;
                    }
                    let reciprocal = sum.recip();
                    for value in &mut row[..logical] {
                        *value *= reciprocal;
                    }
                    row[logical..].fill(0.0);
                }
                for query_tile in 0..self.token_tiles {
                    for lane_tile in 0..self.lane_tiles {
                        let v = self.tile_base(page, head, lane_tile, 0);
                        let out = output.tile_base(page, head, lane_tile, query_tile);
                        pv_dispatch(
                            probabilities
                                [query_tile * 8 * physical_tokens..]
                                .as_ptr(),
                            physical_tokens,
                            self.v[v..].as_ptr(),
                            self.token_tiles,
                            64,
                            output.values[out..].as_mut_ptr(),
                        );
                    }
                }
            }
        }
        output.values.iter().step_by(64).sum()
    }

    pub fn backward(
        &self,
        tape: &PrimeTape8<P>,
        output_adjoint: &PrimeOutput8<P>,
        scale: f32,
    ) -> PrimeAdjoint8<P> {
        let mut workspace = PrimeBackwardWorkspace8::new(self);
        let mut result = PrimeAdjoint8::zeros(self);
        self.backward_into(tape, output_adjoint, scale, &mut workspace, &mut result);
        result
    }

    pub fn backward_into(
        &self,
        tape: &PrimeTape8<P>,
        output_adjoint: &PrimeOutput8<P>,
        scale: f32,
        workspace: &mut PrimeBackwardWorkspace8<P>,
        result: &mut PrimeAdjoint8<P>,
    ) -> f32 {
        assert_eq!(
            (tape.tokens, tape.heads),
            (self.tokens, self.heads),
            "tape belongs to another logical attention shape"
        );
        assert_eq!(
            (output_adjoint.tokens, output_adjoint.heads, output_adjoint.lanes),
            (self.tokens, self.heads, self.lanes),
            "output cotangent belongs to another logical attention shape"
        );
        assert_eq!(workspace.physical_tokens, tape.physical_tokens);
        assert_eq!(result.dq.len(), self.q.len());
        assert_eq!(result.dk.len(), self.k.len());
        assert_eq!(result.dv.len(), self.v.len());
        let pages = self.tokens.div_ceil(P);
        let physical_tokens = tape.physical_tokens;
        result.dq.fill(0.0);
        result.dk.fill(0.0);
        result.dv.fill(0.0);
        let (dp, ds) = (&mut workspace.dp, &mut workspace.ds);
        for page in 0..pages {
            let logical = (self.tokens - page * P).min(P);
            for head in 0..self.heads {
                dp.fill(0.0);
                ds.fill(0.0);
                let probability_base =
                    (page * self.heads + head) * physical_tokens * physical_tokens;
                let probability = &tape.probabilities
                    [probability_base..probability_base + physical_tokens * physical_tokens];
                for query in 0..logical {
                    for source in 0..logical {
                        let mut dot = 0.0;
                        for lane_tile in 0..self.lane_tiles {
                            let do_base = output_adjoint.tile_base(
                                page,
                                head,
                                lane_tile,
                                query / 8,
                            ) + (query % 8) * 8;
                            let v_base =
                                self.tile_base(page, head, lane_tile, source / 8)
                                    + (source % 8) * 8;
                            dot += dot8_dispatch(
                                output_adjoint.values[do_base..].as_ptr(),
                                self.v[v_base..].as_ptr(),
                            );
                        }
                        dp[query * physical_tokens + source] = dot;
                    }
                    let row = query * physical_tokens;
                    let correction: f32 = (0..logical)
                        .map(|source| probability[row + source] * dp[row + source])
                        .sum();
                    for source in 0..logical {
                        ds[row + source] =
                            probability[row + source] * (dp[row + source] - correction) * scale;
                    }
                }

                // The cotangent layouts are the primal layouts.  Register
                // vector operations perform the transposed contractions; no
                // heap transpose or alternate gradient representation exists.
                for query in 0..logical {
                    for source in 0..logical {
                        let p = probability[query * physical_tokens + source];
                        let dz = ds[query * physical_tokens + source];
                        for lane_tile in 0..self.lane_tiles {
                            let q_base =
                                self.tile_base(page, head, lane_tile, query / 8)
                                    + (query % 8);
                            let k_base =
                                self.tile_base(page, head, lane_tile, source / 8)
                                    + (source % 8);
                            let do_base = output_adjoint.tile_base(
                                page,
                                head,
                                lane_tile,
                                query / 8,
                            ) + (query % 8) * 8;
                            let dv_base =
                                self.tile_base(page, head, lane_tile, source / 8)
                                    + (source % 8) * 8;
                            axpy8_dispatch(
                                p,
                                output_adjoint.values[do_base..].as_ptr(),
                                result.dv[dv_base..].as_mut_ptr(),
                            );
                            for feature in 0..8 {
                                result.dq[q_base + feature * 8] +=
                                    dz * self.k[k_base + feature * 8];
                                result.dk[k_base + feature * 8] +=
                                    dz * self.q[q_base + feature * 8];
                            }
                        }
                    }
                }
            }
        }
        result.dq.iter().step_by(64).sum::<f32>()
            + result.dk.iter().step_by(64).sum::<f32>()
            + result.dv.iter().step_by(64).sum::<f32>()
    }

    pub fn q_storage(&self) -> &[f32] {
        &self.q
    }

    pub fn k_storage(&self) -> &[f32] {
        &self.k
    }

    pub fn v_storage(&self) -> &[f32] {
        &self.v
    }

    fn unpack_feature_major(&self, storage: &[f32]) -> Vec<f32> {
        assert_eq!(storage.len(), self.q.len());
        let mut result = vec![0.0; self.tokens * self.heads * self.lanes];
        for token in 0..self.tokens {
            let page = token / P;
            let local = token % P;
            for head in 0..self.heads {
                for lane in 0..self.lanes {
                    let base = self.tile_base(page, head, lane / 8, local / 8);
                    result[(token * self.heads + head) * self.lanes + lane] =
                        storage[base + (lane % 8) * 8 + local % 8];
                }
            }
        }
        result
    }

    fn unpack_value_major(&self, storage: &[f32]) -> Vec<f32> {
        assert_eq!(storage.len(), self.v.len());
        let mut result = vec![0.0; self.tokens * self.heads * self.lanes];
        for token in 0..self.tokens {
            let page = token / P;
            let local = token % P;
            for head in 0..self.heads {
                for lane in 0..self.lanes {
                    let base = self.tile_base(page, head, lane / 8, local / 8);
                    result[(token * self.heads + head) * self.lanes + lane] =
                        storage[base + (local % 8) * 8 + lane % 8];
                }
            }
        }
        result
    }
}

impl<const P: usize> PrimeOutput8<P> {
    pub fn zeros(tokens: usize, heads: usize, lanes: usize) -> Self {
        assert!(P > 0 && tokens > 0 && heads > 0 && lanes > 0 && lanes % 8 == 0);
        let token_tiles = P.div_ceil(8);
        let lane_tiles = lanes / 8;
        let pages = tokens.div_ceil(P);
        Self {
            tokens,
            heads,
            lanes,
            token_tiles,
            lane_tiles,
            values: vec![0.0; pages * heads * lane_tiles * token_tiles * 64],
        }
    }

    #[inline]
    fn tile_base(&self, page: usize, head: usize, lane_tile: usize, token_tile: usize) -> usize {
        (((page * self.heads + head) * self.lane_tiles + lane_tile) * self.token_tiles
            + token_tile)
            * 64
    }

    pub fn from_token_major(
        tokens: usize,
        heads: usize,
        lanes: usize,
        values: &[f32],
    ) -> Self {
        let zero = vec![0.0; values.len()];
        let packed =
            PrimeAttention8::<P>::from_token_major(tokens, heads, lanes, &zero, &zero, values);
        Self {
            tokens,
            heads,
            lanes,
            token_tiles: packed.token_tiles,
            lane_tiles: packed.lane_tiles,
            values: packed.v,
        }
    }

    pub fn to_token_major(&self) -> Vec<f32> {
        let mut result = vec![0.0; self.tokens * self.heads * self.lanes];
        for token in 0..self.tokens {
            let page = token / P;
            let local = token % P;
            for head in 0..self.heads {
                for lane in 0..self.lanes {
                    let base = self.tile_base(page, head, lane / 8, local / 8);
                    result[(token * self.heads + head) * self.lanes + lane] =
                        self.values[base + (local % 8) * 8 + lane % 8];
                }
            }
        }
        result
    }

    pub fn storage(&self) -> &[f32] {
        &self.values
    }
}

impl<const P: usize> PrimeTape8<P> {
    pub fn new(tokens: usize, heads: usize) -> Self {
        assert!(P > 0 && tokens > 0 && heads > 0);
        let physical_tokens = P.next_multiple_of(8);
        Self {
            tokens,
            heads,
            physical_tokens,
            probabilities: vec![
                0.0;
                tokens.div_ceil(P) * heads * physical_tokens * physical_tokens
            ],
        }
    }
}

impl<const P: usize> PrimeAdjoint8<P> {
    pub fn zeros(attention: &PrimeAttention8<P>) -> Self {
        Self {
            dq: vec![0.0; attention.q.len()],
            dk: vec![0.0; attention.k.len()],
            dv: vec![0.0; attention.v.len()],
        }
    }

    pub fn to_token_major(
        &self,
        attention: &PrimeAttention8<P>,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            attention.unpack_feature_major(&self.dq),
            attention.unpack_feature_major(&self.dk),
            attention.unpack_value_major(&self.dv),
        )
    }
}

impl<const P: usize> PrimeBackwardWorkspace8<P> {
    pub fn new(attention: &PrimeAttention8<P>) -> Self {
        let physical_tokens = attention.physical_tokens();
        Self {
            physical_tokens,
            dp: vec![0.0; physical_tokens * physical_tokens],
            ds: vec![0.0; physical_tokens * physical_tokens],
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn qk_avx2_mr8_nr8(
    q: *const f32,
    k: *const f32,
    panels: usize,
    panel_stride: usize,
    scale: f32,
    scores: *mut f32,
    score_stride: usize,
) {
    use std::arch::x86_64::*;
    let mut c = [_mm256_setzero_ps(); 8];
    for panel in 0..panels {
        let q = q.add(panel * panel_stride);
        let k = k.add(panel * panel_stride);
        for feature in 0..8 {
            let keys = _mm256_loadu_ps(k.add(feature * 8));
            for query in 0..8 {
                c[query] = _mm256_fmadd_ps(
                    _mm256_set1_ps(*q.add(feature * 8 + query)),
                    keys,
                    c[query],
                );
            }
        }
    }
    let scale = _mm256_set1_ps(scale);
    for query in 0..8 {
        _mm256_storeu_ps(
            scores.add(query * score_stride),
            _mm256_mul_ps(c[query], scale),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn qk_dispatch(
    q: *const f32,
    k: *const f32,
    panels: usize,
    panel_stride: usize,
    scale: f32,
    scores: *mut f32,
    score_stride: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            qk_avx2_mr8_nr8(
                q,
                k,
                panels,
                panel_stride,
                scale,
                scores,
                score_stride,
            )
        };
        return;
    }
    for query in 0..8 {
        for source in 0..8 {
            let mut sum = 0.0;
            for panel in 0..panels {
                for feature in 0..8 {
                    unsafe {
                        sum += *q.add(panel * panel_stride + feature * 8 + query)
                            * *k.add(panel * panel_stride + feature * 8 + source);
                    }
                }
            }
            unsafe { *scores.add(query * score_stride + source) = sum * scale };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pv_avx2_mr8_nr8(
    probability: *const f32,
    probability_stride: usize,
    v: *const f32,
    source_tiles: usize,
    v_tile_stride: usize,
    output: *mut f32,
) {
    use std::arch::x86_64::*;
    let mut c = [_mm256_setzero_ps(); 8];
    for source_tile in 0..source_tiles {
        let v = v.add(source_tile * v_tile_stride);
        for source in 0..8 {
            let values = _mm256_loadu_ps(v.add(source * 8));
            for query in 0..8 {
                c[query] = _mm256_fmadd_ps(
                    _mm256_set1_ps(
                        *probability.add(query * probability_stride + source_tile * 8 + source),
                    ),
                    values,
                    c[query],
                );
            }
        }
    }
    for query in 0..8 {
        _mm256_storeu_ps(output.add(query * 8), c[query]);
    }
}

fn pv_dispatch(
    probability: *const f32,
    probability_stride: usize,
    v: *const f32,
    source_tiles: usize,
    v_tile_stride: usize,
    output: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            pv_avx2_mr8_nr8(
                probability,
                probability_stride,
                v,
                source_tiles,
                v_tile_stride,
                output,
            )
        };
        return;
    }
    for query in 0..8 {
        for feature in 0..8 {
            let mut sum = 0.0;
            for source_tile in 0..source_tiles {
                for source in 0..8 {
                    unsafe {
                        sum += *probability
                            .add(query * probability_stride + source_tile * 8 + source)
                            * *v.add(source_tile * v_tile_stride + source * 8 + feature);
                    }
                }
            }
            unsafe { *output.add(query * 8 + feature) = sum };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot8_avx2(left: *const f32, right: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let product = _mm256_mul_ps(_mm256_loadu_ps(left), _mm256_loadu_ps(right));
    let sum = _mm_add_ps(
        _mm256_castps256_ps128(product),
        _mm256_extractf128_ps(product, 1),
    );
    let sum = _mm_hadd_ps(sum, sum);
    _mm_cvtss_f32(_mm_hadd_ps(sum, sum))
}

fn dot8_dispatch(left: *const f32, right: *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { dot8_avx2(left, right) };
    }
    (0..8).map(|lane| unsafe { *left.add(lane) * *right.add(lane) }).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy8_avx2(scale: f32, input: *const f32, output: *mut f32) {
    use std::arch::x86_64::*;
    _mm256_storeu_ps(
        output,
        _mm256_fmadd_ps(
            _mm256_set1_ps(scale),
            _mm256_loadu_ps(input),
            _mm256_loadu_ps(output),
        ),
    );
}

fn axpy8_dispatch(scale: f32, input: *const f32, output: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe { axpy8_avx2(scale, input, output) };
        return;
    }
    for lane in 0..8 {
        unsafe { *output.add(lane) += scale * *input.add(lane) };
    }
}

/// Arithmetic-only harness for the MR8xNR8 QK leaf.
#[doc(hidden)]
pub fn microbench_qk_mr8_nr8(
    q: &[f32],
    k: &[f32],
    lane_panels: usize,
    scale: f32,
    scores: &mut [f32],
) -> f32 {
    assert_eq!(q.len(), lane_panels * 64);
    assert_eq!(k.len(), lane_panels * 64);
    assert_eq!(scores.len(), 64);
    qk_dispatch(
        q.as_ptr(),
        k.as_ptr(),
        lane_panels,
        64,
        scale,
        scores.as_mut_ptr(),
        8,
    );
    scores.iter().step_by(8).sum()
}

/// Arithmetic-only harness for the MR8xNR8 PV leaf.
#[doc(hidden)]
pub fn microbench_pv_mr8_nr8(
    weights: &[f32],
    v: &[f32],
    source_tiles: usize,
    output: &mut [f32],
) -> f32 {
    assert_eq!(weights.len(), source_tiles * 64);
    assert_eq!(v.len(), source_tiles * 64);
    assert_eq!(output.len(), 64);
    output.fill(0.0);
    pv_dispatch(
        weights.as_ptr(),
        source_tiles * 8,
        v.as_ptr(),
        source_tiles,
        64,
        output.as_mut_ptr(),
    );
    output.iter().step_by(8).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_prime<const P: usize>() {
        let (tokens, heads, lanes) = (P + 3, 1, 16);
        let count = tokens * heads * lanes;
        let q: Vec<_> = (0..count)
            .map(|index| ((index * 17 % 101) as f32 - 50.0) * 0.007)
            .collect();
        let k: Vec<_> = (0..count)
            .map(|index| ((index * 29 % 103) as f32 - 51.0) * 0.006)
            .collect();
        let v: Vec<_> = (0..count)
            .map(|index| ((index * 43 % 107) as f32 - 53.0) * 0.005)
            .collect();
        let output_adjoint: Vec<_> = (0..count)
            .map(|index| ((index * 61 % 109) as f32 - 54.0) * 0.004)
            .collect();
        let scale = (lanes as f32).sqrt().recip();
        let attention = PrimeAttention8::<P>::from_token_major(
            tokens, heads, lanes, &q, &k, &v,
        );
        let (output, tape) = attention.forward(scale);
        let actual_output = output.to_token_major();
        let packed_output_adjoint =
            PrimeOutput8::<P>::from_token_major(tokens, heads, lanes, &output_adjoint);
        let actual_adjoint = attention.backward(&tape, &packed_output_adjoint, scale);
        let (actual_dq, actual_dk, actual_dv) = actual_adjoint.to_token_major(&attention);

        let mut expected_output = vec![0.0; count];
        let mut expected_dq = vec![0.0; count];
        let mut expected_dk = vec![0.0; count];
        let mut expected_dv = vec![0.0; count];
        for first in (0..tokens).step_by(P) {
            let end = (first + P).min(tokens);
            let block = end - first;
            let mut probability = vec![0.0; block * block];
            for query in 0..block {
                for source in 0..block {
                    probability[query * block + source] = scale
                        * (0..lanes)
                            .map(|lane| {
                                q[(first + query) * lanes + lane]
                                    * k[(first + source) * lanes + lane]
                            })
                            .sum::<f32>();
                }
                let row = &mut probability[query * block..(query + 1) * block];
                let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let denominator: f32 = row.iter().map(|value| (*value - maximum).exp()).sum();
                for value in row {
                    *value = (*value - maximum).exp() / denominator;
                }
            }
            let mut ds = vec![0.0; block * block];
            for query in 0..block {
                let mut correction = 0.0;
                for source in 0..block {
                    let dp: f32 = (0..lanes)
                        .map(|lane| {
                            output_adjoint[(first + query) * lanes + lane]
                                * v[(first + source) * lanes + lane]
                        })
                        .sum();
                    ds[query * block + source] = dp;
                    correction += probability[query * block + source] * dp;
                }
                for source in 0..block {
                    ds[query * block + source] = probability[query * block + source]
                        * (ds[query * block + source] - correction)
                        * scale;
                }
            }
            for query in 0..block {
                for source in 0..block {
                    let p = probability[query * block + source];
                    let dz = ds[query * block + source];
                    for lane in 0..lanes {
                        expected_output[(first + query) * lanes + lane] +=
                            p * v[(first + source) * lanes + lane];
                        expected_dv[(first + source) * lanes + lane] +=
                            p * output_adjoint[(first + query) * lanes + lane];
                        expected_dq[(first + query) * lanes + lane] +=
                            dz * k[(first + source) * lanes + lane];
                        expected_dk[(first + source) * lanes + lane] +=
                            dz * q[(first + query) * lanes + lane];
                    }
                }
            }
        }
        for (name, actual, expected) in [
            ("output", &actual_output, &expected_output),
            ("dQ", &actual_dq, &expected_dq),
            ("dK", &actual_dk, &expected_dk),
            ("dV", &actual_dv, &expected_dv),
        ] {
            let error = actual
                .iter()
                .zip(expected)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0f32, f32::max);
            assert!(error < 3.0e-5, "P={P} {name} max error {error}");
        }
    }

    #[test]
    fn square8_primal_and_reverse_match_all_prime_oracles_with_ragged_tails() {
        verify_prime::<29>();
        verify_prime::<37>();
        verify_prime::<53>();
        verify_prime::<71>();
        verify_prime::<89>();
    }

    #[test]
    fn square8_hot_paths_reuse_preallocated_buffers() {
        let (tokens, lanes) = (29, 16);
        let values = vec![0.125; tokens * lanes];
        let attention =
            PrimeAttention8::<29>::from_token_major(tokens, 1, lanes, &values, &values, &values);
        let mut output = PrimeOutput8::<29>::zeros(tokens, 1, lanes);
        let mut tape = PrimeTape8::<29>::new(tokens, 1);
        let output_adjoint = PrimeOutput8::<29>::from_token_major(tokens, 1, lanes, &values);
        let mut workspace = PrimeBackwardWorkspace8::new(&attention);
        let mut adjoint = PrimeAdjoint8::zeros(&attention);
        let pointers = (
            output.values.as_ptr(),
            tape.probabilities.as_ptr(),
            workspace.dp.as_ptr(),
            workspace.ds.as_ptr(),
            adjoint.dq.as_ptr(),
            adjoint.dk.as_ptr(),
            adjoint.dv.as_ptr(),
        );
        for _ in 0..3 {
            attention.forward_into(0.25, &mut output, &mut tape);
            attention.backward_into(
                &tape,
                &output_adjoint,
                0.25,
                &mut workspace,
                &mut adjoint,
            );
        }
        assert_eq!(
            pointers,
            (
                output.values.as_ptr(),
                tape.probabilities.as_ptr(),
                workspace.dp.as_ptr(),
                workspace.ds.as_ptr(),
                adjoint.dq.as_ptr(),
                adjoint.dk.as_ptr(),
                adjoint.dv.as_ptr(),
            )
        );
    }
}
