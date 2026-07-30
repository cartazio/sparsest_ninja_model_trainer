//! Narrow dense-kernel boundary for attention panels.
//!
//! Apple builds use Accelerate directly. Linux builds may select OpenBLAS or
//! BLIS through the corresponding Cargo feature.
//! Other targets retain a scalar oracle for tests and portability.

#[cfg(all(feature = "openblas", feature = "blis"))]
compile_error!("select at most one system BLAS feature: `openblas` or `blis`");

use numerical_layout::{Dense, Layout, Padded};
use std::mem::MaybeUninit;
use std::ops::{Index, IndexMut};

pub(crate) struct FloatBuffer {
    data: Box<[f32]>,
}

impl FloatBuffer {
    pub(crate) fn zeros(len: usize) -> Self {
        Self {
            data: vec![0.0; len].into_boxed_slice(),
        }
    }

    pub(crate) fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }
}

/// Allocation whose elements do not become `f32` until one total writer has
/// initialized every slot.  Keeping this state distinct prevents a scoped
/// allocation from paying for a zero fill immediately before a complete
/// overwrite.
struct FloatBufferWriter {
    data: Box<[MaybeUninit<f32>]>,
}

/// Total writer for one token-major tensor.  Its rows contain
/// `MaybeUninit<f32>`, so kernels cannot accidentally read or add to storage
/// before the producer has initialized it.
pub(crate) struct TokenMatrixWriter {
    layout: Dense<2>,
    data: FloatBufferWriter,
}

impl TokenMatrixWriter {
    pub(crate) fn new(tokens: usize, features: usize) -> Self {
        let layout = Dense::row([features, tokens]);
        let data = FloatBufferWriter::new(layout.len());
        Self { layout, data }
    }

    pub(crate) fn row_mut(&mut self, token: usize) -> &mut [MaybeUninit<f32>] {
        let features = self.layout.logical_shape()[0];
        let tokens = self.layout.logical_shape()[1];
        assert!(token < tokens, "token-matrix writer row out of bounds");
        let start = token * features;
        &mut self.data.as_mut_slice()[start..start + features]
    }

    /// Every element in every row must have been written exactly as an `f32`.
    pub(crate) unsafe fn finish(self) -> TokenMatrix {
        TokenMatrix {
            data: self.data.finish(),
            layout: self.layout,
        }
    }
}

impl FloatBufferWriter {
    fn new(len: usize) -> Self {
        Self {
            data: Box::<[f32]>::new_uninit_slice(len),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [MaybeUninit<f32>] {
        &mut self.data
    }

    /// The caller proves that its total writer initialized every element.
    unsafe fn finish(self) -> FloatBuffer {
        FloatBuffer {
            data: self.data.assume_init(),
        }
    }
}
/// Flat token-major model storage with logical XYZ axes `[feature, token]`.
/// Features are unit-stride and the distance between token rows is exactly
/// `features`; unlike `Vec<Vec<f32>>`, both facts are representation laws.
pub struct TokenMatrix {
    layout: Dense<2>,
    data: FloatBuffer,
}

impl Clone for TokenMatrix {
    fn clone(&self) -> Self {
        Self {
            layout: self.layout.clone(),
            data: FloatBuffer {
                data: self.data.as_slice().to_vec().into_boxed_slice(),
            },
        }
    }
}

impl TokenMatrix {
    pub(crate) fn as_slice(&self) -> &[f32] {
        self.data.as_slice()
    }

    pub fn zeros(tokens: usize, features: usize) -> Self {
        let layout = Dense::row([features, tokens]);
        Self {
            data: FloatBuffer::zeros(layout.len()),
            layout,
        }
    }

    pub fn from_fn(
        tokens: usize,
        features: usize,
        mut value: impl FnMut(usize, usize) -> f32,
    ) -> Self {
        let layout = Dense::row([features, tokens]);
        let mut writer = FloatBufferWriter::new(layout.len());
        let data = writer.as_mut_slice();
        for token in 0..tokens {
            for feature in 0..features {
                data[token * features + feature].write(value(token, feature));
            }
        }
        Self {
            // The nested loops cover exactly `tokens * features == layout.len()`.
            data: unsafe { writer.finish() },
            layout,
        }
    }

    pub fn tokens(&self) -> usize {
        self.layout.logical_shape()[1]
    }
    pub fn features(&self) -> usize {
        self.layout.logical_shape()[0]
    }

    pub fn row(&self, token: usize) -> &[f32] {
        assert!(token < self.tokens(), "token-matrix row out of bounds");
        if self.features() == 0 {
            return &self.data.as_slice()[0..0];
        }
        let start = self
            .layout
            .to_address([0, token])
            .expect("valid token-matrix row");
        &self.data.as_slice()[start..start + self.features()]
    }

    pub fn row_mut(&mut self, token: usize) -> &mut [f32] {
        assert!(token < self.tokens(), "token-matrix row out of bounds");
        if self.features() == 0 {
            return &mut self.data.as_mut_slice()[0..0];
        }
        let start = self
            .layout
            .to_address([0, token])
            .expect("valid token-matrix row");
        let features = self.features();
        &mut self.data.as_mut_slice()[start..start + features]
    }

    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[f32]> {
        self.data.as_slice().chunks_exact(self.features())
    }

    pub fn rows_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [f32]> {
        let features = self.features();
        self.data.as_mut_slice().chunks_exact_mut(features)
    }
}

impl Index<usize> for TokenMatrix {
    type Output = [f32];
    fn index(&self, token: usize) -> &Self::Output {
        self.row(token)
    }
}

impl IndexMut<usize> for TokenMatrix {
    fn index_mut(&mut self, token: usize) -> &mut Self::Output {
        self.row_mut(token)
    }
}

/// Flat head-major attention storage with logical XYZ axes
/// `[lane, token, head]`. Lanes are unit-stride and an entire head panel is
/// contiguous for GEMM. Token-major model vectors are an explicit reformat,
/// not a second interpretation of the same addresses.
pub struct HeadPanel {
    layout: Dense<3>,
    data: Vec<f32>,
    lanes: usize,
    tokens: usize,
    heads: usize,
}

/// Feature-major storage: `[feature][padded token]`. Sixteen-token blocks are
/// contiguous views, not an outer physical dimension, so a projection kernel
/// can traverse one complete feature line in a single call.
type FeaturePanelLayout = Padded<Dense<2>, 2>;

pub struct FeaturePanel {
    layout: FeaturePanelLayout,
    data: FloatBuffer,
}

/// Copyable read capability. Copying this view is the explicit fan-out/split
/// operation; all copies alias the same immutable panel.
#[derive(Clone, Copy)]
pub struct PanelRead<'a> {
    panel: &'a FeaturePanel,
}

/// One logical feature as a sequence of contiguous 16-token kernel lines.
#[derive(Clone, Copy)]
pub struct PanelFeatureRead<'a> {
    panel: &'a FeaturePanel,
    feature: usize,
}

/// Unique additive write capability. This is the explicit fan-in/join object:
/// branches may reborrow it sequentially, but cannot duplicate it or overwrite
/// the accumulated value through this interface.
pub struct PanelSum<'a> {
    panel: &'a mut FeaturePanel,
}

impl FeaturePanel {
    pub const TOKEN_BLOCK: usize = 16;

    fn representation(logical_tokens: usize, features: usize) -> (FeaturePanelLayout, usize) {
        let physical_tokens = logical_tokens.div_ceil(Self::TOKEN_BLOCK) * Self::TOKEN_BLOCK;
        let physical = Dense::row([physical_tokens, features]);
        let layout = Padded::new(physical, [logical_tokens, features])
            .expect("token-block panel physical extent covers its logical shape");
        let storage_len = physical_tokens
            .checked_mul(features)
            .expect("token-block panel storage extent overflows usize");
        (layout, storage_len)
    }

    pub fn zeros(features: usize, logical_tokens: usize) -> Self {
        let (layout, storage_len) = Self::representation(logical_tokens, features);
        Self {
            data: FloatBuffer::zeros(storage_len),
            layout,
        }
    }

    pub fn from_token_matrix(rows: &TokenMatrix) -> Self {
        let logical_tokens = rows.tokens();
        let features = rows.features();
        let (layout, storage_len) = Self::representation(logical_tokens, features);
        let token_blocks = logical_tokens.div_ceil(Self::TOKEN_BLOCK);
        let mut writer = FloatBufferWriter::new(storage_len);
        let data = writer.as_mut_slice();
        for block in 0..token_blocks {
            let valid = (logical_tokens - block * Self::TOKEN_BLOCK).min(Self::TOKEN_BLOCK);
            let first_token = block * Self::TOKEN_BLOCK;
            for feature in 0..features {
                let start = layout
                    .to_address([first_token, feature])
                    .expect("valid feature-panel block coordinate");
                let line = &mut data[start..start + Self::TOKEN_BLOCK];
                for lane in 0..valid {
                    line[lane].write(rows[first_token + lane][feature]);
                }
                for lane in &mut line[valid..] {
                    lane.write(0.0);
                }
            }
        }
        Self {
            // Every physical line is written, including final-block padding.
            data: unsafe { writer.finish() },
            layout,
        }
    }

    fn feature_block(&self, block: usize, feature: usize) -> &[f32] {
        assert!(
            block < self.token_blocks(),
            "feature-panel block out of bounds"
        );
        let start = self
            .layout
            .to_address([block * Self::TOKEN_BLOCK, feature])
            .expect("valid feature-panel block coordinate");
        &self.data.as_slice()[start..start + Self::TOKEN_BLOCK]
    }

    fn feature_span(&self, feature: usize) -> &[f32] {
        assert!(
            feature < self.features(),
            "feature-panel feature out of bounds"
        );
        let physical_tokens = self.physical_tokens();
        if physical_tokens == 0 {
            return &self.data.as_slice()[0..0];
        }
        let start = self
            .layout
            .to_address([0, feature])
            .expect("valid feature-panel feature coordinate");
        &self.data.as_slice()[start..start + physical_tokens]
    }

    fn feature_span_mut(&mut self, feature: usize) -> &mut [f32] {
        assert!(
            feature < self.features(),
            "feature-panel feature out of bounds"
        );
        let physical_tokens = self.physical_tokens();
        if physical_tokens == 0 {
            return &mut self.data.as_mut_slice()[0..0];
        }
        let start = self
            .layout
            .to_address([0, feature])
            .expect("valid feature-panel feature coordinate");
        &mut self.data.as_mut_slice()[start..start + physical_tokens]
    }

    pub fn logical_tokens(&self) -> usize {
        self.layout.logical_shape()[0]
    }
    pub fn physical_tokens(&self) -> usize {
        self.token_blocks() * Self::TOKEN_BLOCK
    }
    pub fn token_blocks(&self) -> usize {
        self.layout.block_extent()[0] / Self::TOKEN_BLOCK
    }
    pub fn valid_lanes(&self, block: usize) -> usize {
        assert!(
            block < self.token_blocks(),
            "feature-panel block out of bounds"
        );
        if block + 1 < self.token_blocks() || self.logical_tokens() % Self::TOKEN_BLOCK == 0 {
            Self::TOKEN_BLOCK
        } else {
            self.logical_tokens() % Self::TOKEN_BLOCK
        }
    }
    pub fn features(&self) -> usize {
        self.layout.logical_shape()[1]
    }

    pub fn read(&self) -> PanelRead<'_> {
        PanelRead { panel: self }
    }

    pub fn sum(&mut self) -> PanelSum<'_> {
        PanelSum { panel: self }
    }

    pub fn into_token_matrix(self) -> TokenMatrix {
        let [logical_tokens, features] = self.layout.logical_shape();
        let row_layout = Dense::row([features, logical_tokens]);
        let mut writer = FloatBufferWriter::new(row_layout.len());
        let rows = writer.as_mut_slice();
        for block in 0..self.token_blocks() {
            let valid = self.valid_lanes(block);
            let first_token = block * Self::TOKEN_BLOCK;
            for feature in 0..self.features() {
                let line = self.feature_block(block, feature);
                for lane in 0..valid {
                    rows[(first_token + lane) * features + feature].write(line[lane]);
                }
            }
        }
        TokenMatrix {
            // The block/lane traversal covers every logical token-feature pair.
            data: unsafe { writer.finish() },
            layout: row_layout,
        }
    }
}

impl<'a> PanelRead<'a> {
    pub fn feature(self, feature: usize) -> PanelFeatureRead<'a> {
        assert!(
            feature < self.features(),
            "feature-panel feature out of bounds"
        );
        PanelFeatureRead {
            panel: self.panel,
            feature,
        }
    }

    pub fn logical_tokens(self) -> usize {
        self.panel.logical_tokens()
    }
    pub fn physical_tokens(self) -> usize {
        self.panel.physical_tokens()
    }
    pub fn features(self) -> usize {
        self.panel.features()
    }
    pub fn token_blocks(self) -> usize {
        self.panel.token_blocks()
    }
    pub fn valid_lanes(self, block: usize) -> usize {
        self.panel.valid_lanes(block)
    }
}

impl<'a> PanelFeatureRead<'a> {
    pub fn span(self) -> &'a [f32] {
        self.panel.feature_span(self.feature)
    }

    pub fn block(self, block: usize) -> &'a [f32] {
        self.panel.feature_block(block, self.feature)
    }

    pub fn token_blocks(self) -> usize {
        self.panel.token_blocks()
    }

    pub fn valid_lanes(self, block: usize) -> usize {
        self.panel.valid_lanes(block)
    }
}

impl<'a> PanelSum<'a> {
    pub fn reborrow(&mut self) -> PanelSum<'_> {
        PanelSum { panel: self.panel }
    }

    pub fn logical_tokens(&self) -> usize {
        self.panel.logical_tokens()
    }
    pub fn physical_tokens(&self) -> usize {
        self.panel.physical_tokens()
    }
    pub fn features(&self) -> usize {
        self.panel.features()
    }
    pub fn token_blocks(&self) -> usize {
        self.panel.token_blocks()
    }

    pub fn add_scaled(&mut self, feature: usize, scale: f32, source: PanelFeatureRead<'_>) {
        assert_eq!(self.physical_tokens(), source.span().len());
        panel_axpy(scale, source.span(), self.panel.feature_span_mut(feature));
    }

    pub fn add_scaled4(
        &mut self,
        feature: usize,
        scales: [f32; 4],
        sources: [PanelFeatureRead<'_>; 4],
    ) {
        assert!(sources
            .iter()
            .all(|source| source.span().len() == self.physical_tokens()));
        panel_axpy4(
            scales,
            sources.map(|source| source.span()),
            self.panel.feature_span_mut(feature),
        );
    }

    pub fn dot_axpy(
        &mut self,
        feature: usize,
        scale: f32,
        shared: PanelFeatureRead<'_>,
        dot_rhs: PanelFeatureRead<'_>,
    ) -> f32 {
        assert_eq!(self.physical_tokens(), shared.span().len());
        assert_eq!(self.physical_tokens(), dot_rhs.span().len());
        panel_dot_axpy(
            scale,
            shared.span(),
            dot_rhs.span(),
            self.panel.feature_span_mut(feature),
        )
    }
}

pub fn panel_feature_dot(left: PanelFeatureRead<'_>, right: PanelFeatureRead<'_>) -> f32 {
    panel_dot(left.span(), right.span())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn panel_axpy_avx2_fma(scale: f32, input: &[f32], output: &mut [f32]) {
    use std::arch::x86_64::*;
    let scale_vector = _mm256_set1_ps(scale);
    let mut index = 0;
    while index + 8 <= input.len() {
        let x = _mm256_loadu_ps(input.as_ptr().add(index));
        let y = _mm256_loadu_ps(output.as_ptr().add(index));
        _mm256_storeu_ps(
            output.as_mut_ptr().add(index),
            _mm256_fmadd_ps(scale_vector, x, y),
        );
        index += 8;
    }
    for index in index..input.len() {
        output[index] += scale * input[index];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn panel_dot_avx2_fma(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut sums = _mm256_setzero_ps();
    let mut index = 0;
    while index + 8 <= left.len() {
        let a = _mm256_loadu_ps(left.as_ptr().add(index));
        let b = _mm256_loadu_ps(right.as_ptr().add(index));
        sums = _mm256_fmadd_ps(a, b, sums);
        index += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), sums);
    let mut result = lanes.into_iter().sum::<f32>();
    for index in index..left.len() {
        result += left[index] * right[index];
    }
    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn panel_axpy4_avx2_fma(scales: [f32; 4], inputs: [&[f32]; 4], output: &mut [f32]) {
    use std::arch::x86_64::*;
    let weights = scales.map(|scale| _mm256_set1_ps(scale));
    let mut index = 0;
    while index + 8 <= output.len() {
        let mut sum = _mm256_loadu_ps(output.as_ptr().add(index));
        sum = _mm256_fmadd_ps(
            weights[0],
            _mm256_loadu_ps(inputs[0].as_ptr().add(index)),
            sum,
        );
        sum = _mm256_fmadd_ps(
            weights[1],
            _mm256_loadu_ps(inputs[1].as_ptr().add(index)),
            sum,
        );
        sum = _mm256_fmadd_ps(
            weights[2],
            _mm256_loadu_ps(inputs[2].as_ptr().add(index)),
            sum,
        );
        sum = _mm256_fmadd_ps(
            weights[3],
            _mm256_loadu_ps(inputs[3].as_ptr().add(index)),
            sum,
        );
        _mm256_storeu_ps(output.as_mut_ptr().add(index), sum);
        index += 8;
    }
    for index in index..output.len() {
        output[index] += scales[0] * inputs[0][index]
            + scales[1] * inputs[1][index]
            + scales[2] * inputs[2][index]
            + scales[3] * inputs[3][index];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn panel_axpy8_avx2_fma(scales: [f32; 8], inputs: [&[f32]; 8], output: &mut [f32]) {
    use std::arch::x86_64::*;
    let weights = scales.map(|scale| _mm256_set1_ps(scale));
    let mut index = 0;
    while index + 8 <= output.len() {
        let mut sum = _mm256_loadu_ps(output.as_ptr().add(index));
        for edge in 0..8 {
            sum = _mm256_fmadd_ps(
                weights[edge],
                _mm256_loadu_ps(inputs[edge].as_ptr().add(index)),
                sum,
            );
        }
        _mm256_storeu_ps(output.as_mut_ptr().add(index), sum);
        index += 8;
    }
    for index in index..output.len() {
        for edge in 0..8 {
            output[index] += scales[edge] * inputs[edge][index];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn panel_dot_axpy_avx2_fma(
    scale: f32,
    shared: &[f32],
    dot_rhs: &[f32],
    output: &mut [f32],
) -> f32 {
    use std::arch::x86_64::*;
    let weight = _mm256_set1_ps(scale);
    let mut sums = [_mm256_setzero_ps(); 4];
    let mut index = 0;
    while index + 32 <= shared.len() {
        for lane in 0..4 {
            let offset = index + lane * 8;
            let common = _mm256_loadu_ps(shared.as_ptr().add(offset));
            let rhs = _mm256_loadu_ps(dot_rhs.as_ptr().add(offset));
            let prior = _mm256_loadu_ps(output.as_ptr().add(offset));
            sums[lane] = _mm256_fmadd_ps(common, rhs, sums[lane]);
            _mm256_storeu_ps(
                output.as_mut_ptr().add(offset),
                _mm256_fmadd_ps(weight, common, prior),
            );
        }
        index += 32;
    }
    while index + 8 <= shared.len() {
        let common = _mm256_loadu_ps(shared.as_ptr().add(index));
        let rhs = _mm256_loadu_ps(dot_rhs.as_ptr().add(index));
        let prior = _mm256_loadu_ps(output.as_ptr().add(index));
        sums[0] = _mm256_fmadd_ps(common, rhs, sums[0]);
        _mm256_storeu_ps(
            output.as_mut_ptr().add(index),
            _mm256_fmadd_ps(weight, common, prior),
        );
        index += 8;
    }
    let pair01 = _mm256_add_ps(sums[0], sums[1]);
    let pair23 = _mm256_add_ps(sums[2], sums[3]);
    let total = _mm256_add_ps(pair01, pair23);
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), total);
    let mut result = lanes.into_iter().sum::<f32>();
    for index in index..shared.len() {
        result += shared[index] * dot_rhs[index];
        output[index] += scale * shared[index];
    }
    result
}

#[inline]
pub fn panel_axpy(scale: f32, input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            panel_axpy_avx2_fma(scale, input, output);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut index = 0;
        while index + 4 <= input.len() {
            let x = vld1q_f32(input.as_ptr().add(index));
            let y = vld1q_f32(output.as_ptr().add(index));
            vst1q_f32(output.as_mut_ptr().add(index), vfmaq_n_f32(y, x, scale));
            index += 4;
        }
        for index in index..input.len() {
            output[index] += scale * input[index];
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (output, input) in output.iter_mut().zip(input) {
        *output += scale * input;
    }
}

/// Four sparse edges sharing one output row. Keeping the output panel resident
/// across all four FMAs avoids four independent read/modify/write traversals.
#[inline]
pub fn panel_axpy4(scales: [f32; 4], inputs: [&[f32]; 4], output: &mut [f32]) {
    assert!(inputs.iter().all(|input| input.len() == output.len()));
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            panel_axpy4_avx2_fma(scales, inputs, output);
        }
        return;
    }
    for index in 0..output.len() {
        for edge in 0..4 {
            output[index] += scales[edge] * inputs[edge][index];
        }
    }
}

/// Eight-edge form of [`panel_axpy4`]. This is intentionally a separate
/// candidate so production can select by measurement instead of assuming that
/// the wider register footprint wins.
#[inline]
pub fn panel_axpy8(scales: [f32; 8], inputs: [&[f32]; 8], output: &mut [f32]) {
    assert!(inputs.iter().all(|input| input.len() == output.len()));
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            panel_axpy8_avx2_fma(scales, inputs, output);
        }
        return;
    }
    for index in 0..output.len() {
        for edge in 0..8 {
            output[index] += scales[edge] * inputs[edge][index];
        }
    }
}

#[inline]
pub fn panel_dot(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { panel_dot_avx2_fma(left, right) };
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut sums = vdupq_n_f32(0.0);
        let mut index = 0;
        while index + 4 <= left.len() {
            let a = vld1q_f32(left.as_ptr().add(index));
            let b = vld1q_f32(right.as_ptr().add(index));
            sums = vfmaq_f32(sums, a, b);
            index += 4;
        }
        let mut result = vaddvq_f32(sums);
        for index in index..left.len() {
            result += left[index] * right[index];
        }
        return result;
    }
    #[cfg(not(target_arch = "aarch64"))]
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

/// Reverse edge microkernel:
///
/// `gradient += dot(shared, dot_rhs)` and `output += scale * shared`.
///
/// `shared` is the output adjoint in a sparse VJP. Fusing the operations reads
/// that panel once instead of once for the dot and again for the AXPY.
#[inline]
pub fn panel_dot_axpy(scale: f32, shared: &[f32], dot_rhs: &[f32], output: &mut [f32]) -> f32 {
    assert_eq!(shared.len(), dot_rhs.len());
    assert_eq!(shared.len(), output.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { panel_dot_axpy_avx2_fma(scale, shared, dot_rhs, output) };
    }
    let mut dot = 0.0;
    for index in 0..shared.len() {
        dot += shared[index] * dot_rhs[index];
        output[index] += scale * shared[index];
    }
    dot
}

impl HeadPanel {
    pub fn zeros(heads: usize, tokens: usize, lanes: usize) -> Self {
        let layout = Dense::row([lanes, tokens, heads]);
        Self {
            data: vec![0.0; layout.len()],
            layout,
            lanes,
            tokens,
            heads,
        }
    }

    pub fn from_token_matrix(rows: &TokenMatrix, heads: usize, lanes: usize) -> Self {
        assert_eq!(rows.features(), heads * lanes);
        let mut panel = Self::zeros(heads, rows.tokens(), lanes);
        for (token, row) in rows.rows().enumerate() {
            for head in 0..heads {
                let destination = panel
                    .layout
                    .to_address([0, token, head])
                    .expect("valid head-panel coordinate");
                let source = head * lanes;
                panel.data[destination..destination + lanes]
                    .copy_from_slice(&row[source..source + lanes]);
            }
        }
        panel
    }

    pub fn head(&self, head: usize) -> &[f32] {
        let start = self
            .layout
            .to_address([0, 0, head])
            .expect("valid head-panel coordinate");
        &self.data[start..start + self.tokens * self.lanes]
    }

    pub fn head_mut(&mut self, head: usize) -> &mut [f32] {
        let start = self
            .layout
            .to_address([0, 0, head])
            .expect("valid head-panel coordinate");
        &mut self.data[start..start + self.tokens * self.lanes]
    }

    pub fn write_token_matrix(&self, rows: &mut TokenMatrix) {
        assert_eq!(rows.tokens(), self.tokens);
        assert_eq!(rows.features(), self.heads * self.lanes);
        for (token, row) in rows.rows_mut().enumerate() {
            for head in 0..self.heads {
                let source = self
                    .layout
                    .to_address([0, token, head])
                    .expect("valid head-panel coordinate");
                let destination = head * self.lanes;
                row[destination..destination + self.lanes]
                    .copy_from_slice(&self.data[source..source + self.lanes]);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub enum Transpose {
    No,
    Yes,
}

pub const fn accelerated() -> bool {
    cfg!(any(
        target_os = "macos",
        all(target_os = "linux", feature = "openblas"),
        all(target_os = "linux", feature = "blis")
    ))
}

pub const fn sgemm_backend_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "accelerate_cblas_sgemm"
    } else if cfg!(all(target_os = "linux", feature = "blis")) {
        "blis_cblas_sgemm"
    } else if cfg!(all(target_os = "linux", feature = "openblas")) {
        "openblas_cblas_sgemm"
    } else {
        "rust_scalar_sgemm"
    }
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
#[cfg(target_os = "macos")]
unsafe extern "C" {}

#[cfg(all(target_os = "linux", feature = "openblas"))]
#[link(name = "openblas")]
unsafe extern "C" {}

#[cfg(all(target_os = "linux", feature = "blis"))]
#[link(name = "blis")]
unsafe extern "C" {}

#[cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "openblas"),
    all(target_os = "linux", feature = "blis")
))]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        transpose_a: i32,
        transpose_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        leading_a: i32,
        b: *const f32,
        leading_b: i32,
        beta: f32,
        c: *mut f32,
        leading_c: i32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn sgemm(
    transpose_a: Transpose,
    transpose_b: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    let a_elements = match transpose_a {
        Transpose::No => m * k,
        Transpose::Yes => k * m,
    };
    let b_elements = match transpose_b {
        Transpose::No => k * n,
        Transpose::Yes => n * k,
    };
    assert_eq!(a.len(), a_elements);
    assert_eq!(b.len(), b_elements);
    assert_eq!(c.len(), m * n);

    #[cfg(any(
        target_os = "macos",
        all(target_os = "linux", feature = "openblas"),
        all(target_os = "linux", feature = "blis")
    ))]
    unsafe {
        const ROW_MAJOR: i32 = 101;
        const NO_TRANSPOSE: i32 = 111;
        const TRANSPOSE: i32 = 112;
        let ta = match transpose_a {
            Transpose::No => NO_TRANSPOSE,
            Transpose::Yes => TRANSPOSE,
        };
        let tb = match transpose_b {
            Transpose::No => NO_TRANSPOSE,
            Transpose::Yes => TRANSPOSE,
        };
        let leading_a = match transpose_a {
            Transpose::No => k,
            Transpose::Yes => m,
        };
        let leading_b = match transpose_b {
            Transpose::No => n,
            Transpose::Yes => k,
        };
        cblas_sgemm(
            ROW_MAJOR,
            ta,
            tb,
            m.try_into().unwrap(),
            n.try_into().unwrap(),
            k.try_into().unwrap(),
            alpha,
            a.as_ptr(),
            leading_a.try_into().unwrap(),
            b.as_ptr(),
            leading_b.try_into().unwrap(),
            beta,
            c.as_mut_ptr(),
            n.try_into().unwrap(),
        );
        return;
    }

    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "openblas"),
        all(target_os = "linux", feature = "blis")
    )))]
    for row in 0..m {
        for column in 0..n {
            let mut sum = 0.0f32;
            for inner in 0..k {
                let av = match transpose_a {
                    Transpose::No => a[row * k + inner],
                    Transpose::Yes => a[inner * m + row],
                };
                let bv = match transpose_b {
                    Transpose::No => b[inner * n + column],
                    Transpose::Yes => b[column * k + inner],
                };
                sum += av * bv;
            }
            c[row * n + column] = alpha * sum + beta * c[row * n + column];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgemm_transpose_combinations_match_hand_products() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut nn = [0.0; 4];
        sgemm(
            Transpose::No,
            Transpose::No,
            2,
            2,
            3,
            1.0,
            &a,
            &b,
            0.0,
            &mut nn,
        );
        assert_eq!(nn, [58.0, 64.0, 139.0, 154.0]);

        let mut nt = [0.0; 4];
        sgemm(
            Transpose::No,
            Transpose::Yes,
            2,
            2,
            3,
            1.0,
            &a,
            &b,
            0.0,
            &mut nt,
        );
        assert_eq!(nt, [50.0, 68.0, 122.0, 167.0]);

        let left = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        let mut tn = [1.0; 4];
        sgemm(
            Transpose::Yes,
            Transpose::No,
            2,
            2,
            3,
            1.0,
            &left,
            &b,
            2.0,
            &mut tn,
        );
        assert_eq!(tn, [60.0, 66.0, 141.0, 156.0]);
    }

    #[test]
    fn head_panel_reformats_without_changing_logical_values() {
        let rows = TokenMatrix::from_fn(3, 4, |token, feature| {
            [
                [0.0, 1.0, 10.0, 11.0],
                [2.0, 3.0, 12.0, 13.0],
                [4.0, 5.0, 14.0, 15.0],
            ][token][feature]
        });
        let panel = HeadPanel::from_token_matrix(&rows, 2, 2);
        assert_eq!(panel.head(0), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(panel.head(1), &[10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
        let mut round_trip = TokenMatrix::zeros(3, 4);
        panel.write_token_matrix(&mut round_trip);
        assert!(round_trip.rows().zip(rows.rows()).all(|(a, b)| a == b));
    }

    #[test]
    fn feature_panel_preserves_exact_rows_and_zeroes_physical_edge() {
        let rows = TokenMatrix::from_fn(3, 2, |token, feature| {
            [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]][token][feature]
        });
        let panel = FeaturePanel::from_token_matrix(&rows);
        assert_eq!(panel.logical_tokens(), 3);
        assert_eq!(panel.physical_tokens(), 16);
        let feature = panel.read().feature(0);
        assert_eq!(&feature.block(0)[..3], &[1.0, 2.0, 3.0]);
        assert!(feature.block(0)[3..].iter().all(|value| *value == 0.0));
        assert!(panel
            .into_token_matrix()
            .rows()
            .zip(rows.rows())
            .all(|(a, b)| a == b));
    }

    #[test]
    fn feature_panel_places_each_feature_inside_each_token_block() {
        let rows = TokenMatrix::from_fn(19, 3, |token, feature| (100 * feature + token) as f32);
        let panel = FeaturePanel::from_token_matrix(&rows);
        assert_eq!(panel.token_blocks(), 2);
        assert_eq!(
            panel.read().feature(1).block(0),
            &(100..116).map(|value| value as f32).collect::<Vec<_>>()
        );
        assert_eq!(
            &panel.read().feature(1).block(1)[..3],
            &[116.0, 117.0, 118.0]
        );
        assert!(panel.read().feature(1).block(1)[3..]
            .iter()
            .all(|&value| value == 0.0));
        assert_eq!(
            &panel.read().feature(1).span()[..19],
            &(100..119).map(|value| value as f32).collect::<Vec<_>>()
        );
        assert!(panel.read().feature(1).span()[19..]
            .iter()
            .all(|&value| value == 0.0));
        assert!(panel
            .into_token_matrix()
            .rows()
            .zip(rows.rows())
            .all(|(a, b)| a == b));
    }

    #[test]
    fn panel_axpy_and_dot_match_scalar_values() {
        let left: Vec<f32> = (0..16).map(|x| x as f32 - 3.0).collect();
        let right: Vec<f32> = (0..16).map(|x| 0.25 * x as f32).collect();
        let expected_dot: f32 = left.iter().zip(&right).map(|(a, b)| a * b).sum();
        assert!((panel_dot(&left, &right) - expected_dot).abs() < 1.0e-4);
        let mut output = right.clone();
        panel_axpy(0.5, &left, &mut output);
        for ((actual, original), addend) in output.iter().zip(&right).zip(&left) {
            assert!((*actual - (*original + 0.5 * *addend)).abs() < 1.0e-6);
        }
    }

    #[test]
    fn fused_panel_kernels_match_scalar_on_padded_and_prime_lengths() {
        for len in [0, 1, 7, 8, 15, 16, 29, 31, 32, 43, 53, 1024] {
            let inputs: [Vec<f32>; 8] = std::array::from_fn(|edge| {
                (0..len)
                    .map(|index| ((index * 17 + edge * 29 + 3) % 101) as f32 * 0.013 - 0.4)
                    .collect()
            });
            let scales: [f32; 8] = std::array::from_fn(|edge| (edge as f32 - 2.5) * 0.03125);
            let initial: Vec<f32> = (0..len)
                .map(|index| ((index * 11 + 5) % 67) as f32 * 0.007)
                .collect();

            let mut expected4 = initial.clone();
            for edge in 0..4 {
                panel_axpy(scales[edge], &inputs[edge], &mut expected4);
            }
            let mut actual4 = initial.clone();
            panel_axpy4(
                scales[..4].try_into().unwrap(),
                std::array::from_fn(|edge| inputs[edge].as_slice()),
                &mut actual4,
            );
            for (actual, expected) in actual4.iter().zip(&expected4) {
                assert!((actual - expected).abs() <= 2.0e-6 * (1.0 + expected.abs()));
            }

            let mut expected8 = initial.clone();
            for edge in 0..8 {
                panel_axpy(scales[edge], &inputs[edge], &mut expected8);
            }
            let mut actual8 = initial.clone();
            panel_axpy8(
                scales,
                std::array::from_fn(|edge| inputs[edge].as_slice()),
                &mut actual8,
            );
            for (actual, expected) in actual8.iter().zip(&expected8) {
                assert!((actual - expected).abs() <= 4.0e-6 * (1.0 + expected.abs()));
            }

            let shared = &inputs[0];
            let rhs = &inputs[1];
            let mut expected_output = initial.clone();
            let expected_dot = panel_dot(shared, rhs);
            panel_axpy(scales[0], shared, &mut expected_output);
            let mut actual_output = initial;
            let actual_dot = panel_dot_axpy(scales[0], shared, rhs, &mut actual_output);
            assert!(
                (actual_dot - expected_dot).abs() <= 2.0e-4 * (1.0 + expected_dot.abs()),
                "len={len} actual={actual_dot} expected={expected_dot}"
            );
            for (actual, expected) in actual_output.iter().zip(&expected_output) {
                assert!((actual - expected).abs() <= 1.0e-6 * (1.0 + expected.abs()));
            }
        }
    }
}
