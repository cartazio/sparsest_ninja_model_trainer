//! Narrow dense-kernel boundary for attention panels.
//!
//! Apple builds use Accelerate directly, without adding a crate dependency.
//! Other targets retain a scalar oracle for tests and portability.

use numerical_layout::{Dense, Layout, PaddedDense};
use std::ops::{Index, IndexMut};

/// Flat token-major model storage with logical XYZ axes `[feature, token]`.
/// Features are unit-stride and the distance between token rows is exactly
/// `features`; unlike `Vec<Vec<f32>>`, both facts are representation laws.
#[derive(Clone)]
pub struct TokenMatrix {
    layout: Dense<2>,
    data: Vec<f32>,
}

impl TokenMatrix {
    pub fn zeros(tokens: usize, features: usize) -> Self {
        let layout = Dense::row([features, tokens]);
        Self { data: vec![0.0; layout.len()], layout }
    }

    pub fn from_fn(
        tokens: usize,
        features: usize,
        mut value: impl FnMut(usize, usize) -> f32,
    ) -> Self {
        let mut matrix = Self::zeros(tokens, features);
        for token in 0..tokens {
            for feature in 0..features {
                matrix[token][feature] = value(token, feature);
            }
        }
        matrix
    }

    pub fn tokens(&self) -> usize { self.layout.logical_shape()[1] }
    pub fn features(&self) -> usize { self.layout.logical_shape()[0] }

    pub fn row(&self, token: usize) -> &[f32] {
        assert!(token < self.tokens(), "token-matrix row out of bounds");
        if self.features() == 0 {
            return &self.data[0..0];
        }
        let start = self.layout.to_address([0, token])
            .expect("valid token-matrix row");
        &self.data[start..start + self.features()]
    }

    pub fn row_mut(&mut self, token: usize) -> &mut [f32] {
        assert!(token < self.tokens(), "token-matrix row out of bounds");
        if self.features() == 0 {
            return &mut self.data[0..0];
        }
        let start = self.layout.to_address([0, token])
            .expect("valid token-matrix row");
        let features = self.features();
        &mut self.data[start..start + features]
    }

    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[f32]> {
        self.data.chunks_exact(self.features())
    }

    pub fn rows_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [f32]> {
        let features = self.features();
        self.data.chunks_exact_mut(features)
    }
}

impl Index<usize> for TokenMatrix {
    type Output = [f32];
    fn index(&self, token: usize) -> &Self::Output { self.row(token) }
}

impl IndexMut<usize> for TokenMatrix {
    fn index_mut(&mut self, token: usize) -> &mut Self::Output { self.row_mut(token) }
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

/// Feature-major storage for a batch of token rows. The physical token axis is
/// rounded to a whole 16-lane kernel panel; `logical_tokens` remains exact and
/// padding is a property of this representation, not of the model shape.
pub struct FeaturePanel {
    layout: PaddedDense<2>,
    data: Vec<f32>,
}

/// Copyable read capability. Copying this view is the explicit fan-out/split
/// operation; all copies alias the same immutable panel.
#[derive(Clone, Copy)]
pub struct PanelRead<'a> {
    panel: &'a FeaturePanel,
}

/// Unique additive write capability. This is the explicit fan-in/join object:
/// branches may reborrow it sequentially, but cannot duplicate it or overwrite
/// the accumulated value through this interface.
pub struct PanelSum<'a> {
    panel: &'a mut FeaturePanel,
}

impl FeaturePanel {
    pub const TOKEN_BLOCK: usize = 16;

    pub fn zeros(features: usize, logical_tokens: usize) -> Self {
        let physical_tokens = logical_tokens.div_ceil(Self::TOKEN_BLOCK) * Self::TOKEN_BLOCK;
        let layout = PaddedDense::row(
            [logical_tokens, features],
            [physical_tokens, features],
        )
        .expect("rounded feature-panel allocation covers its logical shape");
        Self {
            data: vec![0.0; layout.allocation_len()],
            layout,
        }
    }

    pub fn from_token_matrix(rows: &TokenMatrix) -> Self {
        let features = rows.features();
        let mut panel = Self::zeros(features, rows.tokens());
        for (token, row) in rows.rows().enumerate() {
            for (feature, &value) in row.iter().enumerate() {
                let address = panel.layout.to_address([token, feature])
                    .expect("valid feature-panel coordinate");
                panel.data[address] = value;
            }
        }
        panel
    }

    fn feature(&self, feature: usize) -> &[f32] {
        let start = self.layout.to_address([0, feature])
            .expect("valid feature-panel coordinate");
        &self.data[start..start + self.physical_tokens()]
    }

    fn feature_mut(&mut self, feature: usize) -> &mut [f32] {
        let start = self.layout.to_address([0, feature])
            .expect("valid feature-panel coordinate");
        let physical_tokens = self.physical_tokens();
        &mut self.data[start..start + physical_tokens]
    }

    pub fn logical_tokens(&self) -> usize { self.layout.logical_shape()[0] }
    pub fn physical_tokens(&self) -> usize { self.layout.allocation_shape()[0] }
    pub fn features(&self) -> usize { self.layout.logical_shape()[1] }

    pub fn read(&self) -> PanelRead<'_> { PanelRead { panel: self } }

    pub fn sum(&mut self) -> PanelSum<'_> { PanelSum { panel: self } }

    pub fn into_token_matrix(self) -> TokenMatrix {
        let [logical_tokens, features] = self.layout.logical_shape();
        let mut rows = TokenMatrix::zeros(logical_tokens, features);
        for (token, row) in rows.rows_mut().enumerate() {
            for (feature, value) in row.iter_mut().enumerate() {
                let address = self.layout.to_address([token, feature])
                    .expect("valid feature-panel coordinate");
                *value = self.data[address];
            }
        }
        rows
    }
}

impl<'a> PanelRead<'a> {
    pub fn feature(self, feature: usize) -> &'a [f32] {
        self.panel.feature(feature)
    }

    pub fn logical_tokens(self) -> usize { self.panel.logical_tokens() }
    pub fn physical_tokens(self) -> usize { self.panel.physical_tokens() }
    pub fn features(self) -> usize { self.panel.features() }
}

impl<'a> PanelSum<'a> {
    pub fn reborrow(&mut self) -> PanelSum<'_> {
        PanelSum { panel: self.panel }
    }

    pub fn logical_tokens(&self) -> usize { self.panel.logical_tokens() }
    pub fn physical_tokens(&self) -> usize { self.panel.physical_tokens() }
    pub fn features(&self) -> usize { self.panel.features() }

    pub fn add_scaled(&mut self, feature: usize, scale: f32, source: &[f32]) {
        panel_axpy(scale, source, self.panel.feature_mut(feature));
    }
}

#[inline]
pub fn panel_axpy(scale: f32, input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len());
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

#[inline]
pub fn panel_dot(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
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
    left.iter().zip(right).map(|(left, right)| left * right).sum()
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
    cfg!(target_os = "macos")
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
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

    #[cfg(target_os = "macos")]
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

    #[cfg(not(target_os = "macos"))]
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
        sgemm(Transpose::No, Transpose::No, 2, 2, 3, 1.0, &a, &b, 0.0, &mut nn);
        assert_eq!(nn, [58.0, 64.0, 139.0, 154.0]);

        let mut nt = [0.0; 4];
        sgemm(Transpose::No, Transpose::Yes, 2, 2, 3, 1.0, &a, &b, 0.0, &mut nt);
        assert_eq!(nt, [50.0, 68.0, 122.0, 167.0]);

        let left = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        let mut tn = [1.0; 4];
        sgemm(Transpose::Yes, Transpose::No, 2, 2, 3, 1.0, &left, &b, 2.0, &mut tn);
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
        assert_eq!(&panel.read().feature(0)[..3], &[1.0, 2.0, 3.0]);
        assert!(panel.read().feature(0)[3..].iter().all(|value| *value == 0.0));
        assert!(panel.into_token_matrix().rows().zip(rows.rows()).all(|(a, b)| a == b));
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
}
