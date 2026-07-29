//! Narrow dense-kernel boundary for attention panels.
//!
//! Apple builds use Accelerate directly. Linux builds may select OpenBLAS or
//! BLIS through the corresponding Cargo feature.
//! Other targets retain a scalar oracle for tests and portability.

#[cfg(all(feature = "openblas", feature = "blis"))]
compile_error!("select at most one system BLAS feature: `openblas` or `blis`");

use numerical_layout::{Dense, Layout, PaddedDense};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::{Index, IndexMut};
use std::ptr::NonNull;
use std::rc::Rc;

pub struct FloatWorkspace {
    plans: RefCell<HashMap<u64, AllocationPlan>>,
    session: RefCell<WorkspaceSession>,
}

struct AllocationPlan {
    storage: Box<[f32]>,
    allocations: Vec<PlannedAllocation>,
    events: Vec<AllocationEvent>,
    peak_live: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlannedAllocation {
    offset: usize,
    len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocationEvent {
    Allocate { id: usize, len: usize },
    Free { id: usize },
}

enum WorkspaceSession {
    Idle,
    Recording {
        key: u64,
        next_id: usize,
        events: Vec<AllocationEvent>,
        live_elements: usize,
        peak_live: usize,
        live_handles: usize,
    },
    Replaying {
        key: u64,
        next_id: usize,
        event_cursor: usize,
        live_handles: usize,
    },
}

impl FloatWorkspace {
    pub fn new() -> Rc<Self> {
        Rc::new(Self {
            plans: RefCell::new(HashMap::new()),
            session: RefCell::new(WorkspaceSession::Idle),
        })
    }

    pub fn begin(&self, key: u64) {
        let mut session = self.session.borrow_mut();
        assert!(
            matches!(*session, WorkspaceSession::Idle),
            "tensor workspace sessions cannot nest"
        );
        let replay = self.plans.borrow().contains_key(&key);
        *session = if replay {
            WorkspaceSession::Replaying {
                key,
                next_id: 0,
                event_cursor: 0,
                live_handles: 0,
            }
        } else {
            WorkspaceSession::Recording {
                key,
                next_id: 0,
                events: Vec::new(),
                live_elements: 0,
                peak_live: 0,
                live_handles: 0,
            }
        };
    }

    pub fn finish(&self) {
        let session = std::mem::replace(&mut *self.session.borrow_mut(), WorkspaceSession::Idle);
        match session {
            WorkspaceSession::Idle => panic!("tensor workspace finish without begin"),
            WorkspaceSession::Recording {
                key,
                next_id,
                events,
                live_elements,
                peak_live,
                live_handles,
            } => {
                assert_eq!(
                    live_handles, 0,
                    "recorded tensor buffers escaped their request"
                );
                assert_eq!(
                    live_elements, 0,
                    "recorded tensor bytes escaped their request"
                );
                let plan = plan_allocations(next_id, events, peak_live);
                self.plans.borrow_mut().insert(key, plan);
            }
            WorkspaceSession::Replaying {
                key,
                next_id,
                event_cursor,
                live_handles,
            } => {
                assert_eq!(
                    live_handles, 0,
                    "replayed tensor buffers escaped their request"
                );
                let plans = self.plans.borrow();
                let plan = &plans[&key];
                assert_eq!(
                    next_id,
                    plan.allocations.len(),
                    "tensor replay performed fewer allocations than its trace"
                );
                assert_eq!(
                    event_cursor,
                    plan.events.len(),
                    "tensor replay ended before its recorded releases"
                );
            }
        }
    }

    pub fn planned_elements(&self, key: u64) -> Option<usize> {
        self.plans.borrow().get(&key).map(|plan| plan.storage.len())
    }

    pub fn peak_live_elements(&self, key: u64) -> Option<usize> {
        self.plans.borrow().get(&key).map(|plan| plan.peak_live)
    }

    fn allocate(self: &Rc<Self>, len: usize, clear: bool) -> FloatBuffer {
        let mut session = self.session.borrow_mut();
        match &mut *session {
            WorkspaceSession::Idle => panic!("tensor allocation outside a workspace session"),
            WorkspaceSession::Recording {
                next_id,
                events,
                live_elements,
                peak_live,
                live_handles,
                ..
            } => {
                let id = *next_id;
                *next_id += 1;
                events.push(AllocationEvent::Allocate { id, len });
                *live_elements = live_elements
                    .checked_add(len)
                    .expect("tensor workspace live-byte overflow");
                *peak_live = (*peak_live).max(*live_elements);
                *live_handles += 1;
                FloatBuffer::Owned {
                    data: vec![0.0; len],
                    lease: Some(WorkspaceLease {
                        workspace: Rc::clone(self),
                        id,
                        len,
                    }),
                }
            }
            WorkspaceSession::Replaying {
                key,
                next_id,
                event_cursor,
                live_handles,
            } => {
                let id = *next_id;
                *next_id += 1;
                let mut plans = self.plans.borrow_mut();
                let plan = plans.get_mut(key).expect("replay plan exists");
                assert_eq!(
                    plan.events.get(*event_cursor),
                    Some(&AllocationEvent::Allocate { id, len }),
                    "tensor replay allocation order or size changed"
                );
                *event_cursor += 1;
                let allocation = plan
                    .allocations
                    .get(id)
                    .unwrap_or_else(|| panic!("tensor replay performed extra allocation {id}"));
                *live_handles += 1;
                let pointer = unsafe { plan.storage.as_mut_ptr().add(allocation.offset) };
                if clear {
                    unsafe {
                        pointer.write_bytes(0, len);
                    }
                }
                FloatBuffer::Arena(ArenaBuffer {
                    lease: WorkspaceLease {
                        workspace: Rc::clone(self),
                        id,
                        len,
                    },
                    pointer: NonNull::new(pointer).expect("workspace slab is non-null"),
                    len,
                })
            }
        }
    }

    fn release(&self, id: usize, len: usize) {
        match &mut *self.session.borrow_mut() {
            WorkspaceSession::Recording {
                events,
                live_elements,
                live_handles,
                ..
            } => {
                events.push(AllocationEvent::Free { id });
                *live_elements = live_elements
                    .checked_sub(len)
                    .expect("tensor workspace live-byte underflow");
                *live_handles = live_handles
                    .checked_sub(1)
                    .expect("tensor workspace live-handle underflow");
            }
            WorkspaceSession::Replaying {
                key,
                event_cursor,
                live_handles,
                ..
            } => {
                let plans = self.plans.borrow();
                assert_eq!(
                    plans[key].events.get(*event_cursor),
                    Some(&AllocationEvent::Free { id }),
                    "tensor replay release order changed"
                );
                *event_cursor += 1;
                *live_handles = live_handles
                    .checked_sub(1)
                    .expect("tensor workspace live-handle underflow");
            }
            WorkspaceSession::Idle => panic!("tensor buffer outlived its workspace request"),
        }
    }
}

fn plan_allocations(
    count: usize,
    events: Vec<AllocationEvent>,
    peak_live: usize,
) -> AllocationPlan {
    let mut allocations = vec![PlannedAllocation { offset: 0, len: 0 }; count];
    let mut cursor = 0usize;
    for event in events.iter().copied() {
        match event {
            AllocationEvent::Allocate { id, len } => {
                allocations[id] = PlannedAllocation {
                    offset: cursor,
                    len,
                };
                cursor = cursor
                    .checked_add(len)
                    .expect("tensor workspace bump capacity overflow");
            }
            AllocationEvent::Free { .. } => {}
        }
    }
    assert!(
        cursor >= peak_live,
        "bump capacity cannot be below peak live elements"
    );
    AllocationPlan {
        storage: vec![0.0; cursor].into_boxed_slice(),
        allocations,
        events,
        peak_live,
    }
}

pub(crate) struct WorkspaceLease {
    workspace: Rc<FloatWorkspace>,
    id: usize,
    len: usize,
}
impl Drop for WorkspaceLease {
    fn drop(&mut self) {
        self.workspace.release(self.id, self.len);
    }
}

pub(crate) struct ArenaBuffer {
    lease: WorkspaceLease,
    pointer: NonNull<f32>,
    len: usize,
}

impl ArenaBuffer {
    fn as_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.pointer.as_ptr(), self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.pointer.as_ptr(), self.len) }
    }
}

pub(crate) enum FloatBuffer {
    Owned {
        data: Vec<f32>,
        lease: Option<WorkspaceLease>,
    },
    Arena(ArenaBuffer),
}

impl FloatBuffer {
    pub(crate) fn zeros(len: usize) -> Self {
        Self::Owned {
            data: vec![0.0; len],
            lease: None,
        }
    }
    pub(crate) fn zeros_in(workspace: &Rc<FloatWorkspace>, len: usize) -> Self {
        workspace.allocate(len, true)
    }
    pub(crate) fn overwrite_in(workspace: &Rc<FloatWorkspace>, len: usize) -> Self {
        workspace.allocate(len, false)
    }

    pub(crate) fn as_slice(&self) -> &[f32] {
        match self {
            Self::Owned { data, .. } => data,
            Self::Arena(data) => data.as_slice(),
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [f32] {
        match self {
            Self::Owned { data, .. } => data,
            Self::Arena(data) => data.as_mut_slice(),
        }
    }

    fn workspace(&self) -> Option<&Rc<FloatWorkspace>> {
        match self {
            Self::Owned { lease, .. } => lease.as_ref().map(|lease| &lease.workspace),
            Self::Arena(data) => Some(&data.lease.workspace),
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
        let mut clone = if let Some(workspace) = self.data.workspace() {
            Self::overwrite_in(workspace, self.tokens(), self.features())
        } else {
            Self::zeros(self.tokens(), self.features())
        };
        clone
            .data
            .as_mut_slice()
            .copy_from_slice(self.data.as_slice());
        clone
    }
}

impl TokenMatrix {
    pub fn zeros(tokens: usize, features: usize) -> Self {
        let layout = Dense::row([features, tokens]);
        Self {
            data: FloatBuffer::zeros(layout.len()),
            layout,
        }
    }

    pub fn zeros_in(workspace: &Rc<FloatWorkspace>, tokens: usize, features: usize) -> Self {
        let layout = Dense::row([features, tokens]);
        Self {
            data: FloatBuffer::zeros_in(workspace, layout.len()),
            layout,
        }
    }

    pub(crate) fn overwrite_in(
        workspace: &Rc<FloatWorkspace>,
        tokens: usize,
        features: usize,
    ) -> Self {
        let layout = Dense::row([features, tokens]);
        Self {
            data: FloatBuffer::overwrite_in(workspace, layout.len()),
            layout,
        }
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

    pub fn from_fn_in(
        workspace: &Rc<FloatWorkspace>,
        tokens: usize,
        features: usize,
        mut value: impl FnMut(usize, usize) -> f32,
    ) -> Self {
        let mut matrix = Self::overwrite_in(workspace, tokens, features);
        for token in 0..tokens {
            for feature in 0..features {
                matrix[token][feature] = value(token, feature);
            }
        }
        matrix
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

/// Feature-major storage for a batch of token rows. The physical token axis is
/// rounded to a whole 16-lane kernel panel; `logical_tokens` remains exact and
/// padding is a property of this representation, not of the model shape.
pub struct FeaturePanel {
    layout: PaddedDense<2>,
    data: FloatBuffer,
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
        let layout = PaddedDense::row([logical_tokens, features], [physical_tokens, features])
            .expect("rounded feature-panel allocation covers its logical shape");
        Self {
            data: FloatBuffer::zeros(layout.allocation_len()),
            layout,
        }
    }

    pub fn zeros_in(
        workspace: &Rc<FloatWorkspace>,
        features: usize,
        logical_tokens: usize,
    ) -> Self {
        let physical_tokens = logical_tokens.div_ceil(Self::TOKEN_BLOCK) * Self::TOKEN_BLOCK;
        let layout = PaddedDense::row([logical_tokens, features], [physical_tokens, features])
            .expect("rounded feature-panel allocation covers its logical shape");
        Self {
            data: FloatBuffer::zeros_in(workspace, layout.allocation_len()),
            layout,
        }
    }

    pub fn from_token_matrix(rows: &TokenMatrix) -> Self {
        let features = rows.features();
        let mut panel = Self::zeros(features, rows.tokens());
        for (token, row) in rows.rows().enumerate() {
            for (feature, &value) in row.iter().enumerate() {
                let address = panel
                    .layout
                    .to_address([token, feature])
                    .expect("valid feature-panel coordinate");
                panel.data.as_mut_slice()[address] = value;
            }
        }
        panel
    }

    pub fn from_token_matrix_in(workspace: &Rc<FloatWorkspace>, rows: &TokenMatrix) -> Self {
        let physical_tokens = rows.tokens().div_ceil(Self::TOKEN_BLOCK) * Self::TOKEN_BLOCK;
        let layout = PaddedDense::row(
            [rows.tokens(), rows.features()],
            [physical_tokens, rows.features()],
        )
        .expect("rounded feature-panel allocation covers its logical shape");
        let mut panel = Self {
            data: FloatBuffer::overwrite_in(workspace, layout.allocation_len()),
            layout,
        };
        for (token, row) in rows.rows().enumerate() {
            for (feature, &value) in row.iter().enumerate() {
                let address = panel
                    .layout
                    .to_address([token, feature])
                    .expect("valid feature-panel coordinate");
                panel.data.as_mut_slice()[address] = value;
            }
        }
        for feature in 0..panel.features() {
            panel.feature_mut(feature)[rows.tokens()..].fill(0.0);
        }
        panel
    }

    fn feature(&self, feature: usize) -> &[f32] {
        let start = self
            .layout
            .to_address([0, feature])
            .expect("valid feature-panel coordinate");
        &self.data.as_slice()[start..start + self.physical_tokens()]
    }

    fn feature_mut(&mut self, feature: usize) -> &mut [f32] {
        let start = self
            .layout
            .to_address([0, feature])
            .expect("valid feature-panel coordinate");
        let physical_tokens = self.physical_tokens();
        &mut self.data.as_mut_slice()[start..start + physical_tokens]
    }

    pub fn logical_tokens(&self) -> usize {
        self.layout.logical_shape()[0]
    }
    pub fn physical_tokens(&self) -> usize {
        self.layout.allocation_shape()[0]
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
        let mut rows = TokenMatrix::zeros(logical_tokens, features);
        for (token, row) in rows.rows_mut().enumerate() {
            for (feature, value) in row.iter_mut().enumerate() {
                let address = self
                    .layout
                    .to_address([token, feature])
                    .expect("valid feature-panel coordinate");
                *value = self.data.as_slice()[address];
            }
        }
        rows
    }

    pub fn into_token_matrix_in(self, workspace: &Rc<FloatWorkspace>) -> TokenMatrix {
        let [logical_tokens, features] = self.layout.logical_shape();
        let mut rows = TokenMatrix::overwrite_in(workspace, logical_tokens, features);
        for (token, row) in rows.rows_mut().enumerate() {
            for (feature, value) in row.iter_mut().enumerate() {
                let address = self
                    .layout
                    .to_address([token, feature])
                    .expect("valid feature-panel coordinate");
                *value = self.data.as_slice()[address];
            }
        }
        rows
    }
}

impl<'a> PanelRead<'a> {
    pub fn feature(self, feature: usize) -> &'a [f32] {
        self.panel.feature(feature)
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

    pub(crate) fn feature_mut(&mut self, feature: usize) -> &mut [f32] {
        self.panel.feature_mut(feature)
    }

    pub fn add_scaled(&mut self, feature: usize, scale: f32, source: &[f32]) {
        panel_axpy(scale, source, self.panel.feature_mut(feature));
    }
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
    fn workspace_replays_peak_live_plan_without_aliasing() {
        let workspace = FloatWorkspace::new();
        workspace.begin(41);
        let first = FloatBuffer::zeros_in(&workspace, 3);
        let second = FloatBuffer::zeros_in(&workspace, 7);
        assert!(matches!(first, FloatBuffer::Owned { .. }));
        assert!(matches!(second, FloatBuffer::Owned { .. }));
        drop((first, second));
        workspace.finish();
        assert_eq!(workspace.planned_elements(41), Some(10));
        assert_eq!(workspace.peak_live_elements(41), Some(10));

        workspace.begin(41);
        let mut three = FloatBuffer::zeros_in(&workspace, 3);
        let mut seven = FloatBuffer::zeros_in(&workspace, 7);
        assert!(matches!(seven, FloatBuffer::Arena(_)));
        seven.as_mut_slice().fill(7.0);
        three.as_mut_slice().fill(3.0);
        assert_eq!(seven.as_slice(), &[7.0; 7]);
        assert_eq!(three.as_slice(), &[3.0; 3]);
        drop((three, seven));
        workspace.finish();
    }

    #[test]
    fn workspace_bump_capacity_is_the_sum_of_requests() {
        let workspace = FloatWorkspace::new();
        workspace.begin(73);
        drop(FloatBuffer::zeros_in(&workspace, 11));
        drop(FloatBuffer::zeros_in(&workspace, 11));
        workspace.finish();
        assert_eq!(workspace.peak_live_elements(73), Some(11));
        assert_eq!(workspace.planned_elements(73), Some(22));

        workspace.begin(73);
        drop(FloatBuffer::zeros_in(&workspace, 11));
        drop(FloatBuffer::zeros_in(&workspace, 11));
        workspace.finish();
    }

    #[test]
    #[should_panic(expected = "allocation order or size changed")]
    fn workspace_rejects_a_replay_whose_request_shape_changed() {
        let workspace = FloatWorkspace::new();
        workspace.begin(9);
        drop(FloatBuffer::zeros_in(&workspace, 4));
        workspace.finish();
        workspace.begin(9);
        drop(FloatBuffer::zeros_in(&workspace, 5));
    }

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
        assert_eq!(&panel.read().feature(0)[..3], &[1.0, 2.0, 3.0]);
        assert!(panel.read().feature(0)[3..]
            .iter()
            .all(|value| *value == 0.0));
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
}
