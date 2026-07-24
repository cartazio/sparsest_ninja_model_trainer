use numerical_layout::{
    AllocateLayout, AllocatedFormat, Array, Dense, DenseOrder, Layout, Nest, Padded, StaticPaged,
    StaticPagedAddress, Tiled,
};

pub type InnerPanelTiles = Nest<Dense<2>, Tiled<Dense<2>, 2>, 2>;
pub type PanelTiles = Nest<Dense<2>, Tiled<InnerPanelTiles, 2>, 2>;
pub type PanelPage = Padded<PanelTiles, 2>;
pub type StaticPanels = StaticPaged<PanelPage, 2>;
pub type PanelFormat = AllocatedFormat<StaticPanels, f32, 2>;
pub type StaticPanelArray = Array<PanelFormat>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperandLayout {
    pub middle_tile: [usize; 2],
    pub middle_order: DenseOrder,
    pub inner_tile: [usize; 2],
    pub inner_order: DenseOrder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileLevel {
    Middle,
    Inner,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperandLayoutError {
    pub level: TileLevel,
    pub axis: usize,
    pub extent: usize,
}

impl OperandLayout {
    pub fn new(
        middle_tile: [usize; 2],
        middle_order: DenseOrder,
        inner_tile: [usize; 2],
        inner_order: DenseOrder,
    ) -> Self {
        Self::try_new(middle_tile, middle_order, inner_tile, inner_order).unwrap_or_else(|error| {
            panic!(
                "{:?} Q/K/V tile extent at axis {} must be at least 2, got {}",
                error.level, error.axis, error.extent
            )
        })
    }

    pub fn try_new(
        middle_tile: [usize; 2],
        middle_order: DenseOrder,
        inner_tile: [usize; 2],
        inner_order: DenseOrder,
    ) -> Result<Self, OperandLayoutError> {
        for (level, tile) in [
            (TileLevel::Middle, middle_tile),
            (TileLevel::Inner, inner_tile),
        ] {
            for (axis, extent) in tile.into_iter().enumerate() {
                if extent < 2 {
                    return Err(OperandLayoutError {
                        level,
                        axis,
                        extent,
                    });
                }
            }
        }
        Ok(Self {
            middle_tile,
            middle_order,
            inner_tile,
            inner_order,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QkvLayoutConfig {
    pub page_tokens: usize,
    pub outer_order: DenseOrder,
    pub q: OperandLayout,
    pub k: OperandLayout,
    pub v: OperandLayout,
}

impl QkvLayoutConfig {
    pub fn new(
        page_tokens: usize,
        outer_order: DenseOrder,
        q: OperandLayout,
        k: OperandLayout,
        v: OperandLayout,
    ) -> Self {
        assert!(page_tokens > 0);
        assert_eq!(
            outer_order,
            DenseOrder::Row,
            "[lane, token] context pages require token-axis outer paging orientation"
        );
        Self {
            page_tokens,
            outer_order,
            q,
            k,
            v,
        }
    }

    /// A conventional QK/PV panelization. All extents remain explicit in the
    /// returned configuration and callers may replace any operand layout.
    pub fn panelized(page_tokens: usize, lanes: usize) -> Self {
        assert!(page_tokens > 0 && lanes > 0);
        Self::new(
            page_tokens,
            DenseOrder::Row,
            OperandLayout::new([2, 2], DenseOrder::Row, [16, 6], DenseOrder::Column),
            OperandLayout::new([2, 2], DenseOrder::Row, [16, 16], DenseOrder::Column),
            OperandLayout::new([2, 2], DenseOrder::Row, [16, 16], DenseOrder::Row),
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CompiledLineRun {
    pub(crate) logical_start: usize,
    pub(crate) logical_len: usize,
    pub(crate) storage_first: usize,
    pub(crate) storage_stride: usize,
}

pub(crate) struct CompiledLine {
    len: usize,
    runs: Vec<CompiledLineRun>,
}

#[derive(Clone, Copy)]
pub(crate) enum LineRunValues<'a> {
    Contiguous(&'a [f32]),
    Strided {
        storage: &'a [f32],
        first: usize,
        stride: usize,
    },
}

impl LineRunValues<'_> {
    #[inline]
    pub(crate) fn get(self, step: usize) -> f32 {
        match self {
            Self::Contiguous(values) => values[step],
            Self::Strided {
                storage,
                first,
                stride,
            } => {
                // `compile_line` records storage coordinates from an affine
                // run already validated against this allocation.
                unsafe { *storage.get_unchecked(first + step * stride) }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct LineRunView<'a> {
    pub(crate) logical_start: usize,
    pub(crate) len: usize,
    pub(crate) values: LineRunValues<'a>,
}

impl<'a> LineRunView<'a> {
    pub(crate) fn contiguous(self) -> Option<&'a [f32]> {
        match self.values {
            LineRunValues::Contiguous(values) => Some(values),
            LineRunValues::Strided { .. } => None,
        }
    }
}

impl CompiledLine {
    fn contiguous_values_in<'a>(&'a self, storage: &'a [f32]) -> Option<&'a [f32]> {
        let only = self.runs.as_slice().first()?;
        (self.runs.len() == 1
            && only.logical_start == 0
            && only.logical_len == self.len
            && only.storage_stride == 1)
            .then(|| &storage[only.storage_first..only.storage_first + only.logical_len])
    }

    pub(crate) fn contiguous_values<'a>(&'a self, format: &'a PanelFormat) -> Option<&'a [f32]> {
        self.contiguous_values_in(format.storage().as_slice())
    }

    fn visit_values_in(
        &self,
        storage: &[f32],
        start: usize,
        end: usize,
        mut visit: impl FnMut(usize, f32),
    ) {
        assert!(start <= end && end <= self.len);
        for run in &self.runs {
            let run_end = run.logical_start + run.logical_len;
            let overlap_start = start.max(run.logical_start);
            let overlap_end = end.min(run_end);
            if overlap_start >= overlap_end {
                continue;
            }
            let first_step = overlap_start - run.logical_start;
            let count = overlap_end - overlap_start;
            if run.storage_stride == 1 {
                let values = &storage[run.storage_first..run.storage_first + run.logical_len];
                for (step, &value) in values[first_step..first_step + count].iter().enumerate() {
                    visit(overlap_start + step, value);
                }
            } else {
                for step in 0..count {
                    visit(
                        overlap_start + step,
                        storage[run.storage_first + (first_step + step) * run.storage_stride],
                    );
                }
            }
        }
    }

    pub(crate) fn visit_values(
        &self,
        format: &PanelFormat,
        start: usize,
        end: usize,
        visit: impl FnMut(usize, f32),
    ) {
        self.visit_values_in(format.storage().as_slice(), start, end, visit)
    }

    pub(crate) fn run_count(&self) -> usize {
        self.runs.len()
    }

    fn run_view_in<'a>(&'a self, storage: &'a [f32], run_index: usize) -> Option<LineRunView<'a>> {
        let run = self.runs.get(run_index)?;
        let values = if run.storage_stride == 1 {
            LineRunValues::Contiguous(
                &storage[run.storage_first..run.storage_first + run.logical_len],
            )
        } else {
            LineRunValues::Strided {
                storage,
                first: run.storage_first,
                stride: run.storage_stride,
            }
        };
        Some(LineRunView {
            logical_start: run.logical_start,
            len: run.logical_len,
            values,
        })
    }

    pub(crate) fn run_view<'a>(
        &'a self,
        format: &'a PanelFormat,
        run_index: usize,
    ) -> Option<LineRunView<'a>> {
        self.run_view_in(format.storage().as_slice(), run_index)
    }
}

struct HeadOperand {
    array: StaticPanelArray,
    pages: Vec<Vec<CompiledLine>>,
    tile_pages: Vec<CompiledTilePage>,
}

#[derive(Clone, Copy)]
struct CompiledTile {
    storage_first: usize,
    len: usize,
}

struct CompiledTilePage {
    grid: [usize; 2],
    shape: [usize; 2],
    tiles: Vec<CompiledTile>,
}

impl CompiledTilePage {
    fn tile(&self, coordinate: [usize; 2]) -> Option<CompiledTile> {
        (coordinate[0] < self.grid[0] && coordinate[1] < self.grid[1])
            .then(|| self.tiles[coordinate[0] * self.grid[1] + coordinate[1]])
    }
}

#[derive(Clone, Copy)]
pub(crate) struct OperandTileView<'a> {
    pub(crate) values: &'a [f32],
    pub(crate) shape: [usize; 2],
}

impl HeadOperand {
    fn tile(&self, page: usize, coordinate: [usize; 2]) -> Option<OperandTileView<'_>> {
        let page = self.tile_pages.get(page)?;
        let tile = page.tile(coordinate)?;
        Some(OperandTileView {
            values: self
                .array
                .format()
                .storage()
                .as_slice()
                .get(tile.storage_first..tile.storage_first + tile.len)?,
            shape: page.shape,
        })
    }
}

/// Rank-2 Q/K/V layouts, one independent static-paged allocation per head.
///
/// Every address coordinate is exactly `[lane, token]`; heads select an
/// allocation and never become a singleton or synthetic layout axis.
pub struct StaticPagedQkv<const COMPAT_PAGE_TOKENS: usize = 0> {
    tokens: usize,
    heads: usize,
    lanes: usize,
    config: QkvLayoutConfig,
    q: Vec<HeadOperand>,
    k: Vec<HeadOperand>,
    v: Vec<HeadOperand>,
}

fn page_layout(
    lanes: usize,
    logical_tokens: usize,
    page_tokens: usize,
    outer_order: DenseOrder,
    spec: OperandLayout,
) -> PanelPage {
    let tile_shape: [usize; 2] = std::array::from_fn(|axis| {
        spec.middle_tile[axis]
            .checked_mul(spec.inner_tile[axis])
            .expect("Q/K/V tile extent overflow")
    });
    let logical_capacity = [lanes, page_tokens];
    let outer_shape = std::array::from_fn(|axis| logical_capacity[axis].div_ceil(tile_shape[axis]));
    let outer = Dense::new(outer_shape, outer_order);
    let middle = Dense::new(spec.middle_tile, spec.middle_order);
    let inner = Dense::new(spec.inner_tile, spec.inner_order);
    let physical = Nest::new(outer, Tiled::new(Nest::new(middle, Tiled::new(inner))));
    Padded::new(physical, [lanes, logical_tokens]).expect("physical page covers logical Q/K/V")
}

fn paged_layout(
    tokens: usize,
    lanes: usize,
    config: QkvLayoutConfig,
    spec: OperandLayout,
) -> StaticPanels {
    let page_count = tokens.div_ceil(config.page_tokens);
    let pages = (0..page_count)
        .map(|page| {
            let first = page * config.page_tokens;
            page_layout(
                lanes,
                (tokens - first).min(config.page_tokens),
                config.page_tokens,
                config.outer_order,
                spec,
            )
        })
        .collect();
    StaticPaged::new(pages).expect("homogeneous padded Q/K/V pages")
}

fn compile_line(
    format: &PanelFormat,
    indices: impl IntoIterator<Item = [usize; 2]>,
) -> CompiledLine {
    let layout = format.layout();
    let addresses: Vec<_> = indices
        .into_iter()
        .map(|index| {
            layout
                .to_address(index)
                .expect("panel coordinate is inside its logical page")
        })
        .collect();
    let mut runs = Vec::new();
    let mut start = 0;
    while start < addresses.len() {
        let mut end = start + 1;
        let mut run = format
            .compile_affine(&addresses[start], 1)
            .expect("a manifest address has a one-element storage run");
        while end < addresses.len() {
            let candidate_end = end + 1;
            let Some(candidate) = format.compile_affine(&addresses[start], candidate_end - start)
            else {
                break;
            };
            let Some(view) = format.view(&candidate) else {
                break;
            };
            if view.addresses() != &addresses[start..candidate_end] {
                break;
            }
            run = candidate;
            end = candidate_end;
        }
        runs.push(CompiledLineRun {
            logical_start: start,
            logical_len: end - start,
            storage_first: run.storage_first(),
            storage_stride: run.storage_stride(),
        });
        start = end;
    }
    CompiledLine {
        len: addresses.len(),
        runs,
    }
}

fn allocate_operand(
    tokens: usize,
    heads: usize,
    lanes: usize,
    source: &[f32],
    config: QkvLayoutConfig,
    spec: OperandLayout,
    lines_are_rows: bool,
) -> Vec<HeadOperand> {
    let layout = paged_layout(tokens, lanes, config, spec);
    (0..heads)
        .map(|head| {
            let array = layout
                .allocate_flat_with(0.0, |address| {
                    let [lane, token] = layout.to_index(address);
                    source[(token * heads + head) * lanes + lane]
                })
                .expect("Q/K/V allocation extents were validated");
            let tile_pages = (0..tokens.div_ceil(config.page_tokens))
                .map(|page| {
                    let page_layout = &array.format().layout().pages()[page];
                    let physical = page_layout.physical();
                    let physical_shape = physical.logical_shape();
                    let shape = spec.inner_tile;
                    let grid = [physical_shape[0] / shape[0], physical_shape[1] / shape[1]];
                    let mut tiles = Vec::with_capacity(grid[0] * grid[1]);
                    for tile_lane in 0..grid[0] {
                        for tile_token in 0..grid[1] {
                            let origin = [tile_lane * shape[0], tile_token * shape[1]];
                            let inner = physical
                                .to_address(origin)
                                .expect("physical Q/K/V tile origin is addressable");
                            let first = StaticPagedAddress { page, inner };
                            let run = array
                                .format()
                                .compile_affine(&first, shape[0] * shape[1])
                                .expect("a physical Q/K/V inner tile is affine");
                            assert_eq!(
                                run.storage_stride(),
                                1,
                                "Q/K/V inner tiles must be contiguous"
                            );
                            tiles.push(CompiledTile {
                                storage_first: run.storage_first(),
                                len: run.len(),
                            });
                        }
                    }
                    CompiledTilePage { grid, shape, tiles }
                })
                .collect();
            let pages = (0..tokens.div_ceil(config.page_tokens))
                .map(|page| {
                    let first_token = page * config.page_tokens;
                    let page_len = (tokens - first_token).min(config.page_tokens);
                    if lines_are_rows {
                        (0..page_len)
                            .map(|local_token| {
                                let token = first_token + local_token;
                                compile_line(array.format(), (0..lanes).map(|lane| [lane, token]))
                            })
                            .collect()
                    } else {
                        (0..lanes)
                            .map(|lane| {
                                compile_line(
                                    array.format(),
                                    (first_token..first_token + page_len)
                                        .map(|token| [lane, token]),
                                )
                            })
                            .collect()
                    }
                })
                .collect();
            HeadOperand {
                array,
                pages,
                tile_pages,
            }
        })
        .collect()
}

impl<const COMPAT_PAGE_TOKENS: usize> StaticPagedQkv<COMPAT_PAGE_TOKENS> {
    pub fn from_token_major_with_config(
        tokens: usize,
        heads: usize,
        lanes: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        config: QkvLayoutConfig,
    ) -> Self {
        assert!(tokens > 0 && heads > 0 && lanes > 0);
        let elements = tokens
            .checked_mul(heads)
            .and_then(|count| count.checked_mul(lanes))
            .expect("Q/K/V logical extent overflow");
        assert_eq!(q.len(), elements);
        assert_eq!(k.len(), elements);
        assert_eq!(v.len(), elements);
        if COMPAT_PAGE_TOKENS != 0 {
            assert_eq!(
                config.page_tokens, COMPAT_PAGE_TOKENS,
                "compatibility page parameter must match the explicit config"
            );
        }

        Self {
            tokens,
            heads,
            lanes,
            config,
            q: allocate_operand(tokens, heads, lanes, q, config, config.q, true),
            k: allocate_operand(tokens, heads, lanes, k, config, config.k, false),
            v: allocate_operand(tokens, heads, lanes, v, config, config.v, true),
        }
    }

    /// Compatibility constructor. Measured callers should pass an explicit
    /// `QkvLayoutConfig` to `from_token_major_with_config`.
    pub fn from_token_major(
        tokens: usize,
        heads: usize,
        lanes: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> Self {
        assert!(COMPAT_PAGE_TOKENS > 0);
        Self::from_token_major_with_config(
            tokens,
            heads,
            lanes,
            q,
            k,
            v,
            QkvLayoutConfig::panelized(COMPAT_PAGE_TOKENS, lanes),
        )
    }

    pub fn logical_shape(&self) -> [usize; 2] {
        [self.lanes, self.tokens]
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn heads(&self) -> usize {
        self.heads
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    pub fn page_tokens(&self) -> usize {
        self.config.page_tokens
    }

    pub fn config(&self) -> QkvLayoutConfig {
        self.config
    }

    pub fn segment_len(&self, page: usize) -> usize {
        (self.tokens - page * self.page_tokens()).min(self.page_tokens())
    }

    pub fn q_layout(&self, head: usize) -> &StaticPanels {
        self.q[head].array.format().layout()
    }

    pub fn k_layout(&self, head: usize) -> &StaticPanels {
        self.k[head].array.format().layout()
    }

    pub fn v_layout(&self, head: usize) -> &StaticPanels {
        self.v[head].array.format().layout()
    }

    pub fn q_array(&self, head: usize) -> &StaticPanelArray {
        &self.q[head].array
    }

    pub fn k_array(&self, head: usize) -> &StaticPanelArray {
        &self.k[head].array
    }

    pub fn v_array(&self, head: usize) -> &StaticPanelArray {
        &self.v[head].array
    }

    pub(crate) fn q_tile(
        &self,
        head: usize,
        page: usize,
        lane_tile: usize,
        query_tile: usize,
    ) -> Option<OperandTileView<'_>> {
        self.q[head].tile(page, [lane_tile, query_tile])
    }

    pub(crate) fn k_tile(
        &self,
        head: usize,
        page: usize,
        lane_tile: usize,
        source_tile: usize,
    ) -> Option<OperandTileView<'_>> {
        self.k[head].tile(page, [lane_tile, source_tile])
    }

    pub(crate) fn v_tile(
        &self,
        head: usize,
        page: usize,
        lane_tile: usize,
        source_tile: usize,
    ) -> Option<OperandTileView<'_>> {
        self.v[head].tile(page, [lane_tile, source_tile])
    }

    pub(crate) fn q_line(&self, head: usize, token: usize) -> (&PanelFormat, &CompiledLine) {
        let page = token / self.page_tokens();
        let local = token % self.page_tokens();
        (
            &self.q[head].array.format(),
            &self.q[head].pages[page][local],
        )
    }

    pub(crate) fn k_line(
        &self,
        head: usize,
        page: usize,
        lane: usize,
    ) -> (&PanelFormat, &CompiledLine) {
        (
            &self.k[head].array.format(),
            &self.k[head].pages[page][lane],
        )
    }

    pub(crate) fn v_line(
        &self,
        head: usize,
        page: usize,
        local_token: usize,
    ) -> (&PanelFormat, &CompiledLine) {
        (
            &self.v[head].array.format(),
            &self.v[head].pages[page][local_token],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_two_pages_preserve_operand_order_and_zero_physical_slack() {
        let (tokens, heads, lanes) = (19, 2, 7);
        let values: Vec<_> = (0..tokens * heads * lanes)
            .map(|index| index as f32 + 1.0)
            .collect();
        let config = QkvLayoutConfig::new(
            6,
            DenseOrder::Row,
            OperandLayout::new([2, 3], DenseOrder::Column, [4, 2], DenseOrder::Row),
            OperandLayout::new([3, 2], DenseOrder::Row, [2, 4], DenseOrder::Column),
            OperandLayout::new([2, 3], DenseOrder::Column, [8, 2], DenseOrder::Row),
        );
        let qkv = StaticPagedQkv::<0>::from_token_major_with_config(
            tokens, heads, lanes, &values, &values, &values, config,
        );

        assert_eq!(qkv.logical_shape(), [lanes, tokens]);
        assert_eq!(qkv.q_layout(0).logical_shape(), [lanes, tokens]);
        assert_eq!(
            qkv.q_layout(0).pages()[0].physical().outer.order(),
            DenseOrder::Row
        );
        assert_eq!(
            qkv.q_layout(0).pages()[0]
                .physical()
                .inner
                .inner()
                .outer
                .order(),
            DenseOrder::Column
        );
        assert_eq!(
            qkv.q_layout(0).pages()[0]
                .physical()
                .inner
                .inner()
                .inner
                .inner()
                .order(),
            DenseOrder::Row
        );
        assert_eq!(
            qkv.k_layout(0).pages()[0].physical().outer.order(),
            DenseOrder::Row
        );
        assert_eq!(
            qkv.k_layout(0).pages()[0]
                .physical()
                .inner
                .inner()
                .outer
                .order(),
            DenseOrder::Row
        );
        assert_eq!(
            qkv.k_layout(0).pages()[0]
                .physical()
                .inner
                .inner()
                .inner
                .inner()
                .order(),
            DenseOrder::Column
        );
        assert!(
            qkv.q_array(0)
                .format()
                .storage()
                .as_slice()
                .iter()
                .filter(|&&value| value == 0.0)
                .count()
                > 0
        );
        let last_page = qkv.q_layout(0).pages().last().unwrap();
        assert_eq!(last_page.logical_shape(), [lanes, 1]);
        assert!(last_page.physical().logical_shape()[1] >= config.page_tokens);
    }

    #[test]
    fn singleton_fixed_tile_extents_are_rejected() {
        let error = OperandLayout::try_new([2, 1], DenseOrder::Column, [4, 2], DenseOrder::Row)
            .unwrap_err();
        assert_eq!(error.level, TileLevel::Middle);
        assert_eq!(error.axis, 1);

        let error = OperandLayout::try_new([2, 3], DenseOrder::Row, [1, 4], DenseOrder::Column)
            .unwrap_err();
        assert_eq!(error.level, TileLevel::Inner);
        assert_eq!(error.axis, 0);
    }

    #[test]
    fn compiled_address_lines_recover_token_major_values_for_awkward_tiles() {
        let (tokens, heads, lanes) = (11, 2, 7);
        let values: Vec<_> = (0..tokens * heads * lanes)
            .map(|index| index as f32 - 17.0)
            .collect();
        let config = QkvLayoutConfig::new(
            5,
            DenseOrder::Row,
            OperandLayout::new([2, 2], DenseOrder::Row, [2, 3], DenseOrder::Column),
            OperandLayout::new([2, 2], DenseOrder::Column, [3, 2], DenseOrder::Row),
            OperandLayout::new([2, 3], DenseOrder::Row, [4, 2], DenseOrder::Column),
        );
        let qkv = StaticPagedQkv::<0>::from_token_major_with_config(
            tokens, heads, lanes, &values, &values, &values, config,
        );

        for head in 0..heads {
            for token in 0..tokens {
                let (format, line) = qkv.q_line(head, token);
                let mut recovered = vec![0.0; lanes];
                line.visit_values(format, 0, lanes, |lane, value| recovered[lane] = value);
                for lane in 0..lanes {
                    assert_eq!(
                        recovered[lane],
                        values[(token * heads + head) * lanes + lane]
                    );
                }

                let page = token / config.page_tokens;
                let local_token = token % config.page_tokens;
                let (format, line) = qkv.v_line(head, page, local_token);
                recovered.fill(0.0);
                line.visit_values(format, 0, lanes, |lane, value| recovered[lane] = value);
                for lane in 0..lanes {
                    assert_eq!(
                        recovered[lane],
                        values[(token * heads + head) * lanes + lane]
                    );
                }
            }
            for page in 0..tokens.div_ceil(config.page_tokens) {
                let first = page * config.page_tokens;
                let count = qkv.segment_len(page);
                for lane in 0..lanes {
                    let (format, line) = qkv.k_line(head, page, lane);
                    let mut recovered = vec![0.0; count];
                    line.visit_values(format, 0, count, |token, value| recovered[token] = value);
                    for local in 0..count {
                        assert_eq!(
                            recovered[local],
                            values[((first + local) * heads + head) * lanes + lane]
                        );
                    }
                }
            }
        }
    }
}
