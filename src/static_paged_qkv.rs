use numerical_layout::{
    AllocateLayout, AllocatedFormat, Array, Columns, Layout, Nest, Padded, Rows, StaticPaged, Tiled,
};

type QkInnerPanelTiles = Nest<Rows<2>, Tiled<Columns<2>, 2>, 2>;
type QkPanelTiles = Nest<Rows<2>, Tiled<QkInnerPanelTiles, 2>, 2>;
type QkPanelPage = Padded<QkPanelTiles, 2>;
type QkStaticPanels = StaticPaged<QkPanelPage, 2>;
type QkPanelFormat = AllocatedFormat<QkStaticPanels, f32, 2>;
type QkStaticPanelArray = Array<QkPanelFormat>;

type VInnerPanelTiles = Nest<Rows<2>, Tiled<Rows<2>, 2>, 2>;
type VPanelTiles = Nest<Rows<2>, Tiled<VInnerPanelTiles, 2>, 2>;
type VPanelPage = Padded<VPanelTiles, 2>;
type VStaticPanels = StaticPaged<VPanelPage, 2>;
type VPanelFormat = AllocatedFormat<VStaticPanels, f32, 2>;
type VStaticPanelArray = Array<VPanelFormat>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperandLayout {
    pub middle_tile: [usize; 2],
    pub inner_tile: [usize; 2],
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
    pub fn new(middle_tile: [usize; 2], inner_tile: [usize; 2]) -> Self {
        Self::try_new(middle_tile, inner_tile).unwrap_or_else(|error| {
            panic!(
                "{:?} Q/K/V tile extent at axis {} must be at least 2, got {}",
                error.level, error.axis, error.extent
            )
        })
    }

    pub fn try_new(
        middle_tile: [usize; 2],
        inner_tile: [usize; 2],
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
            inner_tile,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QkvLayoutConfig {
    pub page_tokens: usize,
    pub q: OperandLayout,
    pub k: OperandLayout,
    pub v: OperandLayout,
}

impl QkvLayoutConfig {
    pub fn new(page_tokens: usize, q: OperandLayout, k: OperandLayout, v: OperandLayout) -> Self {
        assert!(page_tokens > 0);
        Self {
            page_tokens,
            q,
            k,
            v,
        }
    }

    /// Conventional CPU panel extents. Orientation is nominal: outer and
    /// middle layouts are rowed, Q/K inner layouts are columned, and V inner
    /// layouts are rowed.
    pub fn panelized(page_tokens: usize, lanes: usize) -> Self {
        assert!(page_tokens > 0 && lanes > 0);
        Self::new(
            page_tokens,
            OperandLayout::new([2, 2], [16, 6]),
            OperandLayout::new([2, 2], [16, 16]),
            OperandLayout::new([2, 2], [16, 16]),
        )
    }
}

struct HeadOperand<A> {
    array: A,
}

/// Rank-2 Q/K/V layouts, one independent static-paged allocation per head.
///
/// Every logical coordinate is exactly `[lane, token]`; heads select an
/// allocation and never become a singleton or synthetic layout axis.
pub struct StaticPagedQkv<const COMPAT_PAGE_TOKENS: usize = 0> {
    tokens: usize,
    heads: usize,
    lanes: usize,
    config: QkvLayoutConfig,
    q: Vec<HeadOperand<QkStaticPanelArray>>,
    k: Vec<HeadOperand<QkStaticPanelArray>>,
    v: Vec<HeadOperand<VStaticPanelArray>>,
}

fn tile_shape(spec: OperandLayout) -> [usize; 2] {
    std::array::from_fn(|axis| {
        spec.middle_tile[axis]
            .checked_mul(spec.inner_tile[axis])
            .expect("Q/K/V tile extent overflow")
    })
}

fn outer_shape(lanes: usize, page_tokens: usize, spec: OperandLayout) -> [usize; 2] {
    let tile_shape = tile_shape(spec);
    let logical_capacity = [lanes, page_tokens];
    std::array::from_fn(|axis| logical_capacity[axis].div_ceil(tile_shape[axis]))
}

fn qk_page_layout(
    lanes: usize,
    logical_tokens: usize,
    page_tokens: usize,
    spec: OperandLayout,
) -> QkPanelPage {
    let outer = Rows::new(outer_shape(lanes, page_tokens, spec));
    let middle = Rows::new(spec.middle_tile);
    let inner = Columns::new(spec.inner_tile);
    let physical = Nest::new(outer, Tiled::new(Nest::new(middle, Tiled::new(inner))));
    Padded::new(physical, [lanes, logical_tokens]).expect("physical page covers logical Q/K")
}

fn v_page_layout(
    lanes: usize,
    logical_tokens: usize,
    page_tokens: usize,
    spec: OperandLayout,
) -> VPanelPage {
    let outer = Rows::new(outer_shape(lanes, page_tokens, spec));
    let middle = Rows::new(spec.middle_tile);
    let inner = Rows::new(spec.inner_tile);
    let physical = Nest::new(outer, Tiled::new(Nest::new(middle, Tiled::new(inner))));
    Padded::new(physical, [lanes, logical_tokens]).expect("physical page covers logical V")
}

fn qk_paged_layout(
    tokens: usize,
    lanes: usize,
    config: QkvLayoutConfig,
    spec: OperandLayout,
) -> QkStaticPanels {
    let pages = (0..tokens.div_ceil(config.page_tokens))
        .map(|page| {
            let first = page * config.page_tokens;
            qk_page_layout(
                lanes,
                (tokens - first).min(config.page_tokens),
                config.page_tokens,
                spec,
            )
        })
        .collect();
    StaticPaged::new(pages).expect("homogeneous padded Q/K pages")
}

fn v_paged_layout(
    tokens: usize,
    lanes: usize,
    config: QkvLayoutConfig,
    spec: OperandLayout,
) -> VStaticPanels {
    let pages = (0..tokens.div_ceil(config.page_tokens))
        .map(|page| {
            let first = page * config.page_tokens;
            v_page_layout(
                lanes,
                (tokens - first).min(config.page_tokens),
                config.page_tokens,
                spec,
            )
        })
        .collect();
    StaticPaged::new(pages).expect("homogeneous padded V pages")
}

fn allocate_operand<L>(
    layout: L,
    heads: usize,
    lanes: usize,
    source: &[f32],
) -> Vec<HeadOperand<Array<AllocatedFormat<L, f32, 2>>>>
where
    L: AllocateLayout<2>,
{
    (0..heads)
        .map(|head| {
            let array = layout
                .allocate_flat_with(0.0, |address| {
                    let [lane, token] = layout.to_index(address);
                    source[(token * heads + head) * lanes + lane]
                })
                .expect("Q/K/V allocation extents were validated");
            HeadOperand { array }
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

        let q_layout = qk_paged_layout(tokens, lanes, config, config.q);
        let k_layout = qk_paged_layout(tokens, lanes, config, config.k);
        let v_layout = v_paged_layout(tokens, lanes, config, config.v);
        Self {
            tokens,
            heads,
            lanes,
            config,
            q: allocate_operand(q_layout, heads, lanes, q),
            k: allocate_operand(k_layout, heads, lanes, k),
            v: allocate_operand(v_layout, heads, lanes, v),
        }
    }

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
        let first = page
            .checked_mul(self.page_tokens())
            .expect("page offset overflow");
        assert!(first < self.tokens, "page is outside Q/K/V storage");
        (self.tokens - first).min(self.page_tokens())
    }

    pub fn q_value(&self, token: usize, head: usize, lane: usize) -> Option<f32> {
        let format = self.q.get(head)?.array.format();
        let address = format.layout().to_address([lane, token])?;
        format.get(&address).copied()
    }

    pub fn k_value(&self, token: usize, head: usize, lane: usize) -> Option<f32> {
        let format = self.k.get(head)?.array.format();
        let address = format.layout().to_address([lane, token])?;
        format.get(&address).copied()
    }

    pub fn v_value(&self, token: usize, head: usize, lane: usize) -> Option<f32> {
        let format = self.v.get(head)?.array.format();
        let address = format.layout().to_address([lane, token])?;
        format.get(&address).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_layouts_preserve_token_major_values() {
        let (tokens, heads, lanes) = (19, 2, 7);
        let values: Vec<_> = (0..tokens * heads * lanes)
            .map(|index| index as f32 - 17.0)
            .collect();
        let config = QkvLayoutConfig::new(
            6,
            OperandLayout::new([2, 3], [4, 2]),
            OperandLayout::new([3, 2], [2, 4]),
            OperandLayout::new([2, 3], [8, 2]),
        );
        let qkv = StaticPagedQkv::<0>::from_token_major_with_config(
            tokens, heads, lanes, &values, &values, &values, config,
        );

        assert_eq!(qkv.logical_shape(), [lanes, tokens]);
        for token in 0..tokens {
            for head in 0..heads {
                for lane in 0..lanes {
                    let expected = values[(token * heads + head) * lanes + lane];
                    assert_eq!(qkv.q_value(token, head, lane), Some(expected));
                    assert_eq!(qkv.k_value(token, head, lane), Some(expected));
                    assert_eq!(qkv.v_value(token, head, lane), Some(expected));
                }
            }
        }
        assert_eq!(qkv.q_value(tokens, 0, 0), None);
        assert_eq!(qkv.k_value(0, heads, 0), None);
        assert_eq!(qkv.v_value(0, 0, lanes), None);
    }

    #[test]
    fn singleton_fixed_tile_extents_are_rejected() {
        let error = OperandLayout::try_new([2, 1], [4, 2]).unwrap_err();
        assert_eq!(error.level, TileLevel::Middle);
        assert_eq!(error.axis, 1);

        let error = OperandLayout::try_new([2, 3], [1, 4]).unwrap_err();
        assert_eq!(error.level, TileLevel::Inner);
        assert_eq!(error.axis, 0);
    }
}
