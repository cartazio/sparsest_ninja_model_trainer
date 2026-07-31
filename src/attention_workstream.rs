//! Backend-neutral causal-dense attention workstream.
//!
//! The workstream records semantic coordinates and dependency order. It never
//! contains CPU pointers, `StaticPagedQkv` addresses, CUDA pointers, or launch
//! handles. CPU and CUDA backends lower the same events into their own physical
//! layouts and memory transactions.

use serde::{Deserialize, Serialize};
use std::fmt;

pub mod cuda;
mod interpreter;

pub use interpreter::{AttentionInputs, AttentionOutput, InterpreterError};

macro_rules! zero_based_newtype {
    ($name:ident) => {
        #[derive(
            Clone,
            Copy,
            Debug,
            Default,
            PartialEq,
            Eq,
            PartialOrd,
            Ord,
            Hash,
            Serialize,
            Deserialize,
        )]
        #[repr(transparent)]
        pub struct $name(u32);

        impl $name {
            pub const fn new(value: u32) -> Self {
                Self(value)
            }

            pub const fn get(self) -> u32 {
                self.0
            }
        }
    };
}

macro_rules! positive_newtype {
    ($name:ident) => {
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[repr(transparent)]
        pub struct $name(u32);

        impl $name {
            pub const fn new(value: u32) -> Option<Self> {
                if value == 0 {
                    None
                } else {
                    Some(Self(value))
                }
            }

            pub const fn get(self) -> u32 {
                self.0
            }
        }
    };
}

zero_based_newtype!(EventId);
zero_based_newtype!(HeadIndex);
zero_based_newtype!(TokenIndex);
zero_based_newtype!(FeatureIndex);
zero_based_newtype!(ValueLaneIndex);
zero_based_newtype!(QueryChunkId);

positive_newtype!(HeadCount);
positive_newtype!(FeatureCount);
positive_newtype!(ValueLaneCount);
positive_newtype!(QueryTileSize);
positive_newtype!(QueryPanelSize);
positive_newtype!(KeyTileSize);
positive_newtype!(ValueTileSize);
positive_newtype!(PageSize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TokenRange {
    start: TokenIndex,
    end: TokenIndex,
}

impl TokenRange {
    pub const fn new(start: TokenIndex, end: TokenIndex) -> Option<Self> {
        if start.get() < end.get() {
            Some(Self { start, end })
        } else {
            None
        }
    }

    pub const fn start(self) -> TokenIndex {
        self.start
    }

    pub const fn end(self) -> TokenIndex {
        self.end
    }

    pub const fn len(self) -> u32 {
        self.end.get() - self.start.get()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FeatureRange {
    start: FeatureIndex,
    end: FeatureIndex,
}

impl FeatureRange {
    pub const fn all(count: FeatureCount) -> Self {
        Self {
            start: FeatureIndex::new(0),
            end: FeatureIndex::new(count.get()),
        }
    }

    pub const fn start(self) -> FeatureIndex {
        self.start
    }

    pub const fn end(self) -> FeatureIndex {
        self.end
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ValueLaneRange {
    start: ValueLaneIndex,
    end: ValueLaneIndex,
}

impl ValueLaneRange {
    pub const fn new(start: ValueLaneIndex, end: ValueLaneIndex) -> Option<Self> {
        if start.get() < end.get() {
            Some(Self { start, end })
        } else {
            None
        }
    }

    pub const fn all(count: ValueLaneCount) -> Self {
        Self {
            start: ValueLaneIndex::new(0),
            end: ValueLaneIndex::new(count.get()),
        }
    }

    pub const fn start(self) -> ValueLaneIndex {
        self.start
    }

    pub const fn end(self) -> ValueLaneIndex {
        self.end
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QueryChunk {
    pub id: QueryChunkId,
    /// Rows physically evaluated, including MR tail expansion.
    pub physical_queries: TokenRange,
    /// Rows whose normalized output is semantically requested.
    pub requested_queries: TokenRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StaticPagedGeometry {
    pub query_tile: QueryTileSize,
    pub query_panel: QueryPanelSize,
    pub key_tile: KeyTileSize,
    pub value_tile: ValueTileSize,
    pub page: PageSize,
}

impl StaticPagedGeometry {
    pub fn new(
        query_tile: QueryTileSize,
        query_panel: QueryPanelSize,
        key_tile: KeyTileSize,
        value_tile: ValueTileSize,
        page: PageSize,
    ) -> Result<Self, WorkstreamError> {
        if !query_tile.get().is_multiple_of(query_panel.get()) {
            return Err(WorkstreamError::QueryPanelDoesNotDivideTile);
        }
        Ok(Self {
            query_tile,
            query_panel,
            key_tile,
            value_tile,
            page,
        })
    }

    /// Geometry of the active CPU static-paged MR6×NR16 implementation.
    pub fn cpu_mr6_nr16(
        query_tile: QueryTileSize,
        page: PageSize,
    ) -> Result<Self, WorkstreamError> {
        Self::new(
            query_tile,
            QueryPanelSize::new(6).expect("six is nonzero"),
            KeyTileSize::new(16).expect("sixteen is nonzero"),
            ValueTileSize::new(16).expect("sixteen is nonzero"),
            page,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CausalDenseSpec {
    pub heads: HeadCount,
    pub requested_queries: TokenRange,
    /// Exclusive end of resident K/V tokens for this append step.
    pub kv_end: TokenIndex,
    pub qk_features: FeatureCount,
    pub value_lanes: ValueLaneCount,
    pub geometry: StaticPagedGeometry,
}

impl CausalDenseSpec {
    pub fn new(
        heads: HeadCount,
        requested_queries: TokenRange,
        kv_end: TokenIndex,
        qk_features: FeatureCount,
        value_lanes: ValueLaneCount,
        geometry: StaticPagedGeometry,
    ) -> Result<Self, WorkstreamError> {
        if requested_queries.end().get() > kv_end.get() {
            return Err(WorkstreamError::QueryRangeExceedsKvEnd);
        }
        Ok(Self {
            heads,
            requested_queries,
            kv_end,
            qk_features,
            value_lanes,
            geometry,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TimingRegion {
    ResidentKernel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegionEdge {
    Begin,
    End,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScoreMask {
    Causal,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Operation {
    Boundary {
        region: TimingRegion,
        edge: RegionEdge,
    },
    QkTile {
        head: HeadIndex,
        chunk: QueryChunk,
        query_panel: TokenRange,
        source_page: TokenRange,
        source_tile: TokenRange,
        mask: ScoreMask,
    },
    SegmentSoftmax {
        head: HeadIndex,
        chunk: QueryChunk,
        source_page: TokenRange,
        mask: ScoreMask,
    },
    PvTile {
        head: HeadIndex,
        chunk: QueryChunk,
        query_panel: TokenRange,
        source_page: TokenRange,
        source_tile: TokenRange,
        value_lanes: ValueLaneRange,
    },
    MergeOnline {
        head: HeadIndex,
        chunk: QueryChunk,
        source_page: TokenRange,
    },
    Normalize {
        head: HeadIndex,
        chunk: QueryChunk,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Event {
    pub id: EventId,
    pub dependencies: Box<[EventId]>,
    pub operation: Operation,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionWorkstream {
    pub spec: CausalDenseSpec,
    pub events: Box<[Event]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkstreamError {
    QueryPanelDoesNotDivideTile,
    QueryRangeExceedsKvEnd,
    EventCountExceedsU32,
    QueryChunkCountExceedsU32,
    EventIdDoesNotMatchPosition { position: u32, id: EventId },
    DependencyIsNotBackward { event: EventId, dependency: EventId },
    MissingBeginBoundary,
    MissingEndBoundary,
}

impl fmt::Display for WorkstreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for WorkstreamError {}

impl AttentionWorkstream {
    pub fn generate(spec: CausalDenseSpec) -> Result<Self, WorkstreamError> {
        let mut events = Vec::new();
        let begin = push_event(
            &mut events,
            [],
            Operation::Boundary {
                region: TimingRegion::ResidentKernel,
                edge: RegionEdge::Begin,
            },
        )?;
        let mut normalizations = Vec::new();

        let geometry = spec.geometry;
        let mut query_chunk_id = QueryChunkId::new(0);
        let mut requested_start = spec.requested_queries.start().get();
        while requested_start < spec.requested_queries.end().get() {
            let query_tile_end = next_boundary(requested_start, geometry.query_tile.get());
            let page_start = requested_start / geometry.page.get() * geometry.page.get();
            let page_end = page_start.saturating_add(geometry.page.get());
            let requested_end = spec
                .requested_queries
                .end()
                .get()
                .min(query_tile_end)
                .min(page_end);
            let panel_start = page_start
                + (requested_start - page_start) / geometry.query_panel.get()
                    * geometry.query_panel.get();
            let panel_end = page_start
                + (requested_end - page_start).div_ceil(geometry.query_panel.get())
                    * geometry.query_panel.get();
            let chunk = QueryChunk {
                id: query_chunk_id,
                physical_queries: token_range(panel_start, panel_end),
                requested_queries: token_range(requested_start, requested_end),
            };

            for raw_head in 0..spec.heads.get() {
                let head = HeadIndex::new(raw_head);
                let mut previous_merge = None;
                let mut source_page_start = 0;
                let visible_page_end = chunk.physical_queries.end().get().min(spec.kv_end.get());
                while source_page_start < visible_page_end {
                    let source_page_end = source_page_start
                        .saturating_add(geometry.page.get())
                        .min(spec.kv_end.get());
                    let source_page = token_range(source_page_start, source_page_end);
                    let qk_parent_dependencies = match previous_merge {
                        Some(previous) => vec![begin, previous],
                        None => vec![begin],
                    };
                    let mut qk_events = Vec::new();

                    for query_panel_start in (chunk.physical_queries.start().get()
                        ..chunk.physical_queries.end().get())
                        .step_by(geometry.query_panel.get() as usize)
                    {
                        let query_panel = token_range(
                            query_panel_start,
                            (query_panel_start + geometry.query_panel.get())
                                .min(chunk.physical_queries.end().get()),
                        );
                        for source_tile_start in (source_page.start().get()
                            ..source_page.end().get())
                            .step_by(geometry.key_tile.get() as usize)
                        {
                            let source_tile = token_range(
                                source_tile_start,
                                (source_tile_start + geometry.key_tile.get())
                                    .min(source_page.end().get()),
                            );
                            qk_events.push(push_event(
                                &mut events,
                                qk_parent_dependencies.iter().copied(),
                                Operation::QkTile {
                                    head,
                                    chunk,
                                    query_panel,
                                    source_page,
                                    source_tile,
                                    mask: ScoreMask::Causal,
                                },
                            )?);
                        }
                    }

                    let softmax = push_event(
                        &mut events,
                        qk_events.iter().copied(),
                        Operation::SegmentSoftmax {
                            head,
                            chunk,
                            source_page,
                            mask: ScoreMask::Causal,
                        },
                    )?;
                    let mut pv_chain_tails = Vec::new();

                    for query_panel_start in (chunk.physical_queries.start().get()
                        ..chunk.physical_queries.end().get())
                        .step_by(geometry.query_panel.get() as usize)
                    {
                        let query_panel = token_range(
                            query_panel_start,
                            (query_panel_start + geometry.query_panel.get())
                                .min(chunk.physical_queries.end().get()),
                        );
                        for value_start in
                            (0..spec.value_lanes.get()).step_by(geometry.value_tile.get() as usize)
                        {
                            let value_lanes = ValueLaneRange::new(
                                ValueLaneIndex::new(value_start),
                                ValueLaneIndex::new(
                                    (value_start + geometry.value_tile.get())
                                        .min(spec.value_lanes.get()),
                                ),
                            )
                            .expect("a generated value tile is nonempty");
                            let mut previous_pv = None;
                            for source_tile_start in (source_page.start().get()
                                ..source_page.end().get())
                                .step_by(geometry.key_tile.get() as usize)
                            {
                                let source_tile = token_range(
                                    source_tile_start,
                                    (source_tile_start + geometry.key_tile.get())
                                        .min(source_page.end().get()),
                                );
                                let dependencies = match previous_pv {
                                    Some(previous) => vec![softmax, previous],
                                    None => vec![softmax],
                                };
                                previous_pv = Some(push_event(
                                    &mut events,
                                    dependencies,
                                    Operation::PvTile {
                                        head,
                                        chunk,
                                        query_panel,
                                        source_page,
                                        source_tile,
                                        value_lanes,
                                    },
                                )?);
                            }
                            pv_chain_tails
                                .push(previous_pv.expect("a generated source page is nonempty"));
                        }
                    }

                    let mut merge_dependencies = pv_chain_tails;
                    if let Some(previous) = previous_merge {
                        merge_dependencies.push(previous);
                    }
                    let merge = push_event(
                        &mut events,
                        merge_dependencies,
                        Operation::MergeOnline {
                            head,
                            chunk,
                            source_page,
                        },
                    )?;
                    previous_merge = Some(merge);
                    source_page_start = source_page_start.saturating_add(geometry.page.get());
                }

                let normalize = push_event(
                    &mut events,
                    [previous_merge.expect("a nonempty query has a visible causal page")],
                    Operation::Normalize { head, chunk },
                )?;
                normalizations.push(normalize);
            }
            requested_start = requested_end;
            query_chunk_id = QueryChunkId::new(
                query_chunk_id
                    .get()
                    .checked_add(1)
                    .ok_or(WorkstreamError::QueryChunkCountExceedsU32)?,
            );
        }

        push_event(
            &mut events,
            normalizations,
            Operation::Boundary {
                region: TimingRegion::ResidentKernel,
                edge: RegionEdge::End,
            },
        )?;
        let workstream = Self {
            spec,
            events: events.into_boxed_slice(),
        };
        workstream.validate()?;
        Ok(workstream)
    }

    pub fn validate(&self) -> Result<(), WorkstreamError> {
        for (position, event) in self.events.iter().enumerate() {
            let position =
                u32::try_from(position).map_err(|_| WorkstreamError::EventCountExceedsU32)?;
            if event.id.get() != position {
                return Err(WorkstreamError::EventIdDoesNotMatchPosition {
                    position,
                    id: event.id,
                });
            }
            for &dependency in event.dependencies.iter() {
                if dependency >= event.id {
                    return Err(WorkstreamError::DependencyIsNotBackward {
                        event: event.id,
                        dependency,
                    });
                }
            }
        }
        match self.events.first().map(|event| &event.operation) {
            Some(Operation::Boundary {
                region: TimingRegion::ResidentKernel,
                edge: RegionEdge::Begin,
            }) => {}
            _ => return Err(WorkstreamError::MissingBeginBoundary),
        }
        match self.events.last().map(|event| &event.operation) {
            Some(Operation::Boundary {
                region: TimingRegion::ResidentKernel,
                edge: RegionEdge::End,
            }) => {}
            _ => return Err(WorkstreamError::MissingEndBoundary),
        }
        Ok(())
    }

    /// Stable FIPS SHA3-256 over an explicit versioned binary framing.
    pub fn trace_hash(&self) -> [u8; 32] {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"attention-workstream/causal-dense/v1\0");
        encode_spec(&mut bytes, self.spec);
        put_u32(&mut bytes, self.events.len() as u32);
        for event in self.events.iter() {
            put_u32(&mut bytes, event.id.get());
            put_u32(&mut bytes, event.dependencies.len() as u32);
            for dependency in event.dependencies.iter() {
                put_u32(&mut bytes, dependency.get());
            }
            encode_operation(&mut bytes, &event.operation);
        }
        crate::keccak::sha3_256(&bytes)
    }

    pub fn trace_hash_hex(&self) -> String {
        let mut hex = String::with_capacity(64);
        for byte in self.trace_hash() {
            use std::fmt::Write as _;
            write!(&mut hex, "{byte:02x}").expect("writing to a String cannot fail");
        }
        hex
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AccessIntent {
    Read,
    Write,
    ReadModifyWrite,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorRegion {
    Query {
        head: HeadIndex,
        queries: TokenRange,
        features: FeatureRange,
    },
    Key {
        head: HeadIndex,
        sources: TokenRange,
        features: FeatureRange,
    },
    Value {
        head: HeadIndex,
        sources: TokenRange,
        lanes: ValueLaneRange,
    },
    Scores {
        head: HeadIndex,
        queries: TokenRange,
        sources: TokenRange,
    },
    SegmentMaxima {
        head: HeadIndex,
        queries: TokenRange,
    },
    SegmentSums {
        head: HeadIndex,
        queries: TokenRange,
    },
    SegmentValues {
        head: HeadIndex,
        queries: TokenRange,
        lanes: ValueLaneRange,
    },
    RunningMaxima {
        head: HeadIndex,
        queries: TokenRange,
    },
    RunningSums {
        head: HeadIndex,
        queries: TokenRange,
    },
    RunningValues {
        head: HeadIndex,
        queries: TokenRange,
        lanes: ValueLaneRange,
    },
    Output {
        head: HeadIndex,
        queries: TokenRange,
        lanes: ValueLaneRange,
    },
    LogSumExp {
        head: HeadIndex,
        queries: TokenRange,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorAccess {
    pub intent: AccessIntent,
    pub region: TensorRegion,
}

impl Operation {
    pub fn semantic_accesses(&self, spec: CausalDenseSpec) -> Vec<TensorAccess> {
        let features = FeatureRange::all(spec.qk_features);
        let all_value_lanes = ValueLaneRange::all(spec.value_lanes);
        match *self {
            Operation::Boundary { .. } => Vec::new(),
            Operation::QkTile {
                head,
                query_panel,
                source_tile,
                ..
            } => vec![
                read(TensorRegion::Query {
                    head,
                    queries: query_panel,
                    features,
                }),
                read(TensorRegion::Key {
                    head,
                    sources: source_tile,
                    features,
                }),
                write(TensorRegion::Scores {
                    head,
                    queries: query_panel,
                    sources: source_tile,
                }),
            ],
            Operation::SegmentSoftmax {
                head,
                chunk,
                source_page,
                ..
            } => vec![
                read_modify_write(TensorRegion::Scores {
                    head,
                    queries: chunk.physical_queries,
                    sources: source_page,
                }),
                write(TensorRegion::SegmentMaxima {
                    head,
                    queries: chunk.physical_queries,
                }),
                write(TensorRegion::SegmentSums {
                    head,
                    queries: chunk.physical_queries,
                }),
            ],
            Operation::PvTile {
                head,
                query_panel,
                source_tile,
                value_lanes,
                ..
            } => vec![
                read(TensorRegion::Scores {
                    head,
                    queries: query_panel,
                    sources: source_tile,
                }),
                read(TensorRegion::Value {
                    head,
                    sources: source_tile,
                    lanes: value_lanes,
                }),
                read_modify_write(TensorRegion::SegmentValues {
                    head,
                    queries: query_panel,
                    lanes: value_lanes,
                }),
            ],
            Operation::MergeOnline { head, chunk, .. } => vec![
                read(TensorRegion::SegmentMaxima {
                    head,
                    queries: chunk.physical_queries,
                }),
                read(TensorRegion::SegmentSums {
                    head,
                    queries: chunk.physical_queries,
                }),
                read(TensorRegion::SegmentValues {
                    head,
                    queries: chunk.physical_queries,
                    lanes: all_value_lanes,
                }),
                read_modify_write(TensorRegion::RunningMaxima {
                    head,
                    queries: chunk.physical_queries,
                }),
                read_modify_write(TensorRegion::RunningSums {
                    head,
                    queries: chunk.physical_queries,
                }),
                read_modify_write(TensorRegion::RunningValues {
                    head,
                    queries: chunk.physical_queries,
                    lanes: all_value_lanes,
                }),
            ],
            Operation::Normalize { head, chunk } => vec![
                read(TensorRegion::RunningMaxima {
                    head,
                    queries: chunk.requested_queries,
                }),
                read(TensorRegion::RunningSums {
                    head,
                    queries: chunk.requested_queries,
                }),
                read(TensorRegion::RunningValues {
                    head,
                    queries: chunk.requested_queries,
                    lanes: all_value_lanes,
                }),
                write(TensorRegion::Output {
                    head,
                    queries: chunk.requested_queries,
                    lanes: all_value_lanes,
                }),
                write(TensorRegion::LogSumExp {
                    head,
                    queries: chunk.requested_queries,
                }),
            ],
        }
    }
}

fn read(region: TensorRegion) -> TensorAccess {
    TensorAccess {
        intent: AccessIntent::Read,
        region,
    }
}

fn write(region: TensorRegion) -> TensorAccess {
    TensorAccess {
        intent: AccessIntent::Write,
        region,
    }
}

fn read_modify_write(region: TensorRegion) -> TensorAccess {
    TensorAccess {
        intent: AccessIntent::ReadModifyWrite,
        region,
    }
}

fn token_range(start: u32, end: u32) -> TokenRange {
    TokenRange::new(TokenIndex::new(start), TokenIndex::new(end))
        .expect("a generated token range is nonempty")
}

fn next_boundary(value: u32, width: u32) -> u32 {
    value
        .checked_div(width)
        .and_then(|block| block.checked_add(1))
        .and_then(|block| block.checked_mul(width))
        .unwrap_or(u32::MAX)
}

fn push_event(
    events: &mut Vec<Event>,
    dependencies: impl IntoIterator<Item = EventId>,
    operation: Operation,
) -> Result<EventId, WorkstreamError> {
    let raw_id = u32::try_from(events.len()).map_err(|_| WorkstreamError::EventCountExceedsU32)?;
    let id = EventId::new(raw_id);
    let mut dependencies: Vec<_> = dependencies.into_iter().collect();
    dependencies.sort_unstable();
    dependencies.dedup();
    events.push(Event {
        id,
        dependencies: dependencies.into_boxed_slice(),
        operation,
    });
    Ok(id)
}

fn encode_spec(bytes: &mut Vec<u8>, spec: CausalDenseSpec) {
    put_u32(bytes, spec.heads.get());
    put_token_range(bytes, spec.requested_queries);
    put_u32(bytes, spec.kv_end.get());
    put_u32(bytes, spec.qk_features.get());
    put_u32(bytes, spec.value_lanes.get());
    put_u32(bytes, spec.geometry.query_tile.get());
    put_u32(bytes, spec.geometry.query_panel.get());
    put_u32(bytes, spec.geometry.key_tile.get());
    put_u32(bytes, spec.geometry.value_tile.get());
    put_u32(bytes, spec.geometry.page.get());
}

fn encode_operation(bytes: &mut Vec<u8>, operation: &Operation) {
    match *operation {
        Operation::Boundary { region, edge } => {
            bytes.push(0);
            bytes.push(match region {
                TimingRegion::ResidentKernel => 0,
            });
            bytes.push(match edge {
                RegionEdge::Begin => 0,
                RegionEdge::End => 1,
            });
        }
        Operation::QkTile {
            head,
            chunk,
            query_panel,
            source_page,
            source_tile,
            mask,
        } => {
            bytes.push(1);
            put_u32(bytes, head.get());
            put_chunk(bytes, chunk);
            put_token_range(bytes, query_panel);
            put_token_range(bytes, source_page);
            put_token_range(bytes, source_tile);
            put_mask(bytes, mask);
        }
        Operation::SegmentSoftmax {
            head,
            chunk,
            source_page,
            mask,
        } => {
            bytes.push(2);
            put_u32(bytes, head.get());
            put_chunk(bytes, chunk);
            put_token_range(bytes, source_page);
            put_mask(bytes, mask);
        }
        Operation::PvTile {
            head,
            chunk,
            query_panel,
            source_page,
            source_tile,
            value_lanes,
        } => {
            bytes.push(3);
            put_u32(bytes, head.get());
            put_chunk(bytes, chunk);
            put_token_range(bytes, query_panel);
            put_token_range(bytes, source_page);
            put_token_range(bytes, source_tile);
            put_u32(bytes, value_lanes.start().get());
            put_u32(bytes, value_lanes.end().get());
        }
        Operation::MergeOnline {
            head,
            chunk,
            source_page,
        } => {
            bytes.push(4);
            put_u32(bytes, head.get());
            put_chunk(bytes, chunk);
            put_token_range(bytes, source_page);
        }
        Operation::Normalize { head, chunk } => {
            bytes.push(5);
            put_u32(bytes, head.get());
            put_chunk(bytes, chunk);
        }
    }
}

fn put_mask(bytes: &mut Vec<u8>, mask: ScoreMask) {
    bytes.push(match mask {
        ScoreMask::Causal => 0,
    });
}

fn put_chunk(bytes: &mut Vec<u8>, chunk: QueryChunk) {
    put_u32(bytes, chunk.id.get());
    put_token_range(bytes, chunk.physical_queries);
    put_token_range(bytes, chunk.requested_queries);
}

fn put_token_range(bytes: &mut Vec<u8>, range: TokenRange) {
    put_u32(bytes, range.start().get());
    put_u32(bytes, range.end().get());
}

fn put_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(tokens: u32, heads: u32, lanes: u32) -> CausalDenseSpec {
        let geometry = StaticPagedGeometry::cpu_mr6_nr16(
            QueryTileSize::new(96).unwrap(),
            PageSize::new(192).unwrap(),
        )
        .unwrap();
        CausalDenseSpec::new(
            HeadCount::new(heads).unwrap(),
            token_range(0, tokens),
            TokenIndex::new(tokens),
            FeatureCount::new(lanes).unwrap(),
            ValueLaneCount::new(lanes).unwrap(),
            geometry,
        )
        .unwrap()
    }

    #[test]
    fn minimal_workstream_has_the_complete_semantic_chain() {
        let workstream = AttentionWorkstream::generate(spec(6, 1, 16)).unwrap();
        assert_eq!(workstream.events.len(), 7);
        assert!(matches!(
            workstream.events[0].operation,
            Operation::Boundary {
                edge: RegionEdge::Begin,
                ..
            }
        ));
        assert!(matches!(
            workstream.events[1].operation,
            Operation::QkTile { .. }
        ));
        assert!(matches!(
            workstream.events[2].operation,
            Operation::SegmentSoftmax { .. }
        ));
        assert!(matches!(
            workstream.events[3].operation,
            Operation::PvTile { .. }
        ));
        assert!(matches!(
            workstream.events[4].operation,
            Operation::MergeOnline { .. }
        ));
        assert!(matches!(
            workstream.events[5].operation,
            Operation::Normalize { .. }
        ));
        assert!(matches!(
            workstream.events[6].operation,
            Operation::Boundary {
                edge: RegionEdge::End,
                ..
            }
        ));
        for pair in workstream.events.windows(2).skip(1).take(4) {
            assert!(pair[1].dependencies.contains(&pair[0].id));
        }
    }

    #[test]
    fn all_dependencies_are_backward_across_tail_boundaries() {
        for tokens in [1, 5, 6, 15, 16, 17, 95, 96, 97, 191, 192, 193, 257] {
            let workstream = AttentionWorkstream::generate(spec(tokens, 2, 32)).unwrap();
            workstream.validate().unwrap();
            assert!(workstream.events.iter().all(|event| {
                event
                    .dependencies
                    .iter()
                    .all(|dependency| *dependency < event.id)
            }));
        }
    }

    #[test]
    fn page_tail_is_recorded_without_crossing_kv_end() {
        let requested_queries = token_range(192, 193);
        let geometry = StaticPagedGeometry::cpu_mr6_nr16(
            QueryTileSize::new(96).unwrap(),
            PageSize::new(192).unwrap(),
        )
        .unwrap();
        let input = CausalDenseSpec::new(
            HeadCount::new(1).unwrap(),
            requested_queries,
            TokenIndex::new(193),
            FeatureCount::new(32).unwrap(),
            ValueLaneCount::new(32).unwrap(),
            geometry,
        )
        .unwrap();
        let workstream = AttentionWorkstream::generate(input).unwrap();
        let source_tiles: Vec<_> = workstream
            .events
            .iter()
            .filter_map(|event| match event.operation {
                Operation::QkTile { source_tile, .. } => Some(source_tile),
                _ => None,
            })
            .collect();
        assert!(source_tiles
            .iter()
            .all(|range| range.end().get() <= input.kv_end.get()));
        assert!(source_tiles
            .iter()
            .any(|range| range.start().get() == 192 && range.end().get() == 193));
    }

    #[test]
    fn stable_hash_is_deterministic_and_semantically_sensitive() {
        let left = AttentionWorkstream::generate(spec(97, 2, 32)).unwrap();
        let same = AttentionWorkstream::generate(spec(97, 2, 32)).unwrap();
        let different = AttentionWorkstream::generate(spec(96, 2, 32)).unwrap();
        assert_eq!(left.trace_hash(), same.trace_hash());
        assert_ne!(left.trace_hash(), different.trace_hash());
        assert_eq!(left.trace_hash_hex().len(), 64);
    }

    #[test]
    fn qk_accesses_are_backend_neutral_logical_regions() {
        let input = spec(17, 1, 32);
        let workstream = AttentionWorkstream::generate(input).unwrap();
        let qk = workstream
            .events
            .iter()
            .find_map(|event| match &event.operation {
                Operation::QkTile { .. } => Some(&event.operation),
                _ => None,
            })
            .unwrap();
        let accesses = qk.semantic_accesses(input);
        assert!(matches!(
            accesses[0],
            TensorAccess {
                intent: AccessIntent::Read,
                region: TensorRegion::Query { .. }
            }
        ));
        assert!(matches!(
            accesses[1],
            TensorAccess {
                intent: AccessIntent::Read,
                region: TensorRegion::Key { .. }
            }
        ));
        assert!(matches!(
            accesses[2],
            TensorAccess {
                intent: AccessIntent::Write,
                region: TensorRegion::Scores { .. }
            }
        ));
    }

    #[test]
    fn geometry_rejects_query_panels_that_do_not_tile_query_tiles() {
        assert_eq!(
            StaticPagedGeometry::new(
                QueryTileSize::new(95).unwrap(),
                QueryPanelSize::new(6).unwrap(),
                KeyTileSize::new(16).unwrap(),
                ValueTileSize::new(16).unwrap(),
                PageSize::new(192).unwrap(),
            ),
            Err(WorkstreamError::QueryPanelDoesNotDivideTile)
        );
    }
}
