//! CUDA-specific lowering vocabulary.
//!
//! A semantic tile's identity is stable while its representation-owned layout
//! address may change. Raw CUDA pointers and storage offsets are a later
//! allocation interpretation; they are not layout addresses.

use serde::{Deserialize, Serialize};

use super::{
    AccessIntent, AttentionWorkstream, EventId, HeadIndex, Operation, QueryChunkId, TensorAccess,
    TensorRegion, TokenRange,
};

macro_rules! zero_based_u64_newtype {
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
        pub struct $name(u64);

        impl $name {
            pub const fn new(value: u64) -> Self {
                Self(value)
            }

            pub const fn get(self) -> u64 {
                self.0
            }
        }
    };
}

macro_rules! positive_u64_newtype {
    ($name:ident) => {
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[repr(transparent)]
        pub struct $name(u64);

        impl $name {
            pub const fn new(value: u64) -> Option<Self> {
                if value == 0 {
                    None
                } else {
                    Some(Self(value))
                }
            }

            pub const fn get(self) -> u64 {
                self.0
            }
        }
    };
}

zero_based_u64_newtype!(TileId);

positive_u64_newtype!(ByteCount);
positive_u64_newtype!(AddressCount);
positive_u64_newtype!(NanosecondCount);
positive_u64_newtype!(ResidentBlockCount);
positive_u64_newtype!(ResidentWarpCount);
positive_u64_newtype!(ResidentThreadCount);
positive_u64_newtype!(RegisterCount);
positive_u64_newtype!(WarpLaneCount);
positive_u64_newtype!(ThreadCount);
positive_u64_newtype!(ThreadletLaneCount);
positive_u64_newtype!(MicrotileRowCount);
positive_u64_newtype!(MicrotileColumnCount);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ThreadletShape {
    pub lanes: ThreadletLaneCount,
    pub microtile_rows: MicrotileRowCount,
    pub microtile_columns: MicrotileColumnCount,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadletShapeError {
    WiderThanWarp,
    DoesNotPartitionWarp,
}

impl ThreadletShape {
    pub const fn new(
        lanes: ThreadletLaneCount,
        microtile_rows: MicrotileRowCount,
        microtile_columns: MicrotileColumnCount,
        warp_lanes: WarpLaneCount,
    ) -> Result<Self, ThreadletShapeError> {
        if lanes.get() > warp_lanes.get() {
            return Err(ThreadletShapeError::WiderThanWarp);
        }
        if warp_lanes.get() % lanes.get() != 0 {
            return Err(ThreadletShapeError::DoesNotPartitionWarp);
        }
        Ok(Self {
            lanes,
            microtile_rows,
            microtile_columns,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileAddress<A> {
    first: A,
    count: AddressCount,
}

impl<A> TileAddress<A> {
    pub const fn new(first: A, count: AddressCount) -> Self {
        Self { first, count }
    }

    pub const fn first(&self) -> &A {
        &self.first
    }

    pub const fn count(&self) -> AddressCount {
        self.count
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileBinding<A> {
    tile: TileId,
    address: TileAddress<A>,
}

impl<A> TileBinding<A> {
    pub const fn new(tile: TileId, address: TileAddress<A>) -> Self {
        Self { tile, address }
    }

    pub const fn tile(&self) -> TileId {
        self.tile
    }

    pub const fn address(&self) -> &TileAddress<A> {
        &self.address
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SmLimits {
    pub resident_block_limit: ResidentBlockCount,
    pub resident_warp_limit: ResidentWarpCount,
    pub resident_thread_limit: ResidentThreadCount,
    pub register_file: RegisterCount,
    pub shared_memory: ByteCount,
    pub warp_lanes: WarpLaneCount,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KernelResources {
    pub threads_per_block: ThreadCount,
    pub registers_per_thread: RegisterCount,
    pub shared_bytes_per_block: ByteCount,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Occupancy {
    resident_blocks: ResidentBlockCount,
    resident_warps: ResidentWarpCount,
    warp_limit: ResidentWarpCount,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OccupancyError {
    KernelCannotReside,
    ArithmeticOverflow,
}

impl SmLimits {
    /// Analytic resource bound. The CUDA occupancy API remains authoritative
    /// because register/shared-memory allocation granularities are architecture
    /// and compiled-kernel dependent.
    pub fn occupancy(self, kernel: KernelResources) -> Result<Occupancy, OccupancyError> {
        let warps_per_block = kernel
            .threads_per_block
            .get()
            .div_ceil(self.warp_lanes.get());
        let registers_per_block = kernel
            .threads_per_block
            .get()
            .checked_mul(kernel.registers_per_thread.get())
            .ok_or(OccupancyError::ArithmeticOverflow)?;

        let by_blocks = self.resident_block_limit.get();
        let by_threads = self.resident_thread_limit.get() / kernel.threads_per_block.get();
        let by_warps = self.resident_warp_limit.get() / warps_per_block;
        let by_registers = self.register_file.get() / registers_per_block;
        let by_shared = self.shared_memory.get() / kernel.shared_bytes_per_block.get();
        let blocks = by_blocks
            .min(by_threads)
            .min(by_warps)
            .min(by_registers)
            .min(by_shared);
        let resident_blocks =
            ResidentBlockCount::new(blocks).ok_or(OccupancyError::KernelCannotReside)?;
        let resident_warps = ResidentWarpCount::new(blocks * warps_per_block)
            .ok_or(OccupancyError::KernelCannotReside)?;
        Ok(Occupancy {
            resident_blocks,
            resident_warps,
            warp_limit: self.resident_warp_limit,
        })
    }
}

impl Occupancy {
    pub const fn resident_blocks(self) -> ResidentBlockCount {
        self.resident_blocks
    }

    pub const fn resident_warps(self) -> ResidentWarpCount {
        self.resident_warps
    }

    pub const fn warp_occupancy_numerator(self) -> u64 {
        self.resident_warps.get()
    }

    pub const fn warp_occupancy_denominator(self) -> u64 {
        self.warp_limit.get()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FeedPath {
    HostToDevice,
    DeviceToHost,
    DeviceMemoryToL2,
    L2ToSm,
    SharedMemoryToRegisters,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FeedObservation {
    pub path: FeedPath,
    pub bytes: ByteCount,
    pub elapsed: NanosecondCount,
}

impl FeedObservation {
    pub const fn new(path: FeedPath, bytes: ByteCount, elapsed: NanosecondCount) -> Self {
        Self {
            path,
            bytes,
            elapsed,
        }
    }

    /// Decimal GB/s. Numerically, one byte/ns equals one GB/s.
    pub fn gigabytes_per_second(self) -> f64 {
        self.bytes.get() as f64 / self.elapsed.get() as f64
    }
}

zero_based_u64_newtype!(CudaDispatchId);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PseudoKernel {
    QkPage {
        head: HeadIndex,
        chunk: QueryChunkId,
        source_page: TokenRange,
    },
    SegmentSoftmax {
        head: HeadIndex,
        chunk: QueryChunkId,
        source_page: TokenRange,
    },
    PvPage {
        head: HeadIndex,
        chunk: QueryChunkId,
        source_page: TokenRange,
    },
    MergeOnline {
        head: HeadIndex,
        chunk: QueryChunkId,
        source_page: TokenRange,
    },
    Normalize {
        head: HeadIndex,
        chunk: QueryChunkId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ThreadletPolicy {
    pub qk: ThreadletShape,
    pub pv: ThreadletShape,
    pub elementwise: ThreadletShape,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPseudoDispatch {
    pub id: CudaDispatchId,
    pub dependencies: Box<[CudaDispatchId]>,
    pub kernel: PseudoKernel,
    pub threadlet: ThreadletShape,
    pub source_events: Box<[EventId]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPseudoWorkstream {
    pub dispatches: Box<[CudaPseudoDispatch]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddressedTileAccess<A> {
    pub event: EventId,
    pub intent: AccessIntent,
    pub semantic_region: TensorRegion,
    /// One semantic region may cross several physical layout tiles.
    pub tiles: Box<[TileBinding<A>]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddressedPseudoDispatch<A> {
    pub dispatch: CudaDispatchId,
    pub accesses: Box<[AddressedTileAccess<A>]>,
}

impl CudaPseudoWorkstream {
    /// Coalesces consecutive micro-operations with the same page-level CUDA
    /// kernel key. Dependencies internal to one dispatch disappear; all other
    /// event dependencies are lifted to dispatch dependencies.
    pub fn lower(workstream: &AttentionWorkstream, policy: ThreadletPolicy) -> Self {
        struct Builder {
            kernel: PseudoKernel,
            threadlet: ThreadletShape,
            source_events: Vec<EventId>,
            dependencies: Vec<CudaDispatchId>,
        }

        let mut builders: Vec<Builder> = Vec::new();
        let mut event_to_dispatch = vec![None; workstream.events.len()];

        for event in workstream.events.iter() {
            let Some((kernel, threadlet)) = pseudo_kernel(&event.operation, policy) else {
                continue;
            };
            let can_join_previous = builders
                .last()
                .is_some_and(|previous| previous.kernel == kernel);
            let dispatch_index = if can_join_previous {
                builders.len() - 1
            } else {
                builders.push(Builder {
                    kernel,
                    threadlet,
                    source_events: Vec::new(),
                    dependencies: Vec::new(),
                });
                builders.len() - 1
            };
            builders[dispatch_index].source_events.push(event.id);
            event_to_dispatch[event.id.get() as usize] =
                Some(CudaDispatchId::new(dispatch_index as u64));
        }

        for event in workstream.events.iter() {
            let Some(dispatch) = event_to_dispatch[event.id.get() as usize] else {
                continue;
            };
            for dependency in event.dependencies.iter().copied() {
                let Some(dependency_dispatch) = event_to_dispatch[dependency.get() as usize] else {
                    continue;
                };
                if dependency_dispatch != dispatch {
                    builders[dispatch.get() as usize]
                        .dependencies
                        .push(dependency_dispatch);
                }
            }
        }

        let dispatches = builders
            .into_iter()
            .enumerate()
            .map(|(index, mut builder)| {
                builder.dependencies.sort_unstable();
                builder.dependencies.dedup();
                CudaPseudoDispatch {
                    id: CudaDispatchId::new(index as u64),
                    dependencies: builder.dependencies.into_boxed_slice(),
                    kernel: builder.kernel,
                    threadlet: builder.threadlet,
                    source_events: builder.source_events.into_boxed_slice(),
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { dispatches }
    }

    /// Resolve logical regions only at the CUDA boundary. The callback may
    /// return multiple `(TileId, TileAddress)` pairs for a region that crosses
    /// physical layout tiles.
    pub fn address_dispatch<A>(
        &self,
        workstream: &AttentionWorkstream,
        dispatch: CudaDispatchId,
        mut resolve: impl FnMut(&TensorAccess) -> Box<[TileBinding<A>]>,
    ) -> AddressedPseudoDispatch<A> {
        let dispatch_plan = &self.dispatches[dispatch.get() as usize];
        let mut accesses = Vec::new();
        for event_id in dispatch_plan.source_events.iter().copied() {
            let event = &workstream.events[event_id.get() as usize];
            for semantic in event.operation.semantic_accesses(workstream.spec) {
                let tiles = resolve(&semantic);
                accesses.push(AddressedTileAccess {
                    event: event_id,
                    intent: semantic.intent,
                    semantic_region: semantic.region,
                    tiles,
                });
            }
        }
        AddressedPseudoDispatch {
            dispatch,
            accesses: accesses.into_boxed_slice(),
        }
    }
}

fn pseudo_kernel(
    operation: &Operation,
    policy: ThreadletPolicy,
) -> Option<(PseudoKernel, ThreadletShape)> {
    match *operation {
        Operation::Boundary { .. } => None,
        Operation::QkTile {
            head,
            chunk,
            source_page,
            ..
        } => Some((
            PseudoKernel::QkPage {
                head,
                chunk: chunk.id,
                source_page,
            },
            policy.qk,
        )),
        Operation::SegmentSoftmax {
            head,
            chunk,
            source_page,
            ..
        } => Some((
            PseudoKernel::SegmentSoftmax {
                head,
                chunk: chunk.id,
                source_page,
            },
            policy.elementwise,
        )),
        Operation::PvTile {
            head,
            chunk,
            source_page,
            ..
        } => Some((
            PseudoKernel::PvPage {
                head,
                chunk: chunk.id,
                source_page,
            },
            policy.pv,
        )),
        Operation::MergeOnline {
            head,
            chunk,
            source_page,
        } => Some((
            PseudoKernel::MergeOnline {
                head,
                chunk: chunk.id,
                source_page,
            },
            policy.elementwise,
        )),
        Operation::Normalize { head, chunk } => Some((
            PseudoKernel::Normalize {
                head,
                chunk: chunk.id,
            },
            policy.elementwise,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_workstream::{
        CausalDenseSpec, FeatureCount, HeadCount, PageSize, QueryTileSize, StaticPagedGeometry,
        TokenIndex, TokenRange, ValueLaneCount,
    };
    use numerical_layout::StaticPagedAddress;

    fn threadlet(rows: u64, columns: u64) -> ThreadletShape {
        ThreadletShape::new(
            ThreadletLaneCount::new(16).unwrap(),
            MicrotileRowCount::new(rows).unwrap(),
            MicrotileColumnCount::new(columns).unwrap(),
            WarpLaneCount::new(32).unwrap(),
        )
        .unwrap()
    }

    fn policy() -> ThreadletPolicy {
        ThreadletPolicy {
            qk: threadlet(6, 16),
            pv: threadlet(6, 16),
            elementwise: threadlet(1, 16),
        }
    }

    fn tiny_workstream() -> AttentionWorkstream {
        AttentionWorkstream::generate(
            CausalDenseSpec::new(
                HeadCount::new(1).unwrap(),
                TokenRange::new(TokenIndex::new(26), TokenIndex::new(32)).unwrap(),
                TokenIndex::new(32),
                FeatureCount::new(32).unwrap(),
                ValueLaneCount::new(32).unwrap(),
                StaticPagedGeometry::cpu_mr6_nr16(
                    QueryTileSize::new(96).unwrap(),
                    PageSize::new(32).unwrap(),
                )
                .unwrap(),
            )
            .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn tile_identity_is_independent_of_its_current_address() {
        let tile = TileId::new(7);
        let first = TileBinding::new(
            tile,
            TileAddress::new(
                StaticPagedAddress {
                    page: 2,
                    inner: (3_usize, 4_usize),
                },
                AddressCount::new(128).unwrap(),
            ),
        );
        let moved = TileBinding::new(
            tile,
            TileAddress::new(
                StaticPagedAddress {
                    page: 9,
                    inner: (3_usize, 4_usize),
                },
                AddressCount::new(128).unwrap(),
            ),
        );

        assert_eq!(first.tile(), moved.tile());
        assert_ne!(first.address(), moved.address());
    }

    #[test]
    fn tile_address_retains_the_representation_owned_address() {
        let first = StaticPagedAddress {
            page: 3,
            inner: (5_usize, 8_usize),
        };
        let address = TileAddress::new(first.clone(), AddressCount::new(16).unwrap());

        assert_eq!(
            address.first(),
            &StaticPagedAddress {
                page: 3,
                inner: (5, 8)
            }
        );
        assert_eq!(address.count().get(), 16);
    }

    #[test]
    fn occupancy_is_the_minimum_of_all_machine_resource_bounds() {
        let machine = SmLimits {
            resident_block_limit: ResidentBlockCount::new(16).unwrap(),
            resident_warp_limit: ResidentWarpCount::new(48).unwrap(),
            resident_thread_limit: ResidentThreadCount::new(1536).unwrap(),
            register_file: RegisterCount::new(65_536).unwrap(),
            shared_memory: ByteCount::new(102_400).unwrap(),
            warp_lanes: WarpLaneCount::new(32).unwrap(),
        };
        let kernel = KernelResources {
            threads_per_block: ThreadCount::new(256).unwrap(),
            registers_per_thread: RegisterCount::new(64).unwrap(),
            shared_bytes_per_block: ByteCount::new(32 * 1024).unwrap(),
        };

        let occupancy = machine.occupancy(kernel).unwrap();

        assert_eq!(occupancy.resident_blocks().get(), 3);
        assert_eq!(occupancy.resident_warps().get(), 24);
        assert_eq!(occupancy.warp_occupancy_numerator(), 24);
        assert_eq!(occupancy.warp_occupancy_denominator(), 48);
    }

    #[test]
    fn feed_rate_keeps_path_and_observation_together() {
        let rate = FeedObservation::new(
            FeedPath::DeviceMemoryToL2,
            ByteCount::new(360_000_000).unwrap(),
            NanosecondCount::new(2_000_000).unwrap(),
        );

        assert_eq!(rate.gigabytes_per_second(), 180.0);
    }

    #[test]
    fn page_micro_operations_coalesce_to_five_cuda_dispatches() {
        let workstream = tiny_workstream();
        let cuda = CudaPseudoWorkstream::lower(&workstream, policy());

        assert_eq!(cuda.dispatches.len(), 5);
        assert!(matches!(
            cuda.dispatches[0].kernel,
            PseudoKernel::QkPage { .. }
        ));
        assert!(cuda.dispatches[0].source_events.len() > 1);
        assert_eq!(
            cuda.dispatches[4].dependencies.as_ref(),
            &[CudaDispatchId::new(3)]
        );
    }

    #[test]
    fn addressing_pairs_each_semantic_access_with_tile_ids_and_addresses() {
        let workstream = tiny_workstream();
        let cuda = CudaPseudoWorkstream::lower(&workstream, policy());
        let mut next_tile = 0;
        let addressed = cuda.address_dispatch(&workstream, CudaDispatchId::new(0), |_semantic| {
            let tile = TileId::new(next_tile);
            next_tile += 1;
            Box::new([TileBinding::new(
                tile,
                TileAddress::new(
                    StaticPagedAddress {
                        page: 0,
                        inner: (tile.get() as usize, 0_usize),
                    },
                    AddressCount::new(256).unwrap(),
                ),
            )])
        });

        assert_eq!(
            addressed.accesses.len(),
            cuda.dispatches[0].source_events.len() * 3
        );
        assert_eq!(addressed.accesses[0].tiles[0].tile(), TileId::new(0));
        assert_eq!(
            addressed.accesses.last().unwrap().tiles[0].tile(),
            TileId::new(addressed.accesses.len() as u64 - 1)
        );
    }
}
