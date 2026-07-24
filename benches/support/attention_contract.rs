use serde_json::{json, Value};
use sparsest_ninja_model_trainer::keccak::sha3_256;
use sparsest_ninja_model_trainer::sampling::{
    domain::{TokenAttentionTopology, TokenAttentionValues},
    ExperimentSeed,
};
use sparsest_ninja_model_trainer::streaming_sink_attention::scalar_streaming_sink_attention;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const CONTRACT_SCHEMA: &str = "nightroad/attention-benchmark-contract/v1";
pub const SCHEDULE_ROOT_HEX: &str =
    "dc1a0053ea4e14f4982b6c953a91ced397f2968b4f7668b81a977d23a7c97731";
pub const SCHEDULE_DOMAIN: &str = "token-attention/topology";
pub const SCHEDULE_LOGICAL_OBJECT: u64 = 0x6170_7065_6e64_0001;
pub const FIXTURE_ROOT_HEX: &str =
    "023796389073278688a16840f35181da6c29a227b59ec50ff420a19e5286c889";

/// Identity of the code that produced a measurement.
///
/// `build.rs` already exports both of these; the trainer prints them in its run
/// headers but the benchmark contract did not record them, so a timing could
/// not be tied back to the tree that produced it.
pub struct BuildIdentity {
    /// `<short-commit>-<clean|dirty|nogit>`.
    pub code_version: &'static str,
    /// SHA3-256 over the effective build inputs.
    pub source_sha3_256: &'static str,
}

impl BuildIdentity {
    pub fn current() -> Self {
        Self {
            code_version: env!("CODE_VERSION"),
            source_sha3_256: env!("SOURCE_SHA3_256"),
        }
    }
}

/// Which kernel path actually executed.
///
/// The attention kernels select AVX2 at runtime in several places. The
/// vectorized `exp` is a polynomial approximation, not libm `expf`, so the
/// vector and scalar paths do not agree bit-for-bit. A timing is therefore not
/// reproducible unless the path that ran is recorded alongside it.
pub struct IsaPath {
    pub avx2: bool,
    pub fma: bool,
    pub taken: &'static str,
}

impl IsaPath {
    #[cfg(target_arch = "x86_64")]
    pub fn detect() -> Self {
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        let fma = std::arch::is_x86_feature_detected!("fma");
        Self {
            avx2,
            fma,
            taken: if avx2 && fma { "avx2+fma" } else { "scalar" },
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn detect() -> Self {
        Self {
            avx2: false,
            fma: false,
            taken: "scalar",
        }
    }
}

/// Identity of an external baseline.
///
/// A `backend` name alone is not an arm definition. Fused attention dispatch in
/// external libraries is conditional on head dimension, sequence length and
/// build flags, so the kernel requested and the kernel executed can differ, and
/// two honest measurements against "the same" backend can disagree.
pub struct BaselineIdentity<'a> {
    pub library: &'a str,
    pub commit: &'a str,
    pub build_flags: &'a str,
    /// What actually ran, not what was requested.
    pub dispatched_kernel: &'a str,
    pub threads: usize,
}

pub struct TokenAttentionFixture {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

pub fn token_attention_fixture(tokens: usize, heads: usize, lanes: usize) -> TokenAttentionFixture {
    let root = ExperimentSeed::from_hex(FIXTURE_ROOT_HEX).expect("recorded Q/K/V fixture root");
    let mut values = root.stream::<TokenAttentionValues>(0);
    let mut draw = || {
        (0..tokens * heads * lanes)
            .map(|_| values.next_normal())
            .collect::<Vec<_>>()
    };
    TokenAttentionFixture {
        q: draw(),
        k: draw(),
        v: draw(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppendSchedule {
    pub name: &'static str,
    pub chunks: Vec<usize>,
}

impl AppendSchedule {
    pub fn total_tokens(&self) -> usize {
        self.chunks.iter().sum()
    }

    pub fn sha3_256(&self) -> String {
        let mut encoded = Vec::with_capacity(self.chunks.len() * size_of::<u64>());
        for &chunk in &self.chunks {
            encoded.extend_from_slice(&(chunk as u64).to_le_bytes());
        }
        hex(sha3_256(&encoded))
    }
}

pub fn append_schedules(total_tokens: usize) -> BTreeMap<&'static str, AppendSchedule> {
    assert!(total_tokens > 0);
    let root = ExperimentSeed::from_hex(SCHEDULE_ROOT_HEX).expect("recorded schedule root");
    let mut stream = root.stream::<TokenAttentionTopology>(SCHEDULE_LOGICAL_OBJECT);
    let mut remaining = total_tokens;
    let mut random_chunks = Vec::new();
    while remaining > 0 {
        let upper = remaining.min(100);
        let chunk = 1 + stream.uniform_below(upper as u64) as usize;
        random_chunks.push(chunk);
        remaining -= chunk;
    }

    [
        (
            "all",
            AppendSchedule {
                name: "all",
                chunks: vec![total_tokens],
            },
        ),
        (
            "one",
            AppendSchedule {
                name: "one",
                chunks: vec![1; total_tokens],
            },
        ),
        (
            "random_1_100",
            AppendSchedule {
                name: "random_1_100",
                chunks: random_chunks,
            },
        ),
    ]
    .into_iter()
    .collect()
}

pub fn schedules_contract(total_tokens: usize) -> Value {
    let schedules = append_schedules(total_tokens);
    json!({
        "schema": CONTRACT_SCHEMA,
        "kind": "append_schedules",
        "root": SCHEDULE_ROOT_HEX,
        "root_source": "Ubuntu-26.04 /dev/urandom, 2026-07-24",
        "domain": SCHEDULE_DOMAIN,
        "logical_object": SCHEDULE_LOGICAL_OBJECT,
        "total_tokens": total_tokens,
        "schedules": schedules.values().map(|schedule| json!({
            "name": schedule.name,
            "chunks": schedule.chunks,
            "chunk_count": schedule.chunks.len(),
            "sha3_256_le_u64_chunks": schedule.sha3_256(),
        })).collect::<Vec<_>>(),
    })
}

pub fn write_schedule_jsonl(path: &Path, total_tokens: usize) -> std::io::Result<()> {
    let mut output = BufWriter::new(File::create(path)?);
    for schedule in append_schedules(total_tokens).values() {
        for (chunk_index, &chunk_tokens) in schedule.chunks.iter().enumerate() {
            serde_json::to_writer(
                &mut output,
                &json!({
                    "schema": CONTRACT_SCHEMA,
                    "kind": "extension",
                    "schedule": schedule.name,
                    "chunk_index": chunk_index,
                    "chunk_tokens": chunk_tokens,
                    "total_tokens": total_tokens,
                    "root": SCHEDULE_ROOT_HEX,
                    "domain": SCHEDULE_DOMAIN,
                    "logical_object": SCHEDULE_LOGICAL_OBJECT,
                    "schedule_sha3_256": schedule.sha3_256(),
                }),
            )?;
            output.write_all(b"\n")?;
        }
    }
    output.flush()
}

pub fn write_fixture_bundle(
    directory: &Path,
    tokens: usize,
    heads: usize,
    lanes: usize,
    sinks: usize,
    window: usize,
) -> std::io::Result<Value> {
    if heads != 1 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "matched reference fixture currently requires one external head",
        ));
    }
    std::fs::create_dir_all(directory)?;
    let fixture = token_attention_fixture(tokens, heads, lanes);
    let write_f32 = |name: &str, values: &[f32]| -> std::io::Result<String> {
        let mut bytes = Vec::with_capacity(values.len() * size_of::<f32>());
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(directory.join(name), &bytes)?;
        Ok(hex(sha3_256(&bytes)))
    };
    let q_hash = write_f32("q.f32le", &fixture.q)?;
    let k_hash = write_f32("k.f32le", &fixture.k)?;
    let v_hash = write_f32("v.f32le", &fixture.v)?;
    let mut expected = vec![0.0; tokens * lanes];
    scalar_streaming_sink_attention(
        &fixture.q,
        &fixture.k,
        &fixture.v,
        tokens,
        lanes,
        sinks,
        window,
        &mut expected,
    );
    let expected_hash = write_f32("expected.f32le", &expected)?;
    let mut mask = Vec::with_capacity(tokens * tokens);
    for target in 0..tokens {
        mask.extend((0..tokens).map(|source| u8::from(attends(target, source, sinks, window))));
    }
    std::fs::write(directory.join("mask.u8"), &mask)?;
    let metadata = json!({
        "schema": CONTRACT_SCHEMA,
        "kind": "matched_fixture",
        "root": FIXTURE_ROOT_HEX,
        "root_source": "Ubuntu-26.04 /dev/urandom, 2026-07-24",
        "domain": "token-attention/values",
        "logical_object": 0,
        "tokens": tokens,
        "heads_external": heads,
        "dk": lanes,
        "dv": lanes,
        "sinks": sinks,
        "window": window,
        "mask_order": "target_major_then_source",
        "files": {
            "q.f32le": q_hash,
            "k.f32le": k_hash,
            "v.f32le": v_hash,
            "mask.u8": hex(sha3_256(&mask)),
            "expected.f32le": expected_hash,
        },
    });
    std::fs::write(
        directory.join("fixture.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    Ok(metadata)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraversalContract {
    Dense,
    MaskScanned,
    Indexed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkCounters {
    pub logical_edges: u64,
    pub score_slots_evaluated: u64,
    pub mask_cells_scanned: u64,
    pub candidate_rectangles: u64,
    pub skipped_rectangles: u64,
}

#[inline]
fn attends(target: usize, source: usize, sinks: usize, window: usize) -> bool {
    source <= target && (source < sinks || source >= (target + 1).saturating_sub(window))
}

fn key_blocks_for_query_tile<const QUERY_TILE: usize, const KEY_TILE: usize>(
    block_row: usize,
    kv_end: usize,
    sinks: usize,
    window: usize,
) -> Vec<usize> {
    let first_target = block_row * QUERY_TILE;
    let last_target = (first_target + QUERY_TILE).min(kv_end).saturating_sub(1);
    let sink_end = sinks.min(kv_end).min(last_target + 1);
    let recent_start = (first_target + 1).saturating_sub(window);
    let mut blocks = BTreeSet::new();
    for (start, end) in [(0, sink_end), (recent_start.max(sink_end), last_target + 1)] {
        if start < end {
            blocks.extend(start / KEY_TILE..=(end - 1) / KEY_TILE);
        }
    }
    blocks.into_iter().collect()
}

fn scan_rectangle(
    first_target: usize,
    end_target: usize,
    first_source: usize,
    end_source: usize,
    sinks: usize,
    window: usize,
) -> (u64, bool) {
    let mut checks = 0;
    for target in first_target..end_target {
        for source in first_source..end_source {
            checks += 1;
            if attends(target, source, sinks, window) {
                return (checks, true);
            }
        }
    }
    (checks, false)
}

/// Mirrors the current flat kernel's two execution paths without executing QK/PV:
/// sub-query-tile ranges score only live cells, while tiled ranges issue dense
/// GEMMs over every selected query-by-key rectangle.
pub fn flat_schedule_work<const QUERY_TILE: usize, const KEY_TILE: usize>(
    traversal: TraversalContract,
    schedule: &AppendSchedule,
    sinks: usize,
    window: usize,
) -> WorkCounters {
    let total_tokens = schedule.total_tokens();
    let logical_edges = (0..total_tokens)
        .map(|target| {
            (0..=target)
                .filter(|&source| attends(target, source, sinks, window))
                .count() as u64
        })
        .sum();
    let mut result = WorkCounters {
        logical_edges,
        ..WorkCounters::default()
    };
    let mut first_target = 0;

    for &chunk in &schedule.chunks {
        let end_target = first_target + chunk;
        if chunk < QUERY_TILE {
            for target in first_target..end_target {
                let all_blocks = 0..end_target.div_ceil(KEY_TILE);
                let blocks: Vec<_> = match traversal {
                    TraversalContract::Dense | TraversalContract::MaskScanned => {
                        all_blocks.collect()
                    }
                    TraversalContract::Indexed => {
                        key_blocks_for_query_tile::<QUERY_TILE, KEY_TILE>(
                            target / QUERY_TILE,
                            end_target,
                            sinks,
                            window,
                        )
                    }
                };
                for block in blocks {
                    let source_start = block * KEY_TILE;
                    let source_end = (source_start + KEY_TILE).min(end_target);
                    result.candidate_rectangles += 1;
                    if traversal == TraversalContract::MaskScanned {
                        let (checks, live) = scan_rectangle(
                            target,
                            target + 1,
                            source_start,
                            source_end,
                            sinks,
                            window,
                        );
                        result.mask_cells_scanned += checks;
                        if !live {
                            result.skipped_rectangles += 1;
                            continue;
                        }
                    }
                    for source in source_start..source_end {
                        result.mask_cells_scanned += 1;
                        if attends(target, source, sinks, window) {
                            result.score_slots_evaluated += 1;
                        }
                    }
                }
            }
        } else {
            let first_block_row = first_target / QUERY_TILE;
            let end_block_row = end_target.div_ceil(QUERY_TILE);
            for block_row in first_block_row..end_block_row {
                let active_first = first_target.max(block_row * QUERY_TILE);
                let active_end = end_target.min((block_row + 1) * QUERY_TILE);
                let all_blocks = 0..end_target.div_ceil(KEY_TILE);
                let blocks: Vec<_> = match traversal {
                    TraversalContract::Dense | TraversalContract::MaskScanned => {
                        all_blocks.collect()
                    }
                    TraversalContract::Indexed => {
                        key_blocks_for_query_tile::<QUERY_TILE, KEY_TILE>(
                            block_row, end_target, sinks, window,
                        )
                    }
                };
                for block in blocks {
                    let source_start = block * KEY_TILE;
                    let source_end = (source_start + KEY_TILE).min(end_target);
                    result.candidate_rectangles += 1;
                    if traversal == TraversalContract::MaskScanned {
                        let (checks, live) = scan_rectangle(
                            active_first,
                            active_end,
                            source_start,
                            source_end,
                            sinks,
                            window,
                        );
                        result.mask_cells_scanned += checks;
                        if !live {
                            result.skipped_rectangles += 1;
                            continue;
                        }
                    }
                    let rectangle =
                        ((active_end - active_first) * (source_end - source_start)) as u64;
                    result.score_slots_evaluated += rectangle;
                    result.mask_cells_scanned += rectangle;
                }
            }
        }
        first_target = end_target;
    }
    assert_eq!(first_target, total_tokens);
    result
}

pub fn layout_schedule_work<const QUERY_TILE: usize, const PAGE: usize>(
    traversal: TraversalContract,
    schedule: &AppendSchedule,
    sinks: usize,
    window: usize,
) -> WorkCounters {
    let total_tokens = schedule.total_tokens();
    let logical_edges = (0..total_tokens)
        .map(|target| {
            (0..=target)
                .filter(|&source| attends(target, source, sinks, window))
                .count() as u64
        })
        .sum();
    let mut result = WorkCounters {
        logical_edges,
        ..WorkCounters::default()
    };
    let mut schedule_start = 0;
    for &chunk in &schedule.chunks {
        let kv_end = schedule_start + chunk;
        let mut query_start = schedule_start;
        while query_start < kv_end {
            let query_end = kv_end
                .min((query_start / QUERY_TILE + 1) * QUERY_TILE)
                .min((query_start / PAGE + 1) * PAGE);
            let occupied = kv_end.div_ceil(PAGE);
            let all_pages = 0..occupied;
            let pages: Vec<_> = match traversal {
                TraversalContract::Dense | TraversalContract::MaskScanned => all_pages.collect(),
                TraversalContract::Indexed => key_blocks_for_query_tile::<QUERY_TILE, PAGE>(
                    query_start / QUERY_TILE,
                    kv_end,
                    sinks,
                    window,
                ),
            };
            for page in pages {
                let source_start = page * PAGE;
                let source_end = (source_start + PAGE).min(kv_end);
                if source_start >= source_end {
                    continue;
                }
                result.candidate_rectangles += 1;
                if traversal == TraversalContract::MaskScanned {
                    let (checks, live) = scan_rectangle(
                        query_start,
                        query_end,
                        source_start,
                        source_end,
                        sinks,
                        window,
                    );
                    result.mask_cells_scanned += checks;
                    if !live {
                        result.skipped_rectangles += 1;
                        continue;
                    }
                }
                let rectangle = ((query_end - query_start) * (source_end - source_start)) as u64;
                result.score_slots_evaluated += rectangle;
                result.mask_cells_scanned += rectangle;
            }
            query_start = query_end;
        }
        schedule_start = kv_end;
    }
    assert_eq!(schedule_start, total_tokens);
    result
}

#[derive(Clone, Debug)]
pub struct CaseContract<'a> {
    pub case_id: &'a str,
    pub phase: &'a str,
    pub backend: &'a str,
    pub backend_status: &'a str,
    pub operand_hierarchy: &'a str,
    pub q_orientation: &'a str,
    pub k_orientation: &'a str,
    pub v_orientation: &'a str,
    pub support_kind: &'a str,
    pub schedule: &'a AppendSchedule,
    pub tokens: usize,
    pub heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub query_tile: usize,
    pub key_tile: usize,
    pub page_tokens: usize,
    pub valid_tokens_last_page: usize,
    pub tail_policy: &'a str,
    pub kv_span_policy: &'a str,
    pub threads: usize,
    pub backend_threading: &'a str,
    pub affinity: &'a str,
    pub work: WorkCounters,
    pub append_q_bytes: Option<u64>,
    pub append_k_bytes: Option<u64>,
    pub append_v_bytes: Option<u64>,
    pub packed_bytes: Option<u64>,
    pub pages_concatenated: Option<u64>,
}

impl CaseContract<'_> {
    pub fn to_json(&self) -> Value {
        let build = BuildIdentity::current();
        let isa = IsaPath::detect();
        // Built in two steps on purpose: this object is already at the `json!`
        // macro recursion ceiling, so provenance is inserted rather than
        // appended to the literal.
        let mut value = json!({
            "schema": CONTRACT_SCHEMA,
            "kind": "criterion_case",
            "case_id": self.case_id,
            "phase": self.phase,
            "backend": self.backend,
            "backend_status": self.backend_status,
            "operand_hierarchy": self.operand_hierarchy,
            "q_orientation": self.q_orientation,
            "k_orientation": self.k_orientation,
            "v_orientation": self.v_orientation,
            "support_kind": self.support_kind,
            "schedule": self.schedule.name,
            "schedule_sha3_256": self.schedule.sha3_256(),
            "tokens": self.tokens,
            "heads_external": self.heads,
            "dk": self.dk,
            "dv": self.dv,
            "query_tile": self.query_tile,
            "key_tile": self.key_tile,
            "page_tokens": self.page_tokens,
            "valid_tokens_last_page": self.valid_tokens_last_page,
            "tail_policy": self.tail_policy,
            "kv_span_policy": self.kv_span_policy,
            "threads": self.threads,
            "backend_threading": self.backend_threading,
            "affinity": self.affinity,
            "logical_edges": self.work.logical_edges,
            "physical_score_slots": self.work.score_slots_evaluated,
            "score_slots_evaluated": self.work.score_slots_evaluated,
            "mask_cells_scanned": self.work.mask_cells_scanned,
            "candidate_rectangles": self.work.candidate_rectangles,
            "skipped_rectangles": self.work.skipped_rectangles,
            "append_q_bytes": self.append_q_bytes,
            "append_k_bytes": self.append_k_bytes,
            "append_v_bytes": self.append_v_bytes,
            "packed_bytes": self.packed_bytes,
            "pages_concatenated": self.pages_concatenated,
        });
        if let Some(map) = value.as_object_mut() {
            map.insert("code_version".into(), json!(build.code_version));
            map.insert("source_sha3_256".into(), json!(build.source_sha3_256));
            map.insert("isa_path".into(), json!(isa.taken));
            map.insert("isa_avx2".into(), json!(isa.avx2));
            map.insert("isa_fma".into(), json!(isa.fma));
        }
        value
    }
}

/// An explicit measured-versus-baseline pair.
///
/// Cases are emitted independently, so without this a reader has to guess which
/// rows pair up. That is how one kernel becomes two different percentages
/// against two different baselines with nothing recorded to tell them apart.
pub struct ComparisonArm<'a> {
    pub comparison_id: &'a str,
    pub measured_case_id: &'a str,
    pub baseline_case_id: &'a str,
    pub baseline: BaselineIdentity<'a>,
    pub measured_median_ns: f64,
    pub baseline_median_ns: f64,
}

impl ComparisonArm<'_> {
    /// Positive means the measured arm is faster than the baseline.
    pub fn speedup_pct(&self) -> f64 {
        (self.baseline_median_ns - self.measured_median_ns) / self.baseline_median_ns * 100.0
    }

    pub fn to_json(&self) -> Value {
        let build = BuildIdentity::current();
        let isa = IsaPath::detect();
        json!({
            "schema": CONTRACT_SCHEMA,
            "kind": "comparison_arm",
            "comparison_id": self.comparison_id,
            "measured_case_id": self.measured_case_id,
            "baseline_case_id": self.baseline_case_id,
            "baseline_library": self.baseline.library,
            "baseline_commit": self.baseline.commit,
            "baseline_build_flags": self.baseline.build_flags,
            "baseline_dispatched_kernel": self.baseline.dispatched_kernel,
            "baseline_threads": self.baseline.threads,
            "measured_median_ns": self.measured_median_ns,
            "baseline_median_ns": self.baseline_median_ns,
            "speedup_pct": self.speedup_pct(),
            "code_version": build.code_version,
            "source_sha3_256": build.source_sha3_256,
            "isa_path": isa.taken,
        })
    }
}

pub struct Manifest {
    output: Option<BufWriter<File>>,
}

impl Manifest {
    pub fn from_env() -> std::io::Result<Self> {
        let output = std::env::var_os("SPARSE_BENCH_MANIFEST_JSONL")
            .map(File::create)
            .transpose()?
            .map(BufWriter::new);
        Ok(Self { output })
    }

    pub fn write(&mut self, value: &Value) -> std::io::Result<()> {
        if let Some(output) = &mut self.output {
            serde_json::to_writer(&mut *output, value)?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
        Ok(())
    }
}

fn hex(bytes: [u8; 32]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(64);
    for byte in bytes {
        encoded.push(DIGITS[usize::from(byte >> 4)] as char);
        encoded.push(DIGITS[usize::from(byte & 0x0f)] as char);
    }
    encoded
}
