#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = "nightroad/llama-ggml-schedule-replay/v2"
COMPARISON_KEY_SCHEMA = "nightroad/cpu-attention-comparison-key/v1"


def sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_chunks(path: Path, schedule: str, tokens: int) -> tuple[list[int], str]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [record for record in records if record.get("schedule") == schedule]
    selected.sort(key=lambda record: record["chunk_index"])
    if not selected:
        raise ValueError(f"{path} contains no {schedule!r} schedule")
    if any(record.get("total_tokens") != tokens for record in selected):
        raise ValueError("schedule total_tokens does not match the requested fixture")
    if [record.get("chunk_index") for record in selected] != list(range(len(selected))):
        raise ValueError("schedule chunk indices are not contiguous from zero")
    chunks = [record.get("chunk_tokens") for record in selected]
    if any(not isinstance(chunk, int) or chunk <= 0 for chunk in chunks):
        raise ValueError("every schedule chunk must be a positive integer")
    if sum(chunks) != tokens:
        raise ValueError(f"schedule covers {sum(chunks)} tokens, expected {tokens}")
    encoded = b"".join(struct.pack("<Q", chunk) for chunk in chunks)
    computed_hash = hashlib.sha3_256(encoded).hexdigest()
    declared_hashes = {record.get("schedule_sha3_256") for record in selected}
    if declared_hashes != {computed_hash}:
        raise ValueError(
            f"schedule hash mismatch: declared={declared_hashes}, computed={computed_hash}"
        )
    return chunks, computed_hash


def fixture_content_key(file_hashes: dict[str, str]) -> str:
    return (
        f"q.f32le={file_hashes['q.f32le']}\n"
        f"k.f32le={file_hashes['k.f32le']}\n"
        f"v.f32le={file_hashes['v.f32le']}\n"
        f"mask.u8={file_hashes['mask.u8']}\n"
        f"expected.f32le={file_hashes['expected.f32le']}\n"
    )


def load_fixture(
    directory: Path, tokens: int, lanes: int, support_kind: str
) -> tuple[dict, str]:
    metadata_path = directory / "fixture.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_fields = {
        "kind": "matched_fixture",
        "tokens": tokens,
        "heads_external": 1,
        "dk": lanes,
        "dv": lanes,
        "support_kind": support_kind,
    }
    for field, expected in expected_fields.items():
        if metadata.get(field) != expected:
            raise ValueError(
                f"fixture {field} mismatch: expected {expected!r}, "
                f"got {metadata.get(field)!r}"
            )
    if support_kind != "causal_dense":
        raise ValueError("admissible ggml comparison currently requires causal_dense")
    if metadata.get("sinks") != 0 or metadata.get("window", -1) < tokens:
        raise ValueError("causal_dense fixture must have sinks=0 and window>=tokens")

    declared_files = metadata.get("files")
    required_files = (
        "q.f32le",
        "k.f32le",
        "v.f32le",
        "mask.u8",
        "expected.f32le",
    )
    if not isinstance(declared_files, dict) or set(declared_files) != set(required_files):
        raise ValueError("fixture files map is not the exact required file set")
    actual_hashes = {
        name: sha3_256(directory / name)
        for name in required_files
    }
    if actual_hashes != declared_files:
        raise ValueError(
            f"fixture file digest mismatch: declared={declared_files}, "
            f"actual={actual_hashes}"
        )
    expected_sizes = {
        "q.f32le": tokens * lanes * 4,
        "k.f32le": tokens * lanes * 4,
        "v.f32le": tokens * lanes * 4,
        "mask.u8": tokens * tokens,
        "expected.f32le": tokens * lanes * 4,
    }
    for name, expected_size in expected_sizes.items():
        actual_size = (directory / name).stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"{name} has {actual_size} bytes; expected {expected_size}"
            )
    with (directory / "mask.u8").open("rb") as mask:
        for target in range(tokens):
            row = mask.read(tokens)
            causal = b"\x01" * (target + 1) + b"\x00" * (tokens - target - 1)
            if row != causal:
                raise ValueError(
                    f"fixture mask row {target} is not exact causal-dense support"
                )
        if mask.read(1):
            raise ValueError("fixture mask has trailing data")
    content_sha3 = hashlib.sha3_256(
        fixture_content_key(actual_hashes).encode("ascii")
    ).hexdigest()
    if metadata.get("fixture_content_sha3_256") != content_sha3:
        raise ValueError("fixture_content_sha3_256 does not bind the actual files")
    logical_edges = tokens * (tokens + 1) // 2
    if metadata.get("logical_edges") != logical_edges:
        raise ValueError("fixture logical_edges is not causal-dense n(n+1)/2")
    return metadata, content_sha3


def workload_comparison_key(
    fixture_root: str,
    support_kind: str,
    schedule_hash: str,
    tokens: int,
    lanes: int,
    threads: int,
    logical_edges: int,
) -> str:
    return "\n".join(
        (
            f"schema={COMPARISON_KEY_SCHEMA}",
            "operation=scaled_dot_product_self_attention",
            "phase=compute_only",
            f"support_kind={support_kind}",
            f"fixture_root={fixture_root}",
            f"schedule_sha3_256={schedule_hash}",
            f"tokens={tokens}",
            "heads_external=1",
            f"dk={lanes}",
            f"dv={lanes}",
            "q_dtype=f32le",
            "k_dtype=f32le",
            "v_dtype=f32le",
            "output_dtype=f32le",
            "accumulator=f32",
            "scale=reciprocal_sqrt_dk",
            f"threads={threads}",
            f"logical_edges={logical_edges}",
            "timing_unit=ns_per_full_schedule_replay",
            "",
        )
    )


def load_build_manifest(path: Path, runner: Path, source: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "nightroad/llama-ggml-build/v1":
        raise ValueError(f"unsupported ggml build manifest schema in {path}")
    checks = {
        "binary_sha3_256": sha3_256(runner),
        "wrapper_source_sha3_256": sha3_256(source),
    }
    for field, actual in checks.items():
        if manifest.get(field) != actual:
            raise ValueError(
                f"stale ggml build manifest {field}: "
                f"recorded={manifest.get(field)}, actual={actual}"
            )
    if not manifest.get("llama_commit") or not manifest.get("compile_command"):
        raise ValueError("ggml build manifest lacks commit or compile command")
    libraries = manifest.get("linked_libraries")
    if not isinstance(libraries, dict) or not libraries:
        raise ValueError("ggml build manifest lacks linked-library identities")
    for name, identity in libraries.items():
        library = Path(identity.get("resolved_path", ""))
        if not library.is_file():
            raise ValueError(f"recorded linked library is absent: {name}: {library}")
        actual = sha3_256(library)
        if identity.get("sha3_256") != actual:
            raise ValueError(
                f"linked library changed after wrapper build: {name}: "
                f"recorded={identity.get('sha3_256')}, actual={actual}"
            )
    cmake_cache = Path(manifest.get("llama_cmake_cache", ""))
    if not cmake_cache.is_file():
        raise ValueError(f"recorded llama CMake cache is absent: {cmake_cache}")
    actual_cache_hash = sha3_256(cmake_cache)
    if manifest.get("llama_cmake_cache_sha3_256") != actual_cache_hash:
        raise ValueError("llama CMake cache changed after wrapper build")
    return manifest


def parse_runner_record(stdout: str) -> dict:
    records = []
    for line in stdout.splitlines():
        if line.lstrip().startswith("{"):
            records.append(json.loads(line))
    if len(records) != 1:
        raise RuntimeError(f"expected one runner JSON record, found {len(records)}")
    return records[0]


def runtime_linkage(runner: Path, build_manifest: dict, environment: dict) -> dict:
    completed = subprocess.run(
        ["ldd", str(runner)],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    resolved = {}
    expected = build_manifest["linked_libraries"]
    for line in completed.stdout.splitlines():
        fields = line.strip().split()
        if len(fields) < 3 or fields[1] != "=>":
            continue
        soname, loaded = fields[0], Path(fields[2])
        if soname.startswith("libggml-base."):
            key = "libggml-base.so"
        elif soname.startswith("libggml-cpu."):
            key = "libggml-cpu.so"
        elif soname.startswith("libggml."):
            key = "libggml.so"
        else:
            continue
        loaded = loaded.resolve(strict=True)
        loaded_hash = sha3_256(loaded)
        if expected[key]["sha3_256"] != loaded_hash:
            raise ValueError(
                f"runtime loader selected an unrecorded {soname}: {loaded}"
            )
        resolved[key] = {
            "soname": soname,
            "loaded_path": str(loaded),
            "sha3_256": loaded_hash,
        }
    if set(resolved) != set(expected):
        raise ValueError(
            f"runtime ggml linkage is incomplete: expected={set(expected)}, "
            f"resolved={set(resolved)}"
        )
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay one exact append schedule in one persistent ggml process, "
            "then verify output outside its measured interval."
        )
    )
    parser.add_argument("fixture", type=Path)
    parser.add_argument("schedule_jsonl", type=Path)
    parser.add_argument("schedule", choices=("all", "one", "random_1_100"))
    parser.add_argument("tokens", type=int)
    parser.add_argument("lanes", type=int)
    parser.add_argument("threads", type=int)
    parser.add_argument("affinity")
    parser.add_argument("output_f32le", type=Path)
    parser.add_argument("--result-json", type=Path)
    parser.add_argument(
        "--runner",
        type=Path,
        default=Path("benches/reference/bin/llama_ggml_attention"),
    )
    parser.add_argument(
        "--runner-source",
        type=Path,
        default=Path("benches/reference/llama_ggml_attention.cpp"),
    )
    parser.add_argument("--build-manifest", type=Path)
    parser.add_argument("--support-kind", default="causal_dense")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--correctness-only", action="store_true")
    arguments = parser.parse_args()

    if arguments.tokens <= 0 or arguments.lanes <= 0:
        raise ValueError("tokens and lanes must be positive")
    if arguments.threads != 1:
        raise ValueError("matched CPU comparison requires threads=1")
    if arguments.warmup < 0 or arguments.iterations <= 0:
        raise ValueError("warmup must be nonnegative and iterations must be positive")
    if not arguments.affinity.isdecimal():
        raise ValueError("matched threads=1 runs require one pinned logical CPU")
    protected_outputs = [arguments.output_f32le]
    if arguments.result_json is not None:
        protected_outputs.append(arguments.result_json)
    existing_outputs = [path for path in protected_outputs if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            f"refusing to overwrite output artifacts: {existing_outputs}"
        )

    chunks, schedule_hash = load_chunks(
        arguments.schedule_jsonl, arguments.schedule, arguments.tokens
    )
    fixture, fixture_content_sha3 = load_fixture(
        arguments.fixture,
        arguments.tokens,
        arguments.lanes,
        arguments.support_kind,
    )
    logical_edges = arguments.tokens * (arguments.tokens + 1) // 2
    comparison_key = workload_comparison_key(
        fixture["root"],
        arguments.support_kind,
        schedule_hash,
        arguments.tokens,
        arguments.lanes,
        arguments.threads,
        logical_edges,
    )
    comparison_key_sha3 = hashlib.sha3_256(comparison_key.encode("ascii")).hexdigest()

    build_manifest_path = arguments.build_manifest or Path(
        f"{arguments.runner}.build.json"
    )
    build_manifest = load_build_manifest(
        build_manifest_path, arguments.runner, arguments.runner_source
    )

    environment = os.environ.copy()
    environment.pop("SPARSE_RUN_ADMISSIBLE", None)
    for loader_variable in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
        if environment.get(loader_variable):
            raise ValueError(
                f"{loader_variable} must be unset for a provenance-bound reference run"
            )
    environment.update(
        {
            "SPARSE_CPU_AFFINITY": arguments.affinity,
            "SPARSE_SUPPORT_KIND": arguments.support_kind,
            "SPARSE_SCHEDULE": arguments.schedule,
            "SPARSE_SCHEDULE_SHA3_256": schedule_hash,
            "SPARSE_COMPARISON_KEY_SHA3_256": comparison_key_sha3,
            "SPARSE_FIXTURE_CONTENT_SHA3_256": fixture_content_sha3,
            "SPARSE_OUTPUT_F32LE": str(arguments.output_f32le),
        }
    )
    if arguments.correctness_only:
        environment["SPARSE_CORRECTNESS_ONLY"] = "1"
    else:
        environment.pop("SPARSE_CORRECTNESS_ONLY", None)
    loaded_libraries = runtime_linkage(
        arguments.runner, build_manifest, environment
    )

    arguments.output_f32le.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "taskset",
        "-c",
        arguments.affinity,
        str(arguments.runner),
        str(arguments.fixture),
        str(arguments.tokens),
        "1",
        str(arguments.lanes),
        str(arguments.threads),
        str(arguments.warmup),
        str(arguments.iterations),
        ",".join(map(str, chunks)),
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    runner_record = parse_runner_record(completed.stdout)
    expected_runner_fields = {
        "schema": "nightroad/llama-ggml-attention-result/v2",
        "schedule_process_count": 1,
        "exact_schedule_replay": True,
        "threads": 1,
        "chunk_count": len(chunks),
        "logical_edges": logical_edges,
        "schedule_sha3_256": schedule_hash,
        "workload_comparison_key_sha3_256": comparison_key_sha3,
        "fixture_content_sha3_256": fixture_content_sha3,
        "timing_unit": "ns_per_full_schedule_replay",
        "output_read_inside_timed_region": False,
        "correctness_check_inside_timed_region": False,
        "setup_complete_before_timer": True,
        "allocation_preflight_schedules": 1,
    }
    for field, expected in expected_runner_fields.items():
        if runner_record.get(field) != expected:
            raise RuntimeError(
                f"runner contract mismatch for {field}: "
                f"expected {expected!r}, got {runner_record.get(field)!r}"
            )
    expected_mode = "correctness_only" if arguments.correctness_only else "measured"
    if runner_record.get("mode") != expected_mode:
        raise RuntimeError("runner mode does not match the requested mode")
    if arguments.correctness_only:
        if runner_record.get("ns_per_full_schedule_replay") is not None:
            raise RuntimeError("correctness-only runner emitted a timing")
    elif not isinstance(runner_record.get("ns_per_full_schedule_replay"), (int, float)):
        raise RuntimeError("measured runner did not emit a schedule timing")

    verifier = Path(__file__).with_name("verify_attention_output.py")
    verification = subprocess.run(
        [
            sys.executable,
            str(verifier),
            str(arguments.fixture / "expected.f32le"),
            str(arguments.output_f32le),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    correctness = json.loads(verification.stdout)
    admitted = (
        not arguments.correctness_only
        and verification.returncode == 0
        and correctness.get("admitted") is True
        and runner_record.get("candidate_for_admission") is True
        and build_manifest.get("llama_commit") == runner_record.get("llama_commit")
    )
    schedule_ns = runner_record.get("ns_per_full_schedule_replay")
    result = {
        "schema": SCHEMA,
        "kind": "ggml_schedule_measurement",
        "author": "Carter Schonwald",
        "mode": expected_mode,
        "admissible": admitted,
        "backend": runner_record["backend"],
        "support_kind": arguments.support_kind,
        "schedule": arguments.schedule,
        "schedule_sha3_256": schedule_hash,
        "chunk_count": len(chunks),
        "tokens": arguments.tokens,
        "heads_external": 1,
        "dk": arguments.lanes,
        "dv": arguments.lanes,
        "threads": arguments.threads,
        "affinity": arguments.affinity,
        "logical_edges": logical_edges,
        "timing_unit": "ns_per_full_schedule_replay",
        "timed_region": "full_schedule_kernel_dispatch_loop_only",
        "ns_per_iteration": schedule_ns,
        "ns_per_full_schedule_replay": schedule_ns,
        "ns_per_logical_edge": (
            schedule_ns / logical_edges if schedule_ns is not None else None
        ),
        "output_read_inside_timed_region": False,
        "correctness_check_inside_timed_region": False,
        "compute_allocation_admission": (
            "ggml_cpu_reusable_work_buffer_primed_by_full_schedule_before_timer"
        ),
        "workload_comparison_key": comparison_key,
        "workload_comparison_key_sha3_256": comparison_key_sha3,
        "fixture_root": fixture["root"],
        "fixture_content_sha3_256": fixture_content_sha3,
        "fixture_metadata_sha3_256": sha3_256(arguments.fixture / "fixture.json"),
        "schedule_jsonl_sha3_256": sha3_256(arguments.schedule_jsonl),
        "output_f32le": str(arguments.output_f32le),
        "output_sha3_256": sha3_256(arguments.output_f32le),
        "correctness": correctness,
        "runner_record": runner_record,
        "provenance": {
            "build_manifest": build_manifest,
            "build_manifest_sha3_256": sha3_256(build_manifest_path),
            "runtime_linked_libraries": loaded_libraries,
            "runner_sha3_256": sha3_256(arguments.runner),
            "runner_source_sha3_256": sha3_256(arguments.runner_source),
            "replay_script_sha3_256": sha3_256(Path(__file__)),
            "verifier_script_sha3_256": sha3_256(verifier),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
    if arguments.result_json is not None:
        arguments.result_json.parent.mkdir(parents=True, exist_ok=True)
        arguments.result_json.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if verification.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
