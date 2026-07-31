#!/usr/bin/env python3

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = "nightroad/cpu-ggml-attention-comparison/v1"


def sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def json_records(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Join only provenance-bound, unit-identical admitted Rust and ggml arms."
    )
    parser.add_argument("rust_results_jsonl", type=Path)
    parser.add_argument("ggml_result_json", type=Path)
    parser.add_argument("output_json", type=Path)
    arguments = parser.parse_args()
    if arguments.output_json.exists():
        raise FileExistsError(f"refusing to overwrite {arguments.output_json}")

    ggml_records = json_records(arguments.ggml_result_json)
    if len(ggml_records) != 1:
        raise ValueError(f"expected one ggml result, found {len(ggml_records)}")
    ggml = ggml_records[0]
    if ggml.get("kind") != "ggml_schedule_measurement":
        raise ValueError("ggml input is not a schedule measurement")
    if ggml.get("admissible") is not True:
        raise ValueError("ggml arm is not admitted")

    key_hash = ggml.get("workload_comparison_key_sha3_256")
    rust_matches = [
        record
        for record in json_records(arguments.rust_results_jsonl)
        if record.get("kind") == "criterion_measurement"
        and record.get("admissible") is True
        and record.get("workload_comparison_key_sha3_256") == key_hash
    ]
    if len(rust_matches) != 1:
        raise ValueError(
            f"expected one admitted Rust arm for comparison key {key_hash}, "
            f"found {len(rust_matches)}"
        )
    rust = rust_matches[0]

    exact_fields = (
        "workload_comparison_key",
        "workload_comparison_key_sha3_256",
        "fixture_content_sha3_256",
        "support_kind",
        "schedule",
        "schedule_sha3_256",
        "tokens",
        "heads_external",
        "dk",
        "dv",
        "threads",
        "logical_edges",
        "timing_unit",
        "timed_region",
        "output_read_inside_timed_region",
        "correctness_check_inside_timed_region",
    )
    mismatches = {
        field: {"rust": rust.get(field), "ggml": ggml.get(field)}
        for field in exact_fields
        if rust.get(field) != ggml.get(field)
    }
    if mismatches:
        raise ValueError(f"comparison contract mismatch: {mismatches}")
    if rust["timing_unit"] != "ns_per_full_schedule_replay":
        raise ValueError("comparison timing unit is not a full schedule replay")
    if rust["threads"] != 1 or rust["support_kind"] != "causal_dense":
        raise ValueError("comparison must be causal-dense with threads=1")

    rust_ns = rust.get("ns_per_full_schedule_replay")
    ggml_ns = ggml.get("ns_per_full_schedule_replay")
    if not isinstance(rust_ns, (int, float)) or rust_ns <= 0:
        raise ValueError("Rust arm has no positive schedule timing")
    if not isinstance(ggml_ns, (int, float)) or ggml_ns <= 0:
        raise ValueError("ggml arm has no positive schedule timing")
    logical_edges = rust["logical_edges"]
    speedup_ratio = ggml_ns / rust_ns
    result = {
        "schema": SCHEMA,
        "kind": "cpu_ggml_attention_comparison",
        "author": "Carter Schonwald",
        "admissible": True,
        "workload_comparison_key": rust["workload_comparison_key"],
        "workload_comparison_key_sha3_256": key_hash,
        "fixture_content_sha3_256": rust["fixture_content_sha3_256"],
        "support_kind": rust["support_kind"],
        "schedule": rust["schedule"],
        "schedule_sha3_256": rust["schedule_sha3_256"],
        "tokens": rust["tokens"],
        "heads_external": rust["heads_external"],
        "dk": rust["dk"],
        "dv": rust["dv"],
        "threads": rust["threads"],
        "logical_edges": logical_edges,
        "timing_unit": rust["timing_unit"],
        "timed_region": rust["timed_region"],
        "rust_backend": rust["backend"],
        "rust_ns_per_full_schedule_replay": rust_ns,
        "rust_ns_per_logical_edge": rust_ns / logical_edges,
        "ggml_backend": ggml["backend"],
        "ggml_ns_per_full_schedule_replay": ggml_ns,
        "ggml_ns_per_logical_edge": ggml_ns / logical_edges,
        "rust_speedup_ratio_over_ggml": speedup_ratio,
        "rust_speedup_percent_over_ggml": (speedup_ratio - 1.0) * 100.0,
        "rust_result_sha3_256": sha3_256(arguments.rust_results_jsonl),
        "ggml_result_sha3_256": sha3_256(arguments.ggml_result_json),
        "join_script_sha3_256": sha3_256(Path(__file__)),
        "joined_utc": datetime.now(timezone.utc).isoformat(),
        "rust_provenance": {
            "code_version": rust.get("code_version"),
            "source_sha3_256": rust.get("source_sha3_256"),
            "benchmark_harness_sha3_256": rust.get(
                "benchmark_harness_sha3_256"
            ),
            "collector_sha3_256": rust.get("collector_sha3_256"),
            "manifest_sha3_256": rust.get("manifest_sha3_256"),
            "raw_benchmark_json": rust.get("raw_benchmark_json"),
            "raw_estimates_json": rust.get("raw_estimates_json"),
        },
        "ggml_provenance": ggml.get("provenance"),
        "correctness": ggml.get("correctness"),
    }
    arguments.output_json.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_json.write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(arguments.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
