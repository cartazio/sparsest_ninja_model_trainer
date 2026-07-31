#!/usr/bin/env python3

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


RESULT_SCHEMA = "nightroad/attention-criterion-result/v1"


def sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Join fresh Criterion estimates to their admitted benchmark contracts."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("criterion_root", type=Path)
    parser.add_argument("output_jsonl", type=Path)
    arguments = parser.parse_args()
    if arguments.output_jsonl.exists():
        raise FileExistsError(
            f"refusing to overwrite {arguments.output_jsonl}"
        )

    records = [
        json.loads(line)
        for line in arguments.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    admission = [
        record
        for record in records
        if record.get("kind") == "admission_gate"
        and record.get("backend") == "nightroad_layout_address_run"
    ]
    if len(admission) != 1:
        raise ValueError(f"expected one layout admission record, found {len(admission)}")
    gate = admission[0]
    if gate.get("correctness") != "pass" or gate.get("compute_allocation_calls") != 0:
        raise ValueError(f"layout admission gate did not pass: {gate}")

    contracts = {
        record["case_id"]: record
        for record in records
        if record.get("kind") == "criterion_case"
        and record.get("backend_status") == "admitted"
    }
    fixtures = [
        record for record in records if record.get("kind") == "matched_fixture"
    ]
    manifest_mtime_ns = arguments.manifest.stat().st_mtime_ns
    output = []
    for benchmark_path in arguments.criterion_root.glob("**/new/benchmark.json"):
        if benchmark_path.stat().st_mtime_ns < manifest_mtime_ns:
            continue
        benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
        full_id = benchmark["full_id"]
        prefix = "layout_address_run_compute_only/"
        if not full_id.startswith(prefix):
            continue
        case_id = full_id.removeprefix(prefix)
        contract = contracts.get(case_id)
        if contract is None:
            continue
        if contract.get("timing_unit") != "ns_per_full_schedule_replay":
            raise ValueError(f"{case_id} has an incompatible timing unit")
        logical_edges = contract.get("logical_edges")
        if not isinstance(logical_edges, int) or logical_edges <= 0:
            raise ValueError(f"{case_id} lacks a positive logical_edges count")
        fixture_content_sha3 = None
        if (
            contract.get("support_kind") == "causal_dense"
            and contract.get("threads") == 1
            and contract.get("phase") == "compute_only"
        ):
            matching_fixtures = [
                fixture
                for fixture in fixtures
                if fixture.get("tokens") == contract.get("tokens")
                and fixture.get("heads_external") == contract.get("heads_external")
                and fixture.get("dk") == contract.get("dk")
                and fixture.get("dv") == contract.get("dv")
                and fixture.get("support_kind") == contract.get("support_kind")
                and fixture.get("logical_edges") == logical_edges
            ]
            if len(matching_fixtures) != 1:
                raise ValueError(
                    f"{case_id} requires one exact matched fixture record, "
                    f"found {len(matching_fixtures)}"
                )
            fixture_content_sha3 = matching_fixtures[0].get(
                "fixture_content_sha3_256"
            )
            if (
                not isinstance(fixture_content_sha3, str)
                or len(fixture_content_sha3) != 64
            ):
                raise ValueError(f"{case_id} fixture lacks a content identity")
        estimates_path = benchmark_path.with_name("estimates.json")
        estimates = json.loads(estimates_path.read_text(encoding="utf-8"))
        median_ns = estimates["median"]["point_estimate"]
        result = dict(contract)
        result.update(
            {
                "schema": RESULT_SCHEMA,
                "kind": "criterion_measurement",
                "author": "Carter Schonwald",
                "admissible": True,
                "criterion_full_id": full_id,
                "criterion_directory": benchmark["directory_name"],
                "criterion_primary_estimator": "median",
                "ns_per_iteration": median_ns,
                "ns_per_full_schedule_replay": median_ns,
                "ns_per_logical_edge": median_ns / logical_edges,
                "median_ns": estimates["median"],
                "mean_ns": estimates["mean"],
                "slope_ns": estimates["slope"],
                "std_dev_ns": estimates["std_dev"],
                "pmu_counters": None,
                "pmu_reason": "perf_not_installed",
                "manifest_sha3_256": sha3_256(arguments.manifest),
                "collector_sha3_256": sha3_256(Path(__file__)),
                "fixture_content_sha3_256": fixture_content_sha3,
                "collected_utc": datetime.now(timezone.utc).isoformat(),
                "raw_benchmark_json": str(benchmark_path),
                "raw_estimates_json": str(estimates_path),
            }
        )
        output.append(result)

    if not output:
        raise ValueError("no fresh Criterion estimates matched admitted manifest cases")
    output.sort(key=lambda record: record["case_id"])
    arguments.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output_jsonl.open("w", encoding="utf-8", newline="\n") as destination:
        for record in output:
            destination.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
            destination.write("\n")
    print(f"rows={len(output)}")
    print(arguments.output_jsonl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
