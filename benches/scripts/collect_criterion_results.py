#!/usr/bin/env python3

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


RESULT_SCHEMA = "nightroad/attention-criterion-result/v1"


def sha3_256(path: Path) -> str:
    return hashlib.sha3_256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Join fresh Criterion estimates to their admitted benchmark contracts."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("criterion_root", type=Path)
    parser.add_argument("output_jsonl", type=Path)
    arguments = parser.parse_args()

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
        estimates_path = benchmark_path.with_name("estimates.json")
        estimates = json.loads(estimates_path.read_text(encoding="utf-8"))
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
                "ns_per_iteration": estimates["median"]["point_estimate"],
                "median_ns": estimates["median"],
                "mean_ns": estimates["mean"],
                "slope_ns": estimates["slope"],
                "std_dev_ns": estimates["std_dev"],
                "pmu_counters": None,
                "pmu_reason": "perf_not_installed",
                "manifest_sha3_256": sha3_256(arguments.manifest),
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
