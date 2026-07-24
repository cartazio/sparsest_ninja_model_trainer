#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path


SCHEMA = "nightroad/llama-ggml-schedule-replay/v1"


def load_chunks(path: Path, schedule: str, tokens: int) -> tuple[list[int], str]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [record for record in records if record["schedule"] == schedule]
    selected.sort(key=lambda record: record["chunk_index"])
    if not selected:
        raise ValueError(f"{path} contains no {schedule!r} schedule")
    if any(record["total_tokens"] != tokens for record in selected):
        raise ValueError("schedule total_tokens does not match the requested fixture")
    expected_indices = list(range(len(selected)))
    actual_indices = [record["chunk_index"] for record in selected]
    if actual_indices != expected_indices:
        raise ValueError("schedule chunk indices are not contiguous from zero")
    hashes = {record["schedule_sha3_256"] for record in selected}
    if len(hashes) != 1:
        raise ValueError("schedule records disagree on schedule_sha3_256")
    chunks = [record["chunk_tokens"] for record in selected]
    if sum(chunks) != tokens:
        raise ValueError(f"schedule covers {sum(chunks)} tokens, expected {tokens}")
    return chunks, hashes.pop()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay one exact append schedule through untimed ggml correctness calls."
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
    parser.add_argument("--support-kind", default="sink_plus_band")
    arguments = parser.parse_args()

    chunks, schedule_hash = load_chunks(
        arguments.schedule_jsonl, arguments.schedule, arguments.tokens
    )
    environment = os.environ.copy()
    environment.pop("SPARSE_RUN_ADMISSIBLE", None)
    environment.update(
        {
            "SPARSE_CORRECTNESS_ONLY": "1",
            "SPARSE_CPU_AFFINITY": arguments.affinity,
            "SPARSE_SUPPORT_KIND": arguments.support_kind,
            "SPARSE_SCHEDULE": arguments.schedule,
        }
    )

    arguments.output_f32le.parent.mkdir(parents=True, exist_ok=True)
    output = bytearray()
    cursor = 0
    with tempfile.TemporaryDirectory(
        prefix="llama-ggml-correctness-", dir=arguments.output_f32le.parent
    ) as temporary:
        temporary_path = Path(temporary)
        for chunk_index, chunk in enumerate(chunks):
            end = cursor + chunk
            chunk_output = temporary_path / f"chunk-{chunk_index:06d}.f32le"
            environment["SPARSE_OUTPUT_F32LE"] = str(chunk_output)
            command = [
                "taskset",
                "-c",
                arguments.affinity,
                str(arguments.runner),
                str(arguments.fixture),
                str(arguments.tokens),
                "1",
                str(arguments.lanes),
                str(cursor),
                str(chunk),
                str(end),
                str(arguments.threads),
                "1",
                "1",
            ]
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                env=environment,
            )
            record = json.loads(completed.stdout)
            if (
                record.get("mode") != "correctness_only"
                or record.get("ns_per_iteration") is not None
                or record.get("admissible") is not False
            ):
                raise RuntimeError(
                    f"chunk {chunk_index} escaped the untimed correctness contract"
                )
            payload = chunk_output.read_bytes()
            expected_bytes = chunk * arguments.lanes * 4
            if len(payload) != expected_bytes:
                raise ValueError(
                    f"chunk {chunk_index} wrote {len(payload)} bytes, "
                    f"expected {expected_bytes}"
                )
            output.extend(payload)
            cursor = end

    arguments.output_f32le.write_bytes(output)
    result = {
        "schema": SCHEMA,
        "mode": "correctness_only",
        "timing": None,
        "admissible": False,
        "support_kind": arguments.support_kind,
        "schedule": arguments.schedule,
        "schedule_sha3_256": schedule_hash,
        "chunk_count": len(chunks),
        "tokens": arguments.tokens,
        "lanes": arguments.lanes,
        "threads": arguments.threads,
        "affinity": arguments.affinity,
        "output_f32le": str(arguments.output_f32le),
        "output_bytes": len(output),
        "exit_status": 0,
    }
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
    if arguments.result_json is not None:
        arguments.result_json.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
