#!/usr/bin/env python3
"""Reorder an audited message corpus into chronological per-list streams."""

from __future__ import annotations

import argparse
import collections
import datetime
import email.utils
import hashlib
import json
import os
import pathlib
import re
from typing import Any


SPLIT_RANK = {"train": 0, "val": 1, "test": 2}


def file_hash(path: pathlib.Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def temporal_key(record: dict[str, Any]) -> tuple[str, int, str]:
    raw_date = str(record.get("date", ""))
    try:
        parsed = email.utils.parsedate_to_datetime(raw_date)
    except (TypeError, ValueError, OverflowError):
        parsed = None
    if parsed is not None:
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=datetime.timezone.utc)
        normalized = parsed.astimezone(datetime.timezone.utc).isoformat()
    else:
        match = re.search(r"((?:19|20)[0-9]{2})[/-]([0-9]{2})[/-]([0-9]{2})", raw_date)
        normalized = "-".join(match.groups()) if match else "9999-99-99"
    return normalized, int(record.get("message", 0)), str(record["document_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--ledger", type=pathlib.Path)
    args = parser.parse_args()

    source_ledger = args.ledger or args.source.with_suffix(args.source.suffix + ".sources.jsonl")
    output_ledger = args.output.with_suffix(args.output.suffix + ".sources.jsonl")
    output_spans = args.output.with_suffix(args.output.suffix + ".spans.tsv")
    output_tmp = args.output.with_name(args.output.name + ".tmp")
    ledger_tmp = output_ledger.with_name(output_ledger.name + ".tmp")
    spans_tmp = output_spans.with_name(output_spans.name + ".tmp")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with source_ledger.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source]
    expected_start = 0
    for index, record in enumerate(records, 1):
        if int(record["start"]) != expected_start:
            raise RuntimeError(
                f"source ledger line {index}: expected start {expected_start}, got {record['start']}"
            )
        expected_start = int(record["end"])
    if expected_start != args.source.stat().st_size:
        raise RuntimeError(
            f"source ledger covers {expected_start} of {args.source.stat().st_size} bytes"
        )

    records.sort(key=lambda record: (
        str(record.get("channel", "unknown")),
        SPLIT_RANK[str(record["corpus_split"])],
        temporal_key(record),
    ))
    stream_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    rewritten: list[dict[str, Any]] = []
    offset = 0
    with args.source.open("rb") as source, output_tmp.open("wb") as output, \
            spans_tmp.open("w", encoding="utf-8") as spans:
        spans.write(
            "# nightroad-corpus-spans-v2 split\tbody_start\tbody_end\t"
            "document_id\tsequence_group\n"
        )
        for record in records:
            old_start = int(record["start"])
            old_body_start = int(record["body_start"])
            old_body_end = int(record["body_end"])
            old_end = int(record["end"])
            source.seek(old_start)
            chunk = source.read(old_end - old_start)
            if hashlib.sha256(chunk).hexdigest() != record["written_sha256"]:
                raise RuntimeError(f"written hash mismatch for {record['document_id']}")
            delimiter_bytes = old_body_start - old_start
            payload_bytes = old_body_end - old_body_start
            body_start = offset + delimiter_bytes
            body_end = body_start + payload_bytes
            end = offset + len(chunk)
            channel = str(record.get("channel", "unknown"))
            split = str(record["corpus_split"])
            order_key = temporal_key(record)[0]
            updated = {
                **record,
                "start": offset,
                "body_start": body_start,
                "body_end": body_end,
                "end": end,
                "sequence_group": channel,
                "temporal_order_key": order_key,
            }
            output.write(chunk)
            spans.write(
                f"{split}\t{body_start}\t{body_end}\t{record['document_id']}\t{channel}\n"
            )
            rewritten.append(updated)
            stream_counts[(channel, split)] += 1
            offset = end

    if offset != args.source.stat().st_size:
        raise RuntimeError(f"temporal output has {offset} bytes; source has {args.source.stat().st_size}")
    ledger_tmp.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in rewritten),
        encoding="utf-8",
    )
    os.replace(output_tmp, args.output)
    os.replace(ledger_tmp, output_ledger)
    os.replace(spans_tmp, output_spans)
    print(json.dumps({
        "source": str(args.source),
        "source_sha256": file_hash(args.source, "sha256"),
        "output": str(args.output),
        "output_bytes": offset,
        "output_sha256": file_hash(args.output, "sha256"),
        "output_sha3_256": file_hash(args.output, "sha3_256"),
        "documents": len(rewritten),
        "streams": {
            f"{channel}/{split}": count
            for (channel, split), count in sorted(stream_counts.items())
        },
        "ledger": str(output_ledger),
        "spans": str(output_spans),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
