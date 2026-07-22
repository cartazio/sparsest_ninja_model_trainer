#!/usr/bin/env python3
"""Verify NightRoad byte-corpus integrity and summarize its composition."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import mmap
import pathlib
import re
from typing import Any


ARCHIVE_UI_MARKERS = (
    b"<!--X-Body-of-Message",
    b"<!--X-Message-Id:",
    b'<div id="actionheader"',
    b'<div id="msgheader"',
)
HTML_DISCUSSION_MARKERS = re.compile(br"(?i)<!doctype html|<html")
VISIBLE_HEADER_NAMES = {b"From", b"To", b"Newsgroup", b"Date", b"Subject"}


def file_hash(path: pathlib.Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fail(errors: list[str], message: str) -> None:
    if len(errors) < 100:
        errors.append(message)


def audit(args: argparse.Namespace) -> dict[str, Any]:
    corpus_path = args.corpus
    ledger_path = args.ledger or corpus_path.with_suffix(corpus_path.suffix + ".sources.jsonl")
    spans_path = args.spans or corpus_path.with_suffix(corpus_path.suffix + ".spans.tsv")
    errors: list[str] = []
    split_counts: collections.Counter[str] = collections.Counter()
    split_bytes: collections.Counter[str] = collections.Counter()
    channel_stats: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {"documents": 0, "model_visible_bytes": 0, "threads": set(), "years": set()})
    document_ids: set[str] = set()
    thread_splits: dict[str, str] = {}
    archive_specs: set[tuple[str, str]] = set()
    invalid_utf8_documents = 0
    archive_ui_leaks = 0
    html_discussion_documents = 0
    expected_start = 0
    records = 0

    with corpus_path.open("rb") as corpus_stream:
        with mmap.mmap(corpus_stream.fileno(), 0, access=mmap.ACCESS_READ) as corpus:
            with ledger_path.open(encoding="utf-8") as ledger:
                for line_number, line in enumerate(ledger, 1):
                    record = json.loads(line)
                    records += 1
                    start = int(record["start"])
                    body_start = int(record["body_start"])
                    body_end = int(record["body_end"])
                    end = int(record["end"])
                    if not (start <= body_start <= body_end <= end <= len(corpus)):
                        fail(errors, f"ledger line {line_number}: invalid offsets")
                        continue
                    if start != expected_start:
                        fail(errors, f"ledger line {line_number}: expected start {expected_start}, got {start}")
                    expected_start = end
                    payload = corpus[body_start:body_end]
                    written = corpus[start:end]
                    if hashlib.sha256(payload).hexdigest() != record["payload_sha256"]:
                        fail(errors, f"ledger line {line_number}: payload hash mismatch")
                    if hashlib.sha256(written).hexdigest() != record["written_sha256"]:
                        fail(errors, f"ledger line {line_number}: written hash mismatch")

                    document_id = str(record["document_id"])
                    if document_id in document_ids:
                        fail(errors, f"ledger line {line_number}: duplicate document_id {document_id}")
                    document_ids.add(document_id)
                    split = str(record["corpus_split"])
                    split_key = str(record.get("split_key", document_id))
                    old_split = thread_splits.setdefault(split_key, split)
                    if old_split != split:
                        fail(errors, f"thread split violation for {split_key!r}: {old_split} and {split}")
                    split_counts[split] += 1
                    split_bytes[split] += len(payload)

                    channel = str(record.get("channel", record.get("source", "unknown")))
                    stats = channel_stats[channel]
                    stats["documents"] += 1
                    stats["model_visible_bytes"] += len(payload)
                    stats["threads"].add(str(record.get("thread_id", split_key)))
                    year_match = re.search(r"(?:19|20)[0-9]{2}", str(record.get("date", "")))
                    if year_match:
                        stats["years"].add(int(year_match.group()))

                    envelope, separator, _body = payload.partition(b"\n\n")
                    if not separator:
                        fail(errors, f"ledger line {line_number}: missing message-envelope separator")
                    for header in envelope.splitlines():
                        name, colon, _value = header.partition(b":")
                        if not colon or name not in VISIBLE_HEADER_NAMES:
                            fail(errors, f"ledger line {line_number}: unexpected visible header {header[:80]!r}")
                    if any(marker.lower() in payload.lower() for marker in ARCHIVE_UI_MARKERS):
                        archive_ui_leaks += 1
                        fail(errors, f"ledger line {line_number}: archive UI marker in model-visible bytes")
                    if HTML_DISCUSSION_MARKERS.search(payload):
                        html_discussion_documents += 1
                    try:
                        payload.decode("utf-8")
                    except UnicodeDecodeError:
                        invalid_utf8_documents += 1

                    archive_file = record.get("file")
                    archive_sha1 = record.get("archive_sha1")
                    if archive_file and archive_sha1:
                        archive_specs.add((str(archive_file), str(archive_sha1)))

            if expected_start != len(corpus):
                fail(errors, f"ledger covers {expected_start} of {len(corpus)} corpus bytes")

    span_records = 0
    with spans_path.open(encoding="utf-8") as spans:
        header = next(spans, "").rstrip("\n")
        valid_headers = {
            "# nightroad-corpus-spans-v1 split\tbody_start\tbody_end\tdocument_id",
            "# nightroad-corpus-spans-v2 split\tbody_start\tbody_end\tdocument_id\tsequence_group",
        }
        if header not in valid_headers:
            fail(errors, "unexpected spans header")
        for span_records, _line in enumerate(spans, 1):
            pass
    if span_records != records:
        fail(errors, f"spans has {span_records} records; ledger has {records}")

    archives: dict[str, Any] = {}
    for filename, expected_sha1 in sorted(archive_specs):
        path = args.cache_dir / "internet-archive" / filename
        if not path.is_file():
            fail(errors, f"missing cached archive {path}")
            archives[filename] = {"present": False, "expected_sha1": expected_sha1}
            continue
        actual_sha1 = file_hash(path, "sha1")
        if actual_sha1 != expected_sha1:
            fail(errors, f"archive SHA-1 mismatch for {path}")
        archives[filename] = {
            "present": True,
            "bytes": path.stat().st_size,
            "expected_sha1": expected_sha1,
            "actual_sha1": actual_sha1,
        }

    channels = {}
    for channel, stats in sorted(channel_stats.items()):
        years = stats.pop("years")
        threads = stats.pop("threads")
        channels[channel] = {
            **stats,
            "threads": len(threads),
            "year_min": min(years) if years else None,
            "year_max": max(years) if years else None,
        }
    return {
        "ok": not errors,
        "errors": errors,
        "corpus": {
            "path": str(corpus_path),
            "bytes": corpus_path.stat().st_size,
            "sha256": file_hash(corpus_path, "sha256"),
            "sha3_256": file_hash(corpus_path, "sha3_256"),
        },
        "ledger": {
            "path": str(ledger_path),
            "bytes": ledger_path.stat().st_size,
            "sha3_256": file_hash(ledger_path, "sha3_256"),
            "records": records,
        },
        "spans": {
            "path": str(spans_path),
            "bytes": spans_path.stat().st_size,
            "sha3_256": file_hash(spans_path, "sha3_256"),
            "records": span_records,
        },
        "documents": records,
        "unique_document_ids": len(document_ids),
        "unique_threads": len(thread_splits),
        "split_counts": dict(sorted(split_counts.items())),
        "split_model_visible_bytes": dict(sorted(split_bytes.items())),
        "invalid_utf8_documents_preserved": invalid_utf8_documents,
        "archive_ui_leaks": archive_ui_leaks,
        "html_discussion_documents": html_discussion_documents,
        "channels": channels,
        "archives": archives,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=pathlib.Path)
    parser.add_argument("--ledger", type=pathlib.Path)
    parser.add_argument("--spans", type=pathlib.Path)
    parser.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path(".corpus-cache"))
    args = parser.parse_args()
    report = audit(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
