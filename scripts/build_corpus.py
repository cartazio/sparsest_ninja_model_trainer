#!/usr/bin/env -S uv run --script
"""Build a byte-LM corpus from Git-hosted Gutenberg books and/or HF datasets.

This program intentionally performs no rights/license filtering.  It records source URLs,
Git commits, dataset revisions when available, byte ranges, and content hashes so a later
publication pipeline can apply whatever policy the experimenter chooses.

HF use is optional and explicit:
  uv run --with datasets scripts/build_corpus.py ...
Git-only manifests need only Python 3.11+, git, and uv.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import pathlib
import re
import subprocess
import tomllib
import zipfile
from typing import Any, Iterable


START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)


def run(*argv: str, cwd: pathlib.Path | None = None) -> str:
    return subprocess.run(argv, cwd=cwd, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.strip()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def clean_gutenberg(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    start = START.search(text)
    if start:
        text = text[start.end():]
    end = END.search(text)
    if end:
        text = text[:end.start()]
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = re.sub(r"\n{4,}", "\n\n\n", text).strip()
    return text + "\n"


def git_checkout(url: str, cache: pathlib.Path) -> tuple[pathlib.Path, str]:
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    repo = cache / f"git-{key}"
    if not (repo / ".git").exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(repo))
        run("git", "sparse-checkout", "init", "--no-cone", cwd=repo)
        # Top-level canonical text plus provenance metadata; avoid covers and generated HTML.
        (repo / ".git" / "info" / "sparse-checkout").write_text(
            "/*.txt\n/metadata.json\n/metadata.yaml\n", encoding="utf-8")
        run("git", "checkout", cwd=repo)
    else:
        run("git", "fetch", "--depth", "1", "origin", cwd=repo)
        run("git", "reset", "--hard", "FETCH_HEAD", cwd=repo)
    return repo, run("git", "rev-parse", "HEAD", cwd=repo)


def canonical_text(repo: pathlib.Path, url: str) -> pathlib.Path:
    match = re.search(r"_(\d+)(?:\.git)?$", url)
    ebook_id = match.group(1) if match else None
    if ebook_id:
        for name in (f"{ebook_id}-0.txt", f"{ebook_id}.txt"):
            p = repo / name
            if p.is_file():
                return p
    excluded = {"license", "readme", "contributing", "changelog"}
    candidates = [p for p in repo.glob("*.txt") if not any(x in p.stem.lower() for x in excluded)]
    if not candidates:
        raise RuntimeError(f"no canonical top-level text found in {url}")
    return max(candidates, key=lambda p: p.stat().st_size)


def git_documents(source: dict[str, Any], cache: pathlib.Path) -> Iterable[tuple[str, dict[str, Any]]]:
    url = source["url"]
    repo, commit = git_checkout(url, cache)
    path = canonical_text(repo, url)
    raw = path.read_text(encoding="utf-8", errors="replace")
    yield clean_gutenberg(raw), {
        "kind": "git", "url": url, "commit": commit, "file": path.name,
        "tags": source.get("tags", []), "split_key": source.get("split_key", url),
    }


def hf_documents(source: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError("HF source requested; rerun with `uv run --with datasets ...`") from exc
    ds = load_dataset(source["dataset"], source.get("config"), split=source.get("split", "train"),
                      streaming=True, revision=source.get("revision"))
    field = source.get("text_field", "text")
    rows = int(source.get("rows", 0))
    for index, row in enumerate(ds):
        if rows and index >= rows:
            break
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        meta = {
            "kind": "hf", "dataset": source["dataset"], "config": source.get("config"),
            "split": source.get("split", "train"), "revision": source.get("revision"),
            "row": index, "field": field, "tags": source.get("tags", []),
        }
        for key in source.get("meta_fields", []):
            if key in row and isinstance(row[key], (str, int, float, bool, type(None))):
                meta[key] = row[key]
        split_key_field = source.get("split_key_field")
        if split_key_field and split_key_field in row:
            meta["split_key"] = str(row[split_key_field])
        yield value.replace("\r\n", "\n").strip() + "\n", meta


def zip_text_documents(source: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    archive = pathlib.Path(source["path"]).expanduser()
    pattern = source.get("member_glob", "**/*.txt")
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            path = pathlib.PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError(f"unsafe ZIP member in {archive}: {info.filename!r}")
            if info.is_dir() or not fnmatch.fnmatch(info.filename, pattern):
                continue
            raw = zf.read(info)
            text = raw.decode(source.get("encoding", "utf-8"), errors="replace")
            text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if not text:
                continue
            yield text + "\n", {
                "kind": "zip_text", "archive": str(archive), "member": info.filename,
                "split_key": info.filename, "tags": source.get("tags", []),
            }


def document_id(meta: dict[str, Any]) -> str:
    stable = str(meta.get("split_key") or json.dumps(meta, sort_keys=True, ensure_ascii=False))
    return sha256(stable.encode("utf-8"))


def document_split(doc_id: str, seed: str, val_basis_points: int,
                   test_basis_points: int) -> str:
    bucket = int.from_bytes(hashlib.sha256(f"{seed}\0{doc_id}".encode()).digest()[:8], "big") % 10_000
    if bucket < test_basis_points:
        return "test"
    if bucket < test_basis_points + val_basis_points:
        return "val"
    return "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ap.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path(".corpus-cache"))
    ap.add_argument("--max-bytes", type=int, default=0, help="0 means no cap")
    ap.add_argument("--split-seed", default="nightroad-corpus-v1")
    ap.add_argument("--val-basis-points", type=int, default=100)
    ap.add_argument("--test-basis-points", type=int, default=100)
    args = ap.parse_args()

    if min(args.val_basis_points, args.test_basis_points) < 0 or \
            args.val_basis_points + args.test_basis_points >= 10_000:
        raise ValueError("validation/test basis points must be nonnegative and sum below 10000")

    config = tomllib.loads(args.manifest.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = args.output.with_suffix(args.output.suffix + ".sources.jsonl")
    spans_path = args.output.with_suffix(args.output.suffix + ".spans.tsv")
    output_tmp = args.output.with_name(args.output.name + ".tmp")
    ledger_tmp = ledger_path.with_name(ledger_path.name + ".tmp")
    spans_tmp = spans_path.with_name(spans_path.name + ".tmp")
    offset = 0
    records: list[dict[str, Any]] = []
    split_counts = {"train": 0, "val": 0, "test": 0}
    split_bytes = {"train": 0, "val": 0, "test": 0}
    with output_tmp.open("wb") as out, spans_tmp.open("w", encoding="utf-8") as spans:
        spans.write("# nightroad-corpus-spans-v1 split\tbody_start\tbody_end\tdocument_id\n")
        for source in config.get("source", []):
            kind = source["kind"]
            if kind == "git":
                docs = git_documents(source, args.cache_dir)
            elif kind == "hf":
                docs = hf_documents(source)
            elif kind == "zip_text":
                docs = zip_text_documents(source)
            else:
                raise ValueError(f"unknown source kind: {kind!r}")
            source_start = offset
            source_cap = int(source.get("max_bytes", 0))
            for text, meta in docs:
                body = text.encode("utf-8")
                delimiter = ("\n\n<<<SOURCE " + json.dumps(meta, sort_keys=True) + ">>>\n\n").encode()
                chunk = delimiter + body
                global_room = args.max_bytes - offset if args.max_bytes else len(chunk)
                source_used = offset - source_start
                source_room = source_cap - source_used if source_cap else len(chunk)
                if len(chunk) > min(global_room, source_room):
                    break
                doc_id = document_id(meta)
                split = document_split(doc_id, args.split_seed,
                                       args.val_basis_points, args.test_basis_points)
                body_start = offset + len(delimiter)
                body_end = body_start + len(body)
                out.write(chunk)
                record = {**meta, "document_id": doc_id, "corpus_split": split,
                          "start": offset, "body_start": body_start, "body_end": body_end,
                          "end": offset + len(chunk),
                          "payload_sha256": sha256(body), "written_sha256": sha256(chunk)}
                records.append(record)
                spans.write(f"{split}\t{body_start}\t{body_end}\t{doc_id}\n")
                split_counts[split] += 1
                split_bytes[split] += len(body)
                offset += len(chunk)
            if args.max_bytes and offset >= args.max_bytes:
                break
    ledger_tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    corpus_hash = sha256_file(output_tmp)
    os.replace(output_tmp, args.output)
    os.replace(ledger_tmp, ledger_path)
    os.replace(spans_tmp, spans_path)
    print(json.dumps({"output": str(args.output), "bytes": offset, "sha256": corpus_hash,
                      "documents": len(records), "ledger": str(ledger_path),
                      "spans": str(spans_path), "split_counts": split_counts,
                      "split_bytes": split_bytes}, sort_keys=True))


if __name__ == "__main__":
    main()
