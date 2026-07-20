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
import hashlib
import json
import pathlib
import re
import subprocess
import tomllib
from typing import Any, Iterable


START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)


def run(*argv: str, cwd: pathlib.Path | None = None) -> str:
    return subprocess.run(argv, cwd=cwd, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.strip()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
        "tags": source.get("tags", []),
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
        yield value.replace("\r\n", "\n").strip() + "\n", {
            "kind": "hf", "dataset": source["dataset"], "config": source.get("config"),
            "split": source.get("split", "train"), "revision": source.get("revision"),
            "row": index, "field": field, "tags": source.get("tags", []),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ap.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path(".corpus-cache"))
    ap.add_argument("--max-bytes", type=int, default=0, help="0 means no cap")
    args = ap.parse_args()

    config = tomllib.loads(args.manifest.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = args.output.with_suffix(args.output.suffix + ".sources.jsonl")
    offset = 0
    records: list[dict[str, Any]] = []
    with args.output.open("wb") as out:
        for source in config.get("source", []):
            docs = git_documents(source, args.cache_dir) if source["kind"] == "git" else hf_documents(source)
            for text, meta in docs:
                body = text.encode("utf-8")
                delimiter = ("\n\n<<<SOURCE " + json.dumps(meta, sort_keys=True) + ">>>\n\n").encode()
                chunk = delimiter + body
                if args.max_bytes and offset + len(chunk) > args.max_bytes:
                    room = args.max_bytes - offset
                    if room <= len(delimiter):
                        break
                    chunk = delimiter + body[: room - len(delimiter)]
                out.write(chunk)
                record = {**meta, "start": offset, "end": offset + len(chunk),
                          "payload_sha256": sha256(body), "written_sha256": sha256(chunk)}
                records.append(record)
                offset += len(chunk)
                if args.max_bytes and offset >= args.max_bytes:
                    break
            if args.max_bytes and offset >= args.max_bytes:
                break
    ledger_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    corpus_hash = sha256(args.output.read_bytes())
    print(json.dumps({"output": str(args.output), "bytes": offset, "sha256": corpus_hash,
                      "sources": len(records), "ledger": str(ledger_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
