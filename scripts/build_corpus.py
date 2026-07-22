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
import collections
import email.policy
import fnmatch
import hashlib
import html
import html.parser
import json
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import tomllib
import urllib.request
import zipfile
from email.parser import BytesHeaderParser, BytesParser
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


def sha1_file(path: pathlib.Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_verified(url: str, destination: pathlib.Path, expected_sha1: str) -> pathlib.Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha1_file(destination) == expected_sha1:
        return destination
    part = destination.with_name(destination.name + ".part")
    with urllib.request.urlopen(url) as response, part.open("wb") as output:
        shutil.copyfileobj(response, output, length=8 << 20)
    actual = sha1_file(part)
    if actual != expected_sha1:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-1 mismatch for {url}: expected {expected_sha1}, got {actual}")
    os.replace(part, destination)
    return destination


def internet_archive_file(source: dict[str, Any], cache: pathlib.Path) -> pathlib.Path:
    item = source["item"]
    filename = source["file"]
    url = f"https://archive.org/download/{item}/{filename}"
    return download_verified(url, cache / "internet-archive" / filename, source["sha1"])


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


def normalize_message_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"(?m)^>From ", "From ", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{5,}", "\n\n\n", text).strip()


def message_header(message: Any, name: str) -> str:
    value = message.get(name, "")
    return normalize_message_text(str(value))


def message_plain_bytes(message: Any) -> tuple[bytes, list[str]]:
    parts = message.walk() if message.is_multipart() else (message,)
    bodies: list[bytes] = []
    declared_charsets: list[str] = []
    for part in parts:
        if part.get_content_type() != "text/plain" or part.get_content_disposition() == "attachment":
            continue
        charset = part.get_content_charset()
        if charset:
            declared_charsets.append(charset)
        payload = part.get_payload(decode=True)
        if payload is None:
            undecoded = part.get_payload()
            payload = undecoded.encode("utf-8", errors="surrogateescape") \
                if isinstance(undecoded, str) else b""
        if payload.strip():
            bodies.append(payload)
    body = b"\n\n".join(bodies)
    if body.startswith(b">From "):
        body = body[1:]
    body = body.replace(b"\n>From ", b"\nFrom ")
    if body and not body.endswith((b"\n", b"\r")):
        body += b"\n"
    return body, sorted(set(declared_charsets))


def normalized_subject(subject: str) -> str:
    return re.sub(r"^(?:(?:re|fwd?|aw)\s*:\s*)+", "", subject, flags=re.I).strip()


def thread_coordinates(message_id: str, references: str) -> tuple[str, str]:
    reference_ids = re.findall(r"<[^>]+>", references)
    if not reference_ids and references.strip():
        reference_ids = references.split()
    if reference_ids:
        return reference_ids[0], reference_ids[-1]
    return message_id, ""


def thread_key(channel: str, subject: str, message_id: str, references: str) -> str:
    root, _parent = thread_coordinates(message_id, references)
    if not root:
        root = normalized_subject(subject)
    return f"{channel}\0{root}"


def sample_selected(source: dict[str, Any], stable_key: str) -> bool:
    basis_points = int(source.get("sample_basis_points", 10_000))
    if not 0 <= basis_points <= 10_000:
        raise ValueError(f"sample_basis_points must be in [0, 10000], got {basis_points}")
    if basis_points == 10_000:
        return True
    seed = str(source["sample_seed"])
    preimage = f"nightroad.corpus.thread-sample.v1\0{seed}\0{stable_key}".encode()
    bucket = int.from_bytes(hashlib.sha3_256(preimage).digest()[:8], "big") % 10_000
    return bucket < basis_points


def ordered_thread_documents(
        source: dict[str, Any],
        threads: dict[str, list[tuple[bytes, dict[str, Any]]]],
) -> Iterable[tuple[bytes, dict[str, Any]]]:
    minimum = int(source.get("min_thread_messages", 1))
    seed = str(source.get("sample_seed", "unshuffled"))
    eligible = [(key, documents) for key, documents in threads.items()
                if len(documents) >= minimum]
    eligible.sort(key=lambda item: hashlib.sha3_256(
        f"nightroad.corpus.thread-order.v1\0{seed}\0{item[0]}".encode()).digest())
    for _key, documents in eligible:
        yield from documents


def formatted_message(channel_kind: str, channel: str, author: str, recipient: str,
                      date: str, subject: str, body: bytes) -> bytes:
    fields = [f"From: {author}"]
    if channel_kind == "Newsgroup":
        fields.append(f"Newsgroup: {channel}")
    else:
        fields.append(f"To: {recipient or channel}")
    if date:
        fields.append(f"Date: {date}")
    if subject:
        fields.append(f"Subject: {subject}")
    envelope = ("\n".join(fields) + "\n\n").encode("utf-8", errors="replace")
    return envelope + body


def iter_mbox_bytes(stream: Any) -> Iterable[bytes]:
    message: list[bytes] = []
    for line in stream:
        if line.startswith(b"From "):
            if message:
                yield b"".join(message)
                message = []
        else:
            message.append(line)
    if message:
        yield b"".join(message)


def internet_archive_mbox_documents(source: dict[str, Any], cache: pathlib.Path) \
        -> Iterable[tuple[bytes, dict[str, Any]]]:
    archive = internet_archive_file(source, cache)
    channel = source["channel"]
    channel_kind = source.get("channel_kind", "Newsgroup")
    threads: dict[str, list[tuple[bytes, dict[str, Any]]]] = collections.defaultdict(list)
    seen_messages: set[str] = set()
    with zipfile.ZipFile(archive) as zf:
        member = source.get("member")
        if member is None:
            candidates = [info.filename for info in zf.infolist()
                          if not info.is_dir() and info.filename.endswith(".mbox")]
            if len(candidates) != 1:
                raise RuntimeError(f"expected one mbox in {archive}, found {candidates!r}")
            member = candidates[0]
        path = pathlib.PurePosixPath(member)
        if path.is_absolute() or ".." in path.parts:
            raise RuntimeError(f"unsafe ZIP member in {archive}: {member!r}")
        with zf.open(member) as stream:
            for index, raw in enumerate(iter_mbox_bytes(stream)):
                header = BytesHeaderParser(policy=email.policy.default).parsebytes(raw)
                author = message_header(header, "From")
                recipient = message_header(header, "To")
                date = message_header(header, "Date")
                subject = message_header(header, "Subject")
                message_id = message_header(header, "Message-ID")
                references = message_header(header, "References") or \
                    message_header(header, "In-Reply-To")
                root_message_id, parent_message_id = thread_coordinates(message_id, references)
                stable_thread = thread_key(channel, subject, message_id, references)
                if not sample_selected(source, stable_thread):
                    continue
                stable_message = message_id or sha256(raw)
                if stable_message in seen_messages:
                    continue
                seen_messages.add(stable_message)
                message = BytesParser(policy=email.policy.default).parsebytes(raw)
                body, declared_charsets = message_plain_bytes(message)
                if not body:
                    continue
                formatted = formatted_message(channel_kind, channel, author, recipient,
                                              date, subject, body)
                metadata = {
                    "kind": "internet_archive_mbox", "item": source["item"],
                    "file": source["file"], "archive_sha1": source["sha1"],
                    "member": member, "message": index, "channel": channel,
                    "channel_kind": channel_kind, "author": author, "recipient": recipient,
                    "date": date, "declared_charsets": declared_charsets,
                    "subject": subject, "message_id": message_id,
                    "normalized_subject": normalized_subject(subject),
                    "references": references, "root_message_id": root_message_id,
                    "parent_message_id": parent_message_id,
                    "source_payload_sha256": sha256(body),
                    "document_key": f"{source['item']}\0{member}\0{message_id or index}",
                    "thread_id": sha256(stable_thread.encode("utf-8")),
                    "split_key": stable_thread,
                    "tags": source.get("tags", []),
                }
                threads[stable_thread].append((formatted, metadata))
    yield from ordered_thread_documents(source, threads)


class MessageHTMLText(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br":
            self.parts.append("\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in {"blockquote", "div", "p", "pre", "table", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"blockquote", "div", "li", "p", "pre", "table", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def text(self) -> str:
        return normalize_message_text("".join(self.parts).replace("\xa0", " "))


def html_fragment_text(fragment: str) -> str:
    parser = MessageHTMLText()
    parser.feed(fragment)
    parser.close()
    return parser.text()


def sympa_header(page: str, name: str) -> str:
    match = re.search(rf"<li><strong>{re.escape(name)}</strong>:\s*(.*?)</li>",
                      page, flags=re.I | re.S)
    return html_fragment_text(match.group(1)) if match else ""


def internet_archive_sympa_documents(source: dict[str, Any], cache: pathlib.Path) \
        -> Iterable[tuple[bytes, dict[str, Any]]]:
    archive = internet_archive_file(source, cache)
    channel = source["channel"]
    channel_kind = source.get("channel_kind", "Mailing-List")
    threads: dict[str, list[tuple[bytes, dict[str, Any]]]] = collections.defaultdict(list)
    seen_messages: set[str] = set()
    member_pattern = re.compile(source.get(
        "member_regex", rf"^{re.escape(channel)}/[0-9]{{4}}-[0-9]{{2}}/msg[0-9]+\.html$"))
    with tarfile.open(archive, "r|gz") as tf:
        index = 0
        for member in tf:
            if not member.isfile() or not member_pattern.match(member.name):
                continue
            path = pathlib.PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError(f"unsafe tar member in {archive}: {member.name!r}")
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            page = extracted.read().decode("utf-8", errors="replace")
            body_match = re.search(
                r"<!--X-Body-of-Message-->(.*?)<!--X-Body-of-Message-End-->",
                page, flags=re.S)
            if body_match is None:
                continue
            subject = sympa_header(page, "Subject")
            author = sympa_header(page, "From")
            recipient = sympa_header(page, "To")
            date = sympa_header(page, "Date")
            message_match = re.search(r"<!--X-Message-Id:\s*(.*?)\s*-->", page, flags=re.S)
            message_id = html.unescape(message_match.group(1)).strip() if message_match else ""
            references = " ".join(html.unescape(value).strip() for value in
                                  re.findall(r"<!--X-Reference:\s*(.*?)\s*-->", page, flags=re.S))
            root_message_id, parent_message_id = thread_coordinates(message_id, references)
            stable_thread = thread_key(channel, subject, message_id, references)
            if not sample_selected(source, stable_thread):
                continue
            stable_message = message_id or sha256(member.name.encode("utf-8"))
            if stable_message in seen_messages:
                continue
            seen_messages.add(stable_message)
            body = html_fragment_text(body_match.group(1))
            if not body:
                continue
            month_match = re.search(r"/([0-9]{4}-[0-9]{2})/", member.name)
            month = month_match.group(1) if month_match else ""
            body_bytes = body.encode("utf-8")
            formatted = formatted_message(channel_kind, channel, author, recipient,
                                          date, subject, body_bytes)
            metadata = {
                "kind": "internet_archive_sympa", "item": source["item"],
                "file": source["file"], "archive_sha1": source["sha1"],
                "member": member.name, "message": index, "channel": channel,
                "channel_kind": channel_kind, "month": month, "author": author,
                "recipient": recipient,
                "date": date, "subject": subject, "message_id": message_id,
                "normalized_subject": normalized_subject(subject),
                "references": references, "root_message_id": root_message_id,
                "parent_message_id": parent_message_id,
                "source_payload_sha256": sha256(body_bytes),
                "document_key": f"{source['item']}\0{member.name}\0{message_id or index}",
                "thread_id": sha256(stable_thread.encode("utf-8")),
                "split_key": stable_thread,
                "tags": source.get("tags", []),
            }
            threads[stable_thread].append((formatted, metadata))
            index += 1
    yield from ordered_thread_documents(source, threads)


def shuffled_documents(documents: Iterable[tuple[str | bytes, dict[str, Any]]], seed: str) \
        -> Iterable[tuple[str | bytes, dict[str, Any]]]:
    materialized = list(documents)
    materialized.sort(key=lambda document: hashlib.sha256(
        f"{seed}\0{document_id(document[1])}".encode("utf-8")).digest())
    return materialized


def document_id(meta: dict[str, Any]) -> str:
    stable = str(meta.get("document_key") or meta.get("split_key") or
                 json.dumps(meta, sort_keys=True, ensure_ascii=False))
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
    ap.add_argument("--max-bytes", type=int, default=None,
                    help="override manifest build.target_bytes; 0 means no cap")
    ap.add_argument("--split-seed", default=None,
                    help="override manifest build.split_seed")
    ap.add_argument("--val-basis-points", type=int, default=None)
    ap.add_argument("--test-basis-points", type=int, default=None)
    args = ap.parse_args()

    config = tomllib.loads(args.manifest.read_text(encoding="utf-8"))
    build = config.get("build", {})
    if args.max_bytes is None:
        args.max_bytes = int(build.get("target_bytes", 0))
    if args.split_seed is None:
        args.split_seed = str(build.get("split_seed", "nightroad-corpus-v1"))
    if args.val_basis_points is None:
        args.val_basis_points = int(build.get("val_basis_points", 100))
    if args.test_basis_points is None:
        args.test_basis_points = int(build.get("test_basis_points", 100))

    if min(args.val_basis_points, args.test_basis_points) < 0 or \
            args.val_basis_points + args.test_basis_points >= 10_000:
        raise ValueError("validation/test basis points must be nonnegative and sum below 10000")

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
    stop_all_sources = False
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
            elif kind == "internet_archive_mbox":
                docs = internet_archive_mbox_documents(source, args.cache_dir)
            elif kind == "internet_archive_sympa":
                docs = internet_archive_sympa_documents(source, args.cache_dir)
            else:
                raise ValueError(f"unknown source kind: {kind!r}")
            if source.get("shuffle_seed"):
                docs = shuffled_documents(docs, str(source["shuffle_seed"]))
            source_start = offset
            source_cap = int(source.get("max_bytes", 0))
            for text, meta in docs:
                body = text if isinstance(text, bytes) else text.encode("utf-8")
                doc_id = document_id(meta)
                if source.get("compact_delimiter"):
                    delimiter = f"\n\n<<<SOURCE {doc_id}>>>\n\n".encode()
                else:
                    delimiter = ("\n\n<<<SOURCE " + json.dumps(meta, sort_keys=True) +
                                 ">>>\n\n").encode()
                chunk = delimiter + body
                global_room = args.max_bytes - offset if args.max_bytes else len(chunk)
                source_used = offset - source_start
                source_room = source_cap - source_used if source_cap else len(chunk)
                if len(chunk) > min(global_room, source_room):
                    if args.max_bytes and len(chunk) > global_room:
                        stop_all_sources = True
                    break
                split_stable = str(meta.get("split_key") or doc_id)
                split_id = sha256(split_stable.encode("utf-8"))
                split = document_split(split_id, args.split_seed,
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
            if stop_all_sources or (args.max_bytes and offset >= args.max_bytes):
                break
    ledger_tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    corpus_hash = sha256_file(output_tmp)
    os.replace(output_tmp, args.output)
    os.replace(ledger_tmp, ledger_path)
    os.replace(spans_tmp, spans_path)
    print(json.dumps({"output": str(args.output), "bytes": offset, "sha256": corpus_hash,
                      "manifest": str(args.manifest), "target_bytes": args.max_bytes,
                      "split_seed": args.split_seed,
                      "documents": len(records), "ledger": str(ledger_path),
                      "spans": str(spans_path), "split_counts": split_counts,
                      "split_bytes": split_bytes}, sort_keys=True))


if __name__ == "__main__":
    main()
