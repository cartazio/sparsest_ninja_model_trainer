# /// script
# dependencies = ["tzdata>=2025.2"]
# ///

"""Generate a Rust type/definition source map joined with Carter's working notes.

Author: Carter Schonwald

The source map is intentionally lexical rather than a substitute for rustc.
It records declaration locations and signatures; it does not infer semantics.
Curated judgments live in a separate TOML file and retain their declared status.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


AUTHOR = "Carter Schonwald"
NYC = ZoneInfo("America/New_York")
DECLARATION = re.compile(
    r"""^\s*
    (?P<visibility>pub(?:\([^)]*\))?\s+)?
    (?P<qualifiers>(?:(?:async|const|unsafe|extern(?:\s+"[^"]+")?)\s+)*)
    (?P<kind>struct|enum|union|trait|type|fn|mod|macro_rules!)
    \s*!?\s*
    (?P<name>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE,
)
IMPL = re.compile(r"^\s*(?:unsafe\s+)?impl(?:<[^>{}]*>)?\s+(?P<body>.+?)\s*\{?\s*$")


@dataclass(frozen=True)
class Declaration:
    line: int
    kind: str
    name: str
    signature: str


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def tracked_rust_files(repo: Path) -> list[Path]:
    return [
        repo / line
        for line in git(repo, "ls-files", "*.rs").splitlines()
        if line.strip()
    ]


def declaration_signature(lines: list[str], start: int) -> str:
    pieces: list[str] = []
    parens = brackets = angles = 0
    for line in lines[start : min(len(lines), start + 12)]:
        stripped = line.strip()
        if stripped.startswith("//"):
            continue
        pieces.append(stripped)
        parens += stripped.count("(") - stripped.count(")")
        brackets += stripped.count("[") - stripped.count("]")
        angles += stripped.count("<") - stripped.count(">")
        if parens <= 0 and brackets <= 0 and angles <= 0 and (
            "{" in stripped or ";" in stripped or stripped.endswith(")")
        ):
            break
    return " ".join(pieces).replace("|", r"\|")


def declarations(path: Path) -> list[Declaration]:
    lines = path.read_text(encoding="utf-8").splitlines()
    found: list[Declaration] = []
    for index, line in enumerate(lines):
        match = DECLARATION.match(line)
        if match:
            found.append(
                Declaration(
                    line=index + 1,
                    kind=match.group("kind"),
                    name=match.group("name"),
                    signature=declaration_signature(lines, index),
                )
            )
            continue
        impl = IMPL.match(line)
        if impl:
            found.append(
                Declaration(
                    line=index + 1,
                    kind="impl",
                    name=impl.group("body").strip(),
                    signature=declaration_signature(lines, index),
                )
            )
    return found


def source_digest(repo: Path, files: list[Path]) -> str:
    digest = hashlib.sha3_256()
    for path in files:
        relative = path.relative_to(repo).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        payload = path.read_bytes()
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def render_notes(notes: dict[str, object]) -> list[str]:
    out = ["## Positive frame", ""]
    for frame in notes.get("frame", []):
        assert isinstance(frame, dict)
        out.extend(
            [
                f"### {frame['title']}",
                "",
                str(frame["statement"]),
                "",
                f"Status: `{frame.get('status', 'working frame')}`.",
                "",
            ]
        )
        evidence = frame.get("evidence", [])
        if evidence:
            out.append("Evidence anchors:")
            out.append("")
            out.extend(f"- `{item}`" for item in evidence)
            out.append("")

    out.extend(["## Cool mechanisms and invitations", ""])
    for item in notes.get("cool", []):
        assert isinstance(item, dict)
        out.extend(
            [
                f"### {item['name']}",
                "",
                str(item["note"]),
                "",
                f"Status: `{item['status']}`.",
                "",
            ]
        )
        anchors = item.get("anchors", [])
        if anchors:
            out.extend(["Anchors:", ""])
            out.extend(f"- `{anchor}`" for anchor in anchors)
            out.append("")
        next_moves = item.get("next_moves", [])
        if next_moves:
            out.extend(["Invitations:", ""])
            out.extend(f"- {move}" for move in next_moves)
            out.append("")
    return out


def render_source_map(
    repo: Path, files: list[Path], notes: dict[str, object], generated: datetime
) -> str:
    meta = notes.get("meta", {})
    assert isinstance(meta, dict)
    focus = {
        (repo / str(path)).resolve()
        for path in notes.get("map", {}).get("focus", [])  # type: ignore[union-attr]
    }
    ordered = sorted(files, key=lambda path: (path.resolve() not in focus, path.as_posix()))
    digest = source_digest(repo, files)
    head = git(repo, "rev-parse", "--short=12", "HEAD")
    dirty = bool(git(repo, "status", "--porcelain"))
    lines = [
        "# Rust powers map and cool-stuff notebook",
        "",
        f"Author: {AUTHOR}",
        "",
        f"Generated: {generated.isoformat()}",
        "",
        f"Repository HEAD: `{head}`; working tree: `{'dirty' if dirty else 'clean'}`.",
        "",
        f"Tracked Rust source digest (SHA3-256): `{digest}`.",
        "",
        str(
            meta.get(
                "scope_note",
                "Declarations are generated evidence; working notes are explicitly curated judgment.",
            )
        ),
        "",
    ]
    lines.extend(render_notes(notes))
    lines.extend(
        [
            "## Types and definitions",
            "",
            "Focused files appear first. Links point to the declaration line in the current tree.",
            "",
        ]
    )
    for path in ordered:
        relative = path.relative_to(repo).as_posix()
        items = declarations(path)
        if not items:
            continue
        marker = " — **focus**" if path.resolve() in focus else ""
        lines.extend([f"### `{relative}`{marker}", ""])
        lines.extend(["| Kind | Name | Source | Signature |", "|---|---|---|---|"])
        for item in items:
            link = f"[line {item.line}](../{relative}#L{item.line})"
            signature = item.signature.replace("`", r"\`")
            lines.append(
                f"| `{item.kind}` | `{item.name}` | {link} | `{signature}` |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def atomic_write_hashed(output_dir: Path, stem: str, content: str, generated: datetime) -> Path:
    payload = content.encode("utf-8")
    short_hash = hashlib.sha3_256(payload).hexdigest()[:12]
    timestamp = generated.strftime("%Y%m%dT%H%M")
    destination = output_dir / f"{stem}_v1_{timestamp}NYC_{short_hash}.md"
    output_dir.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != payload:
            raise RuntimeError(f"hash-named destination differs: {destination}")
        return destination
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{stem}---draft-", suffix=".md", dir=output_dir
    )
    try:
        with os.fdopen(descriptor, "wb") as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    repo = args.repo.resolve()
    notes_path = args.notes.resolve()
    output_dir = (args.output_dir or repo / "notes").resolve()
    notes = tomllib.loads(notes_path.read_text(encoding="utf-8"))
    generated = datetime.now(NYC).replace(microsecond=0)
    content = render_source_map(repo, tracked_rust_files(repo), notes, generated)
    destination = atomic_write_hashed(
        output_dir, "rust_powers_map", content, generated
    )
    print(destination)


if __name__ == "__main__":
    main()
