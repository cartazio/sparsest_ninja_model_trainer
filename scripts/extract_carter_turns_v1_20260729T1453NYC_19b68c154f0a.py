#!/usr/bin/env -S uv run --python 3.12
"""Extract a closed interval of verbatim Carter turns from a Codex JSONL log."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo


AUTHOR = "Carter Schonwald"
OHP_BACKREF = "[backref kind=userText sigil={sigil} nonce={nonce} span=before..after]"


def sha3(data: bytes) -> str:
    return hashlib.sha3_256(data).hexdigest()


def text_fence(text: str) -> str:
    fence = "```"
    while fence in text:
        fence += "`"
    return fence


def user_turn(record: dict, line: int) -> dict | None:
    payload = record.get("payload", {})
    if not (
        record.get("type") == "response_item"
        and payload.get("type") == "message"
        and payload.get("role") == "user"
    ):
        return None
    blocks = payload.get("content", [])
    text = "\n".join(
        block["text"]
        for block in blocks
        if block.get("type") == "input_text" and isinstance(block.get("text"), str)
    )
    return {
        "line": line,
        "timestamp": record.get("timestamp"),
        "id": payload.get("id"),
        "text": text,
    }


def load(source: Path) -> tuple[str, list[dict]]:
    session_id = None
    turns = []
    with source.open("r", encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            record = json.loads(raw)
            if record.get("type") == "session_meta":
                payload = record.get("payload", {})
                session_id = payload.get("id") or payload.get("session_id")
            turn = user_turn(record, line)
            if turn is not None:
                turns.append(turn)
    if not session_id:
        raise ValueError("session_meta id not found")
    return session_id, turns


def closed_interval(turns: list[dict], start_id: str, end_id: str | None) -> list[dict]:
    positions = {turn["id"]: index for index, turn in enumerate(turns)}
    if start_id not in positions:
        raise ValueError(f"start message not found: {start_id}")
    end = len(turns) - 1 if end_id is None else positions.get(end_id)
    if end is None:
        raise ValueError(f"end message not found: {end_id}")
    start = positions[start_id]
    if end < start:
        raise ValueError("end precedes start")
    return turns[start : end + 1]


def render(source: Path, session_id: str, turns: list[dict]) -> str:
    lines = [
        "# Shallow Disco Shuffle — Verbatim Carter Turns",
        "",
        f"Author: {AUTHOR}",
        "",
        f"- Source: `{source}`",
        f"- Session: `{session_id}`",
        f"- Closed interval: `{turns[0]['id']}` … `{turns[-1]['id']}`",
        f"- Turn count: {len(turns)}",
        "- Backrefs: OHP-compatible shape; sigil/nonce are deterministically derived",
        "  compatibility identifiers because Codex does not emit OHP bracket IDs.",
        "",
        "✨🎉",
        "",
        "## Verbatim Carter Turns",
        "",
    ]
    for number, turn in enumerate(turns, 1):
        digest = sha3(f"{session_id}:{turn['id']}".encode())
        sigil, nonce = "🎉", f"codex-{digest[:16]}"
        fence = text_fence(turn["text"])
        lines.extend(
            [
                f'<a id="carter-turn-{turn["id"]}"></a>',
                f"### Carter Turn {number}",
                "",
                OHP_BACKREF.format(sigil=sigil, nonce=nonce),
                "",
                f"- Message: `{turn['id']}`",
                f"- Timestamp: `{turn['timestamp']}`",
                f"- Source line: `{turn['line']}`",
                f"- History: `codex://session/{session_id}/message/{turn['id']}`",
                "",
                f"{fence}text",
                turn["text"],
                fence,
                "",
            ]
        )
    lines.extend(["🎉✨", ""])
    return "\n".join(lines)


def write_hashed(output_dir: Path, content: str) -> Path:
    encoded = content.encode("utf-8")
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M")
    name = f"shallow_disco_shuffle_carter_turns_v1_{stamp}NYC_{sha3(encoded)[:12]}.md"
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / name
    with NamedTemporaryFile("wb", dir=output_dir, delete=False) as draft:
        draft.write(encoded)
        draft_path = Path(draft.name)
    os.replace(draft_path, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--start-id", required=True)
    parser.add_argument("--end-id")
    parser.add_argument("--output-dir", type=Path, default=Path("handoffs"))
    args = parser.parse_args()

    session_id, all_turns = load(args.source)
    turns = closed_interval(all_turns, args.start_id, args.end_id)
    content = render(args.source.resolve(), session_id, turns)
    target = write_hashed(args.output_dir, content)
    assert target.read_text(encoding="utf-8") == content
    print(json.dumps({"output": str(target), "turns": len(turns), "sha3_256": sha3(content.encode())}))


if __name__ == "__main__":
    main()
