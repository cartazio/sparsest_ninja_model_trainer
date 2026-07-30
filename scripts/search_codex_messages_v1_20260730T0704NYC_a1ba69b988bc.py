"""Search message records in Codex rollout JSONL files.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def message_text(record: object) -> tuple[str, str] | None:
    if not isinstance(record, dict) or record.get("type") != "response_item":
        return None
    payload = record.get("payload")
    if not isinstance(payload, dict) or payload.get("type") != "message":
        return None
    role = payload.get("role")
    content = payload.get("content")
    if not isinstance(role, str) or not isinstance(content, list):
        return None
    pieces = [
        item["text"]
        for item in content
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    ]
    return role, "\n".join(pieces)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--pattern", required=True)
    parser.add_argument("--roles", default="user,assistant")
    args = parser.parse_args()

    pattern = re.compile(args.pattern, re.IGNORECASE | re.DOTALL)
    roles = set(args.roles.split(","))
    for path in args.paths:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                try:
                    message = message_text(json.loads(line))
                except json.JSONDecodeError:
                    continue
                if message is None:
                    continue
                role, text = message
                if role not in roles or pattern.search(text) is None:
                    continue
                print(f"{path}:{line_number}\t{role}")
                print(text)
                print("---")


if __name__ == "__main__":
    main()
