#!/usr/bin/env python3

import argparse
import hashlib
import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Atomically stamp a finished artifact with Carter's archive convention."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("description")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--output-directory", type=Path)
    arguments = parser.parse_args()

    if arguments.version < 0:
        raise ValueError("version must be non-negative")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", arguments.description):
        raise ValueError("description may contain only letters, digits, underscore, and hyphen")
    payload = arguments.source.read_bytes()
    digest = hashlib.sha3_256(payload).hexdigest()[:12]
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M00")
    suffix = "".join(arguments.source.suffixes)
    destination_directory = arguments.output_directory or arguments.source.parent
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination = destination_directory / (
        f"{arguments.description}_v{arguments.version}_{timestamp}NYC_{digest}{suffix}"
    )
    if destination.exists():
        if destination.read_bytes() != payload:
            raise FileExistsError(f"{destination} exists with different contents")
        arguments.source.unlink()
    else:
        os.replace(arguments.source, destination)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
