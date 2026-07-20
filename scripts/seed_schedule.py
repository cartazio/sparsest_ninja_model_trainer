#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# ///
"""Domain-separated, reproducible 64-bit seeds for paired experiments."""

from __future__ import annotations

import argparse
import hashlib


DOMAINS = ("run", "init", "data", "dynamics", "electrical")


def derive(master: str, replicate: int, domain: str) -> int:
    message = f"nightroad-seed-v1\0{master}\0{replicate}\0{domain}".encode()
    return int.from_bytes(hashlib.sha3_256(message).digest()[:8], "little")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("replicate", type=int)
    parser.add_argument("--master", default="quiet-cross-factorial-v1")
    args = parser.parse_args()
    if args.replicate < 0:
        parser.error("replicate must be nonnegative")
    print("\t".join(str(derive(args.master, args.replicate, domain)) for domain in DOMAINS))


if __name__ == "__main__":
    main()
