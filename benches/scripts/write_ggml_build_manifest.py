#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = "nightroad/llama-ggml-build/v1"


def sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record the exact ggml wrapper binary, source, command, and linked libraries."
    )
    parser.add_argument("binary", type=Path)
    parser.add_argument("wrapper_source", type=Path)
    parser.add_argument("llama_root", type=Path)
    parser.add_argument("llama_build", type=Path)
    parser.add_argument("llama_commit")
    parser.add_argument("output", type=Path)
    parser.add_argument("--compiler", default="c++")
    parser.add_argument("--compile-argument", action="append", default=[])
    parser.add_argument("--recorded-binary", type=Path)
    arguments = parser.parse_args()

    actual_commit = subprocess.run(
        ["git", "-C", str(arguments.llama_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if actual_commit != arguments.llama_commit:
        raise ValueError(
            f"llama commit changed during build: {actual_commit} != {arguments.llama_commit}"
        )
    compiler_version = subprocess.run(
        [arguments.compiler, "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()[0]
    linked_libraries = {}
    for name in ("libggml.so", "libggml-base.so", "libggml-cpu.so"):
        path = arguments.llama_build / "bin" / name
        resolved = path.resolve(strict=True)
        linked_libraries[name] = {
            "path": str(path),
            "resolved_path": str(resolved),
            "sha3_256": sha3_256(resolved),
        }
    cmake_cache = arguments.llama_build / "CMakeCache.txt"
    if not cmake_cache.is_file():
        raise FileNotFoundError(f"missing llama.cpp build cache: {cmake_cache}")

    compile_command = [arguments.compiler, *arguments.compile_argument]
    record = {
        "schema": SCHEMA,
        "author": "Carter Schonwald",
        "binary": str(arguments.recorded_binary or arguments.binary),
        "binary_sha3_256": sha3_256(arguments.binary),
        "wrapper_source": str(arguments.wrapper_source),
        "wrapper_source_sha3_256": sha3_256(arguments.wrapper_source),
        "llama_root": str(arguments.llama_root),
        "llama_commit": actual_commit,
        "llama_build": str(arguments.llama_build),
        "llama_cmake_cache": str(cmake_cache),
        "llama_cmake_cache_sha3_256": sha3_256(cmake_cache),
        "compiler": arguments.compiler,
        "compiler_version": compiler_version,
        "compile_command": compile_command,
        "linked_libraries": linked_libraries,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    encoded = json.dumps(record, sort_keys=True, indent=2) + "\n"
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = arguments.output.with_name(f".{arguments.output.name}.tmp-{os.getpid()}")
    temporary.write_text(encoded, encoding="utf-8", newline="\n")
    os.replace(temporary, arguments.output)
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
