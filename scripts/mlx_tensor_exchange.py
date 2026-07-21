#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mlx==0.32.0",
# ]
# ///
"""Inspect MLX-readable tensor files and export exact tensors to SafeTensors.

The exchange format is intentionally narrow: MLX-readable GGUF and SafeTensors
are accepted as inputs, while SafeTensors is the only output. Some quantized
GGUF tensor encodings are not readable by MLX. Rust training checkpoints keep
their own optimizer, RNG, sparse-topology, and controller state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

try:
    import mlx.core as mx
except ModuleNotFoundError as exc:
    raise SystemExit(
        "mlx is required; run this PEP 723 script through uv"
    ) from exc


SCHEMA = "nightroad.mlx-tensor-exchange.v1"
INPUT_SUFFIXES = {".gguf", ".safetensors"}
RESERVED_METADATA = {
    "author",
    "schema",
    "source_container",
    "source_path",
    "source_tensors",
}


def load_container(path: Path) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Load an MLX-supported tensor container without evaluating its tensors."""
    if path.suffix.lower() not in INPUT_SUFFIXES:
        supported = ", ".join(sorted(INPUT_SUFFIXES))
        raise ValueError(f"unsupported input suffix {path.suffix!r}; expected {supported}")
    if not path.is_file():
        raise FileNotFoundError(path)
    arrays, metadata = mx.load(path, return_metadata=True)
    if not isinstance(arrays, dict):
        raise TypeError(f"expected named tensors in {path}, got {type(arrays).__name__}")
    return arrays, metadata


def sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_value(value: Any) -> Any:
    """Convert GGUF metadata to bounded JSON without forcing large arrays."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [metadata_value(item) for item in value]
    if isinstance(value, mx.array):
        if value.size <= 64:
            mx.eval(value)
            return value.tolist()
        return {"dtype": str(value.dtype), "shape": list(value.shape)}
    return str(value)


def tensor_record(name: str, value: mx.array) -> dict[str, Any]:
    return {
        "name": name,
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "elements": value.size,
    }


def select_exact(arrays: Mapping[str, mx.array], names: list[str]) -> dict[str, mx.array]:
    missing = [name for name in names if name not in arrays]
    if missing:
        preview = ", ".join(sorted(arrays)[:12])
        raise KeyError(f"unknown tensor(s) {missing!r}; first available names: {preview}")
    return {name: arrays[name] for name in names}


def parse_metadata(items: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"metadata must be KEY=VALUE, got {item!r}")
        if key in RESERVED_METADATA:
            raise ValueError(f"metadata key {key!r} is reserved")
        result[key] = value
    return result


def write_exchange(
    destination: Path,
    arrays: Mapping[str, mx.array],
    metadata: Mapping[str, str],
    *,
    force: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    """Atomically write selected arrays and optionally verify a bit-exact reload."""
    if destination.suffix.lower() != ".safetensors":
        raise ValueError("exchange output must end in .safetensors")
    if not arrays:
        raise ValueError("refusing to write an empty exchange")
    if destination.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {destination}; pass --force explicitly")

    destination.parent.mkdir(parents=True, exist_ok=True)
    selected = dict(arrays)
    mx.eval(*selected.values())
    temporary = destination.with_name(
        f".{destination.stem}.tmp-{os.getpid()}.safetensors"
    )
    verification: dict[str, bool] = {}
    try:
        mx.save_safetensors(temporary, selected, dict(metadata))
        if verify:
            loaded, loaded_metadata = mx.load(temporary, return_metadata=True)
            for name, expected in selected.items():
                actual = loaded[name]
                same_layout = expected.shape == actual.shape and expected.dtype == actual.dtype
                verification[name] = same_layout and bool(
                    mx.array_equal(expected, actual).item()
                )
            if not all(verification.values()) or loaded_metadata != dict(metadata):
                raise RuntimeError(
                    f"SafeTensors verification failed: tensors={verification}, "
                    f"metadata_equal={loaded_metadata == dict(metadata)}"
                )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "output": str(destination),
        "bytes": destination.stat().st_size,
        "sha3_256": sha3_256(destination),
        "verified": verification,
    }


def inspect_command(args: argparse.Namespace) -> None:
    arrays, metadata = load_container(args.source)
    names = args.tensor or sorted(arrays)[: args.limit]
    selected = select_exact(arrays, names)
    result = {
        "source": str(args.source),
        "format": args.source.suffix.lower().lstrip("."),
        "tensor_count": len(arrays),
        "reported_tensor_count": len(selected),
        "metadata": {key: metadata_value(value) for key, value in sorted(metadata.items())},
        "tensors": [tensor_record(name, value) for name, value in selected.items()],
    }
    print(json.dumps(result, indent=2, sort_keys=True))


def export_command(args: argparse.Namespace) -> None:
    arrays, _ = load_container(args.source)
    selected = select_exact(arrays, args.tensor)
    metadata = {
        "author": "Carter Schonwald",
        "schema": SCHEMA,
        "source_container": args.source.suffix.lower().lstrip("."),
        "source_path": str(args.source),
        "source_tensors": json.dumps(args.tensor, separators=(",", ":")),
        **parse_metadata(args.metadata),
    }
    result = write_exchange(
        args.output,
        selected,
        metadata,
        force=args.force,
        verify=not args.no_verify,
    )
    result["tensors"] = [tensor_record(name, value) for name, value in selected.items()]
    print(json.dumps(result, indent=2, sort_keys=True))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser("inspect", help="list metadata and tensor layouts")
    inspect_parser.add_argument("source", type=Path)
    inspect_parser.add_argument(
        "--tensor", action="append", default=[], help="exact tensor name; repeatable"
    )
    inspect_parser.add_argument(
        "--limit", type=int, default=32, help="default tensor listing limit"
    )
    inspect_parser.set_defaults(function=inspect_command)

    export_parser = commands.add_parser(
        "export", help="write exact selected tensors to canonical SafeTensors"
    )
    export_parser.add_argument("source", type=Path)
    export_parser.add_argument("output", type=Path)
    export_parser.add_argument(
        "--tensor", action="append", required=True, help="exact tensor name; repeatable"
    )
    export_parser.add_argument(
        "--metadata", action="append", default=[], metavar="KEY=VALUE"
    )
    export_parser.add_argument("--force", action="store_true")
    export_parser.add_argument("--no-verify", action="store_true")
    export_parser.set_defaults(function=export_command)
    return root


def main() -> None:
    args = parser().parse_args()
    if getattr(args, "limit", 1) < 1:
        raise ValueError("--limit must be positive")
    args.function(args)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
