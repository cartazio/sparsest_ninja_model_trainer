#!/usr/bin/env python3

import argparse
import json
import math
import struct
from pathlib import Path


SCHEMA = "nightroad/attention-correctness-result/v1"


def read_f32le(path: Path) -> tuple[float, ...]:
    payload = path.read_bytes()
    if len(payload) % 4 != 0:
        raise ValueError(f"{path} has {len(payload)} bytes, not a multiple of four")
    return tuple(value[0] for value in struct.iter_unpack("<f", payload))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare a backend attention output with the recorded scalar fixture."
    )
    parser.add_argument("expected", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--absolute-tolerance", type=float, default=1.0e-4)
    parser.add_argument("--relative-tolerance", type=float, default=1.0e-4)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    expected = read_f32le(arguments.expected)
    actual = read_f32le(arguments.actual)
    if len(expected) != len(actual):
        raise ValueError(
            f"element-count mismatch: expected {len(expected)}, actual {len(actual)}"
        )

    mismatch_count = 0
    max_absolute_error = 0.0
    max_relative_error = 0.0
    squared_error = 0.0
    worst_index = None
    finite = True
    for index, (reference, observed) in enumerate(zip(expected, actual)):
        finite = finite and math.isfinite(reference) and math.isfinite(observed)
        absolute_error = abs(reference - observed)
        relative_error = absolute_error / max(abs(reference), float.fromhex("0x1p-126"))
        squared_error += absolute_error * absolute_error
        if absolute_error > max_absolute_error:
            max_absolute_error = absolute_error
            worst_index = index
        max_relative_error = max(max_relative_error, relative_error)
        allowed = arguments.absolute_tolerance + arguments.relative_tolerance * abs(reference)
        mismatch_count += int(not math.isfinite(absolute_error) or absolute_error > allowed)

    result = {
        "schema": SCHEMA,
        "expected": str(arguments.expected),
        "actual": str(arguments.actual),
        "elements": len(expected),
        "absolute_tolerance": arguments.absolute_tolerance,
        "relative_tolerance": arguments.relative_tolerance,
        "finite": finite,
        "mismatch_count": mismatch_count,
        "max_absolute_error": max_absolute_error,
        "max_relative_error": max_relative_error,
        "rms_error": math.sqrt(squared_error / len(expected)) if expected else 0.0,
        "worst_index": worst_index,
        "admitted": finite and mismatch_count == 0,
    }
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
    if arguments.output is not None:
        arguments.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result["admitted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
