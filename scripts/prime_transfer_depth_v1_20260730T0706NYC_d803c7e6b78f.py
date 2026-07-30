"""Exact receptive-transfer depths for cycling aligned prime blocks.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse


def source_mask(token: int, tokens: int, width: int, causal: bool) -> int:
    start = token // width * width
    end = token + 1 if causal else min(start + width, tokens)
    return ((1 << (end - start)) - 1) << start


def propagate(receptive: list[int], tokens: int, width: int, causal: bool) -> list[int]:
    result: list[int] = []
    for output in range(tokens):
        sources = source_mask(output, tokens, width, causal)
        merged = 0
        while sources:
            least = sources & -sources
            source = least.bit_length() - 1
            merged |= receptive[source]
            sources ^= least
        result.append(merged)
    return result


def first_depths(tokens: int, cycle: list[int], max_depth: int, causal: bool) -> None:
    receptive = [1 << token for token in range(tokens)]
    full = (1 << tokens) - 1
    found: dict[str, int] = {}
    relation = "causal" if causal else "dense"
    print(f"relation={relation} tokens={tokens} cycle={cycle}")
    for depth in range(1, max_depth + 1):
        width = cycle[(depth - 1) % len(cycle)]
        receptive = propagate(receptive, tokens, width, causal)
        full_outputs = sum(mask == full for mask in receptive)
        metrics = {
            "left_input_reaches_right_output": bool(receptive[-1] & 1),
            "right_input_reaches_left_output": bool(receptive[0] & (1 << (tokens - 1))),
            "some_output_has_full_sequence": full_outputs > 0,
            "all_outputs_have_full_sequence": full_outputs == tokens,
        }
        for name, satisfied in metrics.items():
            if satisfied and name not in found:
                found[name] = depth
                print(
                    f"first {name} depth={depth} width={width} "
                    f"full_outputs={full_outputs}"
                )
    for name in [
        "left_input_reaches_right_output",
        "right_input_reaches_left_output",
        "some_output_has_full_sequence",
        "all_outputs_have_full_sequence",
    ]:
        if name not in found:
            print(f"first {name} depth=none<={max_depth}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--cycle", default="29,37,53,71,89")
    parser.add_argument("--max-depth", type=int, default=71)
    args = parser.parse_args()
    cycle = [int(width) for width in args.cycle.split(",")]
    if args.tokens <= 0 or args.max_depth <= 0 or any(width <= 0 for width in cycle):
        raise ValueError("tokens, widths, and max depth must be positive")
    first_depths(args.tokens, cycle, args.max_depth, causal=False)
    first_depths(args.tokens, cycle, args.max_depth, causal=True)


if __name__ == "__main__":
    main()
