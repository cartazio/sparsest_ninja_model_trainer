#!/usr/bin/env python3
"""Render admissible attention JSONL measurements to a dependency-free SVG."""

from __future__ import annotations

import json
import math
import pathlib
import sys


def fail(message: str) -> None:
    raise SystemExit(message)


if len(sys.argv) != 3:
    fail("usage: plot_attention_results.py RESULTS.jsonl OUTPUT.svg")

source = pathlib.Path(sys.argv[1])
destination = pathlib.Path(sys.argv[2])
rows = []
for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("admissible") is not True:
        continue
    elapsed = row.get("ns_per_iteration")
    tokens = row.get("tokens") or row.get("kv_end")
    logical_edges = row.get("logical_edges")
    if elapsed is None or tokens is None:
        continue
    if not isinstance(logical_edges, int) or logical_edges <= 0:
        fail(
            f"line {line_number}: admissible timing lacks a positive logical_edges count"
        )
    ordinate = elapsed / logical_edges
    recorded_ordinate = row.get("ns_per_logical_edge")
    if recorded_ordinate is not None and not math.isclose(
        ordinate, recorded_ordinate, rel_tol=1.0e-12, abs_tol=0.0
    ):
        fail(f"line {line_number}: ns_per_logical_edge is inconsistent")
    label = "/".join(
        str(row.get(field, "NA"))
        for field in ("backend", "support_kind", "schedule", "threads")
    )
    rows.append((float(tokens), float(ordinate), label))

if not rows:
    fail("no rows marked admissible=true with timing and token/KV dimensions")
if any(x <= 0 or y <= 0 for x, y, _ in rows):
    fail("log-scale plot requires positive dimensions and measurements")

width, height = 1100, 680
left, right, top, bottom = 90, 300, 50, 80
plot_width = width - left - right
plot_height = height - top - bottom
x_values = [math.log10(row[0]) for row in rows]
y_values = [math.log10(row[1]) for row in rows]
x_min, x_max = min(x_values), max(x_values)
y_min, y_max = min(y_values), max(y_values)
if x_min == x_max:
    x_min -= 0.5
    x_max += 0.5
if y_min == y_max:
    y_min -= 0.5
    y_max += 0.5


def x_position(value: float) -> float:
    return left + (math.log10(value) - x_min) / (x_max - x_min) * plot_width


def y_position(value: float) -> float:
    return top + (y_max - math.log10(value)) / (y_max - y_min) * plot_height


groups: dict[str, list[tuple[float, float]]] = {}
for x, y, label in rows:
    groups.setdefault(label, []).append((x, y))
palette = [
    "#0066cc",
    "#d1495b",
    "#2a9d8f",
    "#7b2cbf",
    "#e76f51",
    "#4d908e",
    "#f4a261",
    "#577590",
]

svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
    f'viewBox="0 0 {width} {height}">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<text x="90" y="26" font-family="sans-serif" font-size="18">'
    "Attention benchmark: admissible measurements only</text>",
    f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" '
    f'y2="{top + plot_height}" stroke="#222"/>',
    f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#222"/>',
]
for tick in range(6):
    fraction = tick / 5
    x_log = x_min + fraction * (x_max - x_min)
    x = left + fraction * plot_width
    svg.extend(
        [
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" '
            'stroke="#ddd"/>',
            f'<text x="{x:.2f}" y="{top + plot_height + 24}" text-anchor="middle" '
            f'font-family="monospace" font-size="12">{10 ** x_log:.3g}</text>',
        ]
    )
    y_log = y_max - fraction * (y_max - y_min)
    y = top + fraction * plot_height
    svg.extend(
        [
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" '
            'stroke="#ddd"/>',
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-family="monospace" font-size="12">{10 ** y_log:.3g}</text>',
        ]
    )

legend_x = left + plot_width + 24
for index, (label, points) in enumerate(sorted(groups.items())):
    color = palette[index % len(palette)]
    points.sort()
    coordinates = " ".join(
        f"{x_position(x):.2f},{y_position(y):.2f}" for x, y in points
    )
    svg.append(
        f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="2"/>'
    )
    for x, y in points:
        svg.append(
            f'<circle cx="{x_position(x):.2f}" cy="{y_position(y):.2f}" r="3.5" '
            f'fill="{color}"/>'
        )
    legend_y = top + 18 + index * 24
    svg.extend(
        [
            f'<line x1="{legend_x}" y1="{legend_y - 4}" x2="{legend_x + 24}" '
            f'y2="{legend_y - 4}" stroke="{color}" stroke-width="3"/>',
            f'<text x="{legend_x + 32}" y="{legend_y}" font-family="sans-serif" '
            f'font-size="11">{label}</text>',
        ]
    )

svg.extend(
    [
        f'<text x="{left + plot_width / 2}" y="{height - 24}" text-anchor="middle" '
        'font-family="sans-serif" font-size="14">tokens / visible KV (log scale)</text>',
        f'<text x="22" y="{top + plot_height / 2}" text-anchor="middle" '
        'transform="rotate(-90 22 '
        f'{top + plot_height / 2})" font-family="sans-serif" font-size="14">'
        "ns per logical edge (log scale)</text>",
        "</svg>",
    ]
)
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text("\n".join(svg), encoding="utf-8")
print(destination)
