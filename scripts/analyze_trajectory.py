#!/usr/bin/env python3
"""Order statistics and arrival/recovery diagnostics for NightRoad metric logs.

Segments are joined on optimizer step.  A segment's wall offset converts its local
timer into cumulative experiment wall time without altering the source log.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
from dataclasses import dataclass
from typing import Iterable


METRIC_ROW = re.compile(r"^[0-9]+\t")
UPDATE_ROW = re.compile(r"^UPDATE\t")
FIELDS = (
    "step", "task", "val", "density_pct", "lambda", "ratio_set",
    "nursery_pct", "young_pct", "tenured_pct", "wall_s",
)


@dataclass(frozen=True)
class Observation:
    step: int
    wall_s: float
    value: float


def read_segment(spec: str) -> list[dict[str, float | int | None]]:
    text_path, separator, text_offset = spec.rpartition("@")
    if not separator:
        text_path, text_offset = spec, "0"
    path = pathlib.Path(text_path)
    wall_offset = float(text_offset)
    by_step: dict[int, dict[str, float | int | None]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            if UPDATE_ROW.match(line):
                values = line.rstrip("\n").split("\t")
                if len(values) != 5:
                    continue
                try:
                    step, task, wall = int(values[1]), float(values[2]), float(values[3])
                except ValueError:
                    continue
                row = by_step.setdefault(step, {"step": step})
                row.update({
                    "task": task, "wall_s": wall,
                    "wall_total_s": wall + wall_offset, "task_exact": 1,
                })
                continue
            if not METRIC_ROW.match(line):
                continue
            values = line.rstrip("\n").split("\t")
            if len(values) != len(FIELDS):
                continue
            try:
                parsed: dict[str, float | int | None] = {"step": int(values[0])}
                for field, value in zip(FIELDS[1:], values[1:]):
                    if value == "NA":
                        parsed[field] = None
                        continue
                    number = float(value)
                    parsed[field] = number if math.isfinite(number) else None
            except ValueError:
                continue
            step = int(parsed["step"])
            row = by_step.setdefault(step, {"step": step})
            if row.get("task_exact"):
                parsed.pop("task")
                parsed.pop("wall_s")
            row.update(parsed)
            wall = row.get("wall_s")
            row["wall_total_s"] = None if wall is None else float(wall) + wall_offset
    return [by_step[step] for step in sorted(by_step)]


def join_segments(specs: Iterable[str]) -> list[dict[str, float | int | None]]:
    by_step: dict[int, dict[str, float | int | None]] = {}
    for spec in specs:
        for row in read_segment(spec):
            by_step[int(row["step"])] = row
    return [by_step[step] for step in sorted(by_step)]


def observations(
    rows: Iterable[dict[str, float | int | None]], field: str,
) -> list[Observation]:
    result = []
    for row in rows:
        value, wall = row.get(field), row.get("wall_total_s")
        if value is not None and wall is not None:
            result.append(Observation(int(row["step"]), float(wall), float(value)))
    return result


def quantile_type7(sorted_values: list[float], probability: float) -> float:
    """R/NumPy-style linear quantile: h=(n-1)p, interpolate adjacent values."""
    if not sorted_values:
        raise ValueError("quantile of empty sample")
    h = (len(sorted_values) - 1) * probability
    lower = math.floor(h)
    upper = math.ceil(h)
    fraction = h - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def threshold_stats(points: list[Observation], threshold: float) -> dict[str, object]:
    below = [point for point in points if point.value <= threshold]
    first = below[0] if below else None
    episodes: list[dict[str, object]] = []
    if first is not None:
        in_excursion = False
        start: Observation | None = None
        for point in points[points.index(first) + 1:]:
            if point.value > threshold and not in_excursion:
                start, in_excursion = point, True
            elif point.value <= threshold and in_excursion:
                assert start is not None
                episodes.append({
                    "start_step": start.step,
                    "start_wall_s": start.wall_s,
                    "end_step": point.step,
                    "end_wall_s": point.wall_s,
                    "duration_steps": point.step - start.step,
                    "duration_s": point.wall_s - start.wall_s,
                    "censored": False,
                })
                in_excursion = False
        if in_excursion:
            assert start is not None
            last = points[-1]
            episodes.append({
                "start_step": start.step,
                "start_wall_s": start.wall_s,
                "end_step": None,
                "end_wall_s": None,
                "observed_steps": last.step - start.step,
                "observed_s": last.wall_s - start.wall_s,
                "censored": True,
            })
    recovered = [episode for episode in episodes if not episode["censored"]]
    return {
        "threshold": threshold,
        "count_at_or_below": len(below),
        "fraction_at_or_below": len(below) / len(points) if points else None,
        "first_passage": None if first is None else {
            "step": first.step, "wall_s": first.wall_s, "value": first.value,
        },
        "excursions_after_first_passage": episodes,
        "median_recovery_s": None if not recovered else quantile_type7(
            sorted(float(episode["duration_s"]) for episode in recovered), 0.5,
        ),
    }


def summarize(points: list[Observation], thresholds: list[float]) -> dict[str, object]:
    if not points:
        return {"count": 0}
    ordered = sorted(point.value for point in points)
    best = min(points, key=lambda point: (point.value, point.wall_s))
    worst = max(points, key=lambda point: (point.value, -point.wall_s))
    running_minima: list[dict[str, float | int]] = []
    best_so_far = math.inf
    maximum_drawup = -math.inf
    maximum_drawup_point = points[0]
    maximum_drawup_base = points[0]
    best_point = points[0]
    for point in points:
        if point.value < best_so_far:
            best_so_far = point.value
            best_point = point
            running_minima.append({
                "step": point.step, "wall_s": point.wall_s, "value": point.value,
            })
        drawup = point.value - best_so_far
        if drawup > maximum_drawup:
            maximum_drawup = drawup
            maximum_drawup_point = point
            maximum_drawup_base = best_point
    return {
        "count": len(points),
        "quantile_definition": "type-7 linear interpolation, h=(n-1)p",
        "quantiles": {
            name: quantile_type7(ordered, probability)
            for name, probability in (
                ("p10", 0.10), ("p25", 0.25), ("median", 0.50),
                ("p75", 0.75), ("p90", 0.90),
            )
        },
        "minimum": {"step": best.step, "wall_s": best.wall_s, "value": best.value},
        "maximum": {"step": worst.step, "wall_s": worst.wall_s, "value": worst.value},
        "last": {
            "step": points[-1].step, "wall_s": points[-1].wall_s,
            "value": points[-1].value,
        },
        "running_minima": running_minima,
        "maximum_drawup_from_prior_best": {
            "amount": maximum_drawup,
            "best_step": maximum_drawup_base.step,
            "best_value": maximum_drawup_base.value,
            "peak_step": maximum_drawup_point.step,
            "peak_wall_s": maximum_drawup_point.wall_s,
            "peak_value": maximum_drawup_point.value,
        },
        "thresholds": [threshold_stats(points, threshold) for threshold in thresholds],
    }


def markdown(report: dict[str, object]) -> str:
    lines = [
        "# NightRoad trajectory order statistics", "",
        "Author: Carter Schonwald", "",
        "Wall time is cumulative across supplied segments. Loss units are nats/byte.",
        "Quantiles use type-7 linear interpolation. Validation statistics describe the",
        "fixed held-out probe used by the run; they are not corpus-wide estimates.", "",
    ]
    for label in ("validation", "training"):
        stats = report[label]
        assert isinstance(stats, dict)
        lines.extend([f"## {label.title()}", ""])
        if stats.get("count") == 0:
            lines.extend(["No observations.", ""])
            continue
        minimum = stats["minimum"]
        maximum = stats["maximum"]
        last = stats["last"]
        quantiles = stats["quantiles"]
        drawup = stats["maximum_drawup_from_prior_best"]
        lines.extend([
            f"- observations: {stats['count']}",
            f"- minimum: {minimum['value']:.4f} at step {minimum['step']} / {minimum['wall_s']:.1f}s",
            f"- maximum: {maximum['value']:.4f} at step {maximum['step']} / {maximum['wall_s']:.1f}s",
            f"- last: {last['value']:.4f} at step {last['step']} / {last['wall_s']:.1f}s",
            f"- p10 / p25 / median / p75 / p90: {quantiles['p10']:.4f} / {quantiles['p25']:.4f} / {quantiles['median']:.4f} / {quantiles['p75']:.4f} / {quantiles['p90']:.4f}",
            f"- maximum draw-up from prior best: {drawup['amount']:.4f}, from {drawup['best_value']:.4f} at step {drawup['best_step']} to {drawup['peak_value']:.4f} at step {drawup['peak_step']}",
            "",
        ])
        if label == "validation":
            lines.extend(["| threshold | first passage | fraction at/below | recovery |", "|---:|---|---:|---|"])
            for threshold in stats["thresholds"]:
                first = threshold["first_passage"]
                first_text = "never" if first is None else f"step {first['step']} / {first['wall_s']:.1f}s"
                episodes = threshold["excursions_after_first_passage"]
                censored = sum(bool(episode["censored"]) for episode in episodes)
                recovery = threshold["median_recovery_s"]
                recovery_text = "none observed" if recovery is None else f"median {recovery:.1f}s"
                if censored:
                    recovery_text += f"; {censored} right-censored"
                lines.append(
                    f"| {threshold['threshold']:.2f} | {first_text} | "
                    f"{100.0 * threshold['fraction_at_or_below']:.1f}% | {recovery_text} |"
                )
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--segment", action="append", required=True, metavar="LOG[@WALL_OFFSET_S]",
        help="repeat in chronological order; later duplicate steps replace earlier ones",
    )
    parser.add_argument(
        "--threshold", action="append", type=float,
        help="validation threshold in nats/byte; defaults to 4, 3.5, 3.25, and 3",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    thresholds = sorted(args.threshold or [4.0, 3.5, 3.25, 3.0], reverse=True)
    rows = join_segments(args.segment)
    report = {
        "segments": args.segment,
        "validation": summarize(observations(rows, "val"), thresholds),
        "training": summarize(observations(rows, "task"), []),
    }
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else markdown(report))


if __name__ == "__main__":
    main()
