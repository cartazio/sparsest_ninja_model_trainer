#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# ///
"""Parse Nightroad controlled-run logs into CSV, JSON, and a Markdown report."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


FINAL_RE = re.compile(r"^# FINAL density ([0-9.]+)% \((\d+) / (\d+)\)")
CODE_RE = re.compile(r"^# FULL CML transformer  code (\S+)")
G8_FIELD_RE = re.compile(r"(\w+)=([^ ]+)")


def parse_log(path: Path, arm: str, seed: int) -> dict[str, object]:
    rows: list[dict[str, float | int]] = []
    final_density = final_live = ambient = None
    code = None
    g8_rows: list[dict[str, float]] = []
    for line in path.read_text().splitlines():
        if match := CODE_RE.match(line):
            code = match.group(1)
        if match := FINAL_RE.match(line):
            final_density = float(match.group(1))
            final_live, ambient = int(match.group(2)), int(match.group(3))
        fields = line.split("\t")
        if len(fields) == 10 and fields[0].isdigit():
            if fields[2] != "NA":
                rows.append({
                    "step": int(fields[0]), "train": float(fields[1]),
                    "validation": float(fields[2]), "density_percent": float(fields[3]),
                    "wall_seconds": float(fields[9]),
                })
        if line.startswith("G8 step="):
            values = dict(G8_FIELD_RE.findall(line))
            g8_rows.append({key: float(values.get(key, 0)) for key in (
                "path_tiles", "leverage_candidates", "bridge_candidates",
                "bridge_tiles", "leverage_tiles", "relres",
            )})
    if not rows or rows[-1]["step"] != 200 or final_live is None or code is None:
        raise ValueError(f"incomplete log: {path}")
    result: dict[str, object] = {
        "arm": arm, "seed": seed, "path": str(path), "code": code,
        "trajectory": rows, "final_train": rows[-1]["train"],
        "final_validation": rows[-1]["validation"],
        "final_density_percent": final_density, "final_live": final_live,
        "ambient": ambient, "wall_seconds": rows[-1]["wall_seconds"],
    }
    if g8_rows:
        result["g8_collection_means"] = {
            key: statistics.fmean(row[key] for row in g8_rows) for key in g8_rows[0]
        }
        result["g8_collections"] = len(g8_rows)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("output/controlled_200_v3"))
    parser.add_argument("--legacy-root", type=Path, default=Path("output/controlled_200_v2"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    specs: list[tuple[str, int, Path]] = [
        ("static_random", 4085104, args.root / "static_random.log"),
        ("cml1_g1", 4085104, args.legacy_root / "cml1_g1.log"),
        ("cml2_g2", 4085104, args.legacy_root / "cml2_g2.log"),
    ]
    arms = ("temporal_g6", "g8_paths", "g8_paths_leverage",
            "g8_paths_bridges", "g8_paths_bridges_leverage")
    for seed in (4085104, 4085105, 4085106):
        prefix = "" if seed == 4085104 else f"seed{seed}_"
        specs.extend((arm, seed, args.root / f"{prefix}{arm}.log") for arm in arms)
    records = [parse_log(path, arm, seed) for arm, seed, path in specs]

    replicated = {arm: [r for r in records if r["arm"] == arm] for arm in arms}
    summary = []
    for arm, rs in replicated.items():
        vals = [float(r["final_validation"]) for r in rs]
        trains = [float(r["final_train"]) for r in rs]
        summary.append({
            "arm": arm, "n": len(rs), "validation_mean": statistics.fmean(vals),
            "validation_sample_sd": statistics.stdev(vals),
            "train_mean": statistics.fmean(trains),
            "live_mean": statistics.fmean(float(r["final_live"]) for r in rs),
            "wall_mean_seconds": statistics.fmean(float(r["wall_seconds"]) for r in rs),
        })
    by_seed = {(str(r["arm"]), int(r["seed"])): r for r in records}
    for row in summary:
        arm = str(row["arm"])
        row["paired_delta_vs_g6_mean"] = statistics.fmean(
            float(by_seed[(arm, seed)]["final_validation"])
            - float(by_seed[("temporal_g6", seed)]["final_validation"])
            for seed in (4085104, 4085105, 4085106)
        )
        row["paired_delta_vs_paths_mean"] = statistics.fmean(
            float(by_seed[(arm, seed)]["final_validation"])
            - float(by_seed[("g8_paths", seed)]["final_validation"])
            for seed in (4085104, 4085105, 4085106)
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "controlled_results.json").write_text(json.dumps({
        "records": records, "three_seed_summary": summary,
        "notes": [
            "Lower loss is better.",
            "G1/G2 are one-seed diagnostic controls from code a3f6b32e8648; the corrective commit changes only G8 and the runner.",
            "All three-seed near-budget arms use code 3de9fb3fb21d.",
        ],
    }, indent=2) + "\n")
    with (args.out / "controlled_trajectories.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("arm", "seed", "code", "step", "train", "validation",
                         "density_percent", "wall_seconds"))
        for record in records:
            for row in record["trajectory"]:
                writer.writerow((record["arm"], record["seed"], record["code"],
                                 row["step"], row["train"], row["validation"],
                                 row["density_percent"], row["wall_seconds"]))
    with (args.out / "controlled_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader(); writer.writerows(summary)

    labels = {
        "temporal_g6": "G6 temporal", "g8_paths": "G8 paths",
        "g8_paths_leverage": "G8 paths + leverage",
        "g8_paths_bridges": "G8 paths + bridges",
        "g8_paths_bridges_leverage": "G8 paths + bridges + leverage",
    }
    lines = [
        "# Nightroad controlled sampler experiment", "",
        "Three seeds, 200 steps, identical real corpus windows per seed, 52,428,800 ambient",
        "linear coordinates, 1,000,000 initially active, warmup 20, collection period 5,",
        "grace 12 collections. Lower loss is better.", "",
        "| Arm | n | Validation mean | Sample SD | Mean Δ vs G6 | Mean Δ vs paths | Mean live |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append("| {label} | {n} | {validation_mean:.4f} | {validation_sample_sd:.4f} | "
                     "{paired_delta_vs_g6_mean:+.4f} | {paired_delta_vs_paths_mean:+.4f} | "
                     "{live_mean:.0f} |".format(label=labels[str(row["arm"])], **row))
    lines.extend(("", "## Per-seed final validation", "",
                  "| Seed | G6 | Paths | +Leverage | +Bridges | +Both |", 
                  "|---:|---:|---:|---:|---:|---:|"))
    for seed in (4085104, 4085105, 4085106):
        vals = [float(by_seed[(arm, seed)]["final_validation"]) for arm in arms]
        lines.append(f"| {seed} | " + " | ".join(f"{value:.4f}" for value in vals) + " |")
    lines.extend((
        "", "## Interpretation", "",
        "Leverage and bridges now fill their quotas rather than changing results through a shared-RNG side effect.",
        "At n=3 no sampler dominates every seed. Paths plus leverage has the best mean among G8 arms,",
        "but is effectively tied with G6 at this resolution. Bridge gains are seed-dependent, and combining",
        "both quotas is not reliably additive. This is evidence for proceeding to more seeds and a larger",
        "support geometry, not evidence for declaring a winning sampler.", "",
        "G1 and G2 are retained as diagnostic controls, not matched-capacity competitors: at seed 4085104",
        "they finish with 2,036,583 and 1,720,014 live coordinates respectively, versus roughly 1,060,000",
        "for the temporal/electrical arms.", "",
        "Run source commit: `3de9fb3fb21d52759241a839d201b4d5521e882e`.",
    ))
    (args.out / "controlled_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
