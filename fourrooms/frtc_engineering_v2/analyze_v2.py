#!/usr/bin/env python3
"""Analyze paired timing blocks without changing or dropping observations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("frtc", "shared_prefix_no_dedup", "direct_full_library")


def read_runs(phase: str) -> list[dict[str, Any]]:
    paths = sorted((HERE / "runs" / phase).glob("*.json"))
    return [json.loads(path.read_text()) for path in paths]


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "mean": float(np.mean(array)),
        "coefficient_of_variation": float(np.std(array, ddof=1) / np.mean(array)) if array.size > 1 else 0.0,
    }


def paired_bootstrap(values: list[float], seed: int, draws: int = 20000) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = np.mean(rng.choice(array, size=(draws, array.size), replace=True), axis=1)
    return {
        "paired_mean_ratio": float(np.mean(array)),
        "bootstrap_95_low": float(np.quantile(estimates, 0.025)),
        "bootstrap_95_high": float(np.quantile(estimates, 0.975)),
        "bootstrap_draws": draws,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    args = parser.parse_args()
    rows = read_runs(args.phase)
    if not rows:
        raise RuntimeError(f"no {args.phase} runs")
    by_gate: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_gate.setdefault(int(row["gate_count"]), []).append(row)
    analysis: dict[str, Any] = {
        "phase": args.phase,
        "n_run_files": len(rows),
        "no_observations_dropped": True,
        "gate_counts": {},
    }
    for gate_count, group in sorted(by_gate.items()):
        by_method = {method: sorted(
            [row for row in group if row["method"] == method], key=lambda row: int(row["repetition"]))
            for method in METHODS}
        entry: dict[str, Any] = {"methods": {}, "paired_wall_ratios_to_frtc": {}}
        for method, method_rows in by_method.items():
            entry["methods"][method] = {
                "wall_seconds": quantiles([float(row["wall_seconds"]) for row in method_rows]),
                "transitions": sorted({int(row["transitions"]) for row in method_rows}),
                "continuation_calls": sorted({int(row["continuation_calls"]) for row in method_rows}),
                "snapshot_count": sorted({int(row["snapshot_count"]) for row in method_rows}),
                "distinct_edge_ratio": sorted({float(row["distinct_edge_ratio"]) for row in method_rows}),
                "component_medians": {
                    key: float(np.median([row["components"][key] for row in method_rows]))
                    for key in method_rows[0]["components"]
                } if method_rows else {},
            }
        frtc_by_rep = {int(row["repetition"]): row for row in by_method["frtc"]}
        for method in METHODS[1:]:
            other_by_rep = {int(row["repetition"]): row for row in by_method[method]}
            common = sorted(set(frtc_by_rep) & set(other_by_rep))
            ratios = [float(other_by_rep[rep]["wall_seconds"]) / float(frtc_by_rep[rep]["wall_seconds"])
                      for rep in common]
            if ratios:
                digest = hashlib.sha256(f"{args.phase}|{gate_count}|{method}".encode()).digest()
                seed = int.from_bytes(digest[:8], "big")
                entry["paired_wall_ratios_to_frtc"][method] = paired_bootstrap(ratios, seed)
        analysis["gate_counts"][str(gate_count)] = entry
    out = HERE / f"ANALYSIS_{args.phase.upper()}.json"
    out.write_text(json.dumps(analysis, indent=2) + "\n")
    print(json.dumps(analysis, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
