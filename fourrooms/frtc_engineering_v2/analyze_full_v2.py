#!/usr/bin/env python3
"""Map-level analysis for the frozen full engineering study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "FULL_PROTOCOL.json").read_text())
METHODS = tuple(CFG["methods"])
CHECKSUM_TOLERANCE = 1e-9


def summary(values: list[float]) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    return {
        "n": int(x.size), "median": float(np.median(x)),
        "q25": float(np.quantile(x, .25)), "q75": float(np.quantile(x, .75)),
        "min": float(np.min(x)), "max": float(np.max(x)),
        "mean": float(np.mean(x)),
        "coefficient_of_variation": float(np.std(x, ddof=1) / np.mean(x)),
    }


def map_bootstrap_median(values: list[float], label: str, draws: int = 20000) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    estimates = np.median(rng.choice(x, size=(draws, x.size), replace=True), axis=1)
    return {
        "median": float(np.median(x)),
        "bootstrap_95_low": float(np.quantile(estimates, .025)),
        "bootstrap_95_high": float(np.quantile(estimates, .975)),
        "map_count": int(x.size), "bootstrap_draws": draws,
    }


def rank_average(values: list[float]) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    start = 0
    while start < x.size:
        end = start + 1
        while end < x.size and x[order[end]] == x[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = rank_average(x), rank_average(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> int:
    paths = sorted((HERE / "runs" / "full").glob("*.json"))
    rows = [json.loads(path.read_text()) for path in paths]
    expected = len(CFG["gate_counts"]) * int(CFG["paired_repetitions"]) * len(METHODS)
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} run files, found {len(rows)}")
    output: dict[str, Any] = {
        "phase": "full", "n_run_files": len(rows),
        "no_observations_dropped": True,
        "independent_map_count": len(CFG["map_seeds"]),
        "timing_repetitions_per_map": int(CFG["paired_repetitions"]),
        "checksum_tolerance": CHECKSUM_TOLERANCE,
        "gate_counts": {},
    }
    for gate_count in CFG["gate_counts"]:
        group = [row for row in rows if int(row["gate_count"]) == gate_count]
        indexed = {(int(row["repetition"]), row["method"]): row for row in group}
        exact_failures: list[dict[str, Any]] = []
        map_entries: dict[str, Any] = {}
        for seed in CFG["map_seeds"]:
            method_times = {method: [] for method in METHODS}
            method_components = {method: [] for method in METHODS}
            edge_ratios: list[float] = []
            for rep in range(1, int(CFG["paired_repetitions"]) + 1):
                digests = {}
                checksums = {}
                for method in METHODS:
                    row = indexed[(rep, method)]
                    item = next(item for item in row["per_map"] if int(item["seed"]) == seed)
                    method_times[method].append(float(item["wall_seconds"]))
                    method_components[method].append(item["components"])
                    digests[method] = item["value_digest"]
                    checksums[method] = float(item["checksum"])
                    if method == "frtc":
                        edge_ratios.append(float(item["distinct_edge_ratio"]))
                if (len(set(digests.values())) != 1
                        or max(checksums.values()) - min(checksums.values()) > CHECKSUM_TOLERANCE):
                    exact_failures.append({"seed": seed, "repetition": rep,
                                           "digests": digests, "checksums": checksums})
            frtc_times = method_times["frtc"]
            speedups = {
                method: [other / base for other, base in zip(method_times[method], frtc_times)]
                for method in METHODS[1:]
            }
            map_entries[str(seed)] = {
                "methods": {
                    method: {
                        "wall_seconds": summary(method_times[method]),
                        "component_medians": {
                            key: float(np.median([entry[key] for entry in method_components[method]]))
                            for key in method_components[method][0]
                        },
                    } for method in METHODS
                },
                "paired_speedups_to_frtc": {method: summary(values)
                                             for method, values in speedups.items()},
                "distinct_edge_ratio": float(np.median(edge_ratios)),
            }
        shared_map_speedups = [
            map_entries[str(seed)]["paired_speedups_to_frtc"]["shared_prefix_no_dedup"]["median"]
            for seed in CFG["map_seeds"]
        ]
        direct_map_speedups = [
            map_entries[str(seed)]["paired_speedups_to_frtc"]["direct_full_library"]["median"]
            for seed in CFG["map_seeds"]
        ]
        edge_ratios = [map_entries[str(seed)]["distinct_edge_ratio"] for seed in CFG["map_seeds"]]
        output["gate_counts"][str(gate_count)] = {
            "pathwise_exact_all_methods": not exact_failures,
            "exactness_failures": exact_failures,
            "maps": map_entries,
            "across_map_speedup": {
                "shared_prefix_no_dedup": {
                    **summary(shared_map_speedups),
                    **map_bootstrap_median(shared_map_speedups, f"shared|{gate_count}"),
                },
                "direct_full_library": {
                    **summary(direct_map_speedups),
                    **map_bootstrap_median(direct_map_speedups, f"direct|{gate_count}"),
                },
            },
            "edge_ratio": summary(edge_ratios),
            "spearman_edge_ratio_vs_shared_speedup": spearman(edge_ratios, shared_map_speedups),
        }
    (HERE / "ANALYSIS_FULL.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
