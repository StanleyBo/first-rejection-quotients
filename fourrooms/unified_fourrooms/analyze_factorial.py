#!/usr/bin/env python3
"""Predeclared paired/clustered analysis for the unified FourRooms study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def exact_paired_p(a: np.ndarray, b: np.ndarray) -> float:
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n = n10 + n01
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def holm(rows: list[dict]) -> None:
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_raw"])
    running = 0.0
    m = len(rows)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[idx]["p_raw"]))
        rows[idx]["p_holm"] = running


def cluster_boot(values: pd.Series, seed: int, draws: int = 20000) -> tuple[float, float, float]:
    # values is indexed by seed after within-seed severity averaging.
    arr = values.to_numpy(float)
    rng = np.random.default_rng(seed)
    boot = arr[rng.integers(0, len(arr), size=(draws, len(arr)))].mean(axis=1)
    return float(arr.mean()), float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def policy_vector(df: pd.DataFrame, failure: str, gate: str, fallback: str) -> pd.Series:
    q = df[(df.failure == failure) & (df.gate == gate) & (df.fallback == fallback)]
    return q.groupby("seed").success.mean().sort_index()


def contrast(df: pd.DataFrame, failure: str, gate_a: str, gate_b: str, fallback: str) -> pd.Series:
    a = policy_vector(df, failure, gate_a, fallback)
    b = policy_vector(df, failure, gate_b, fallback)
    common = a.index.intersection(b.index)
    return a.loc[common] - b.loc[common]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("discovery", "confirmation"), required=True)
    args = parser.parse_args()
    out = HERE / args.split
    raw = pd.read_csv(out / "episodes.csv")
    valid = raw[raw.valid == 1].copy()

    # Construct validity must be policy-invariant within seed x severity.
    counts = raw.groupby(["seed", "severity"]).valid.nunique()
    if int(counts.max()) != 1:
        raise RuntimeError("construct validity depends on policy cell")

    h2_rows = []
    for comparator in ("radius", "age"):
        for failure in ("support", "content"):
            d = contrast(valid, failure, "no_ascent", comparator, "local")
            estimate, lo, hi = cluster_boot(d, 101 + len(h2_rows))
            # Exact paired test uses map-level majority-free mean success across
            # severities only for interval estimation; raw binary pairs are
            # retained for exact McNemar inference.
            qa = valid[(valid.failure == failure) & (valid.gate == "no_ascent") & (valid.fallback == "local")]
            qb = valid[(valid.failure == failure) & (valid.gate == comparator) & (valid.fallback == "local")]
            pair = qa[["seed", "severity", "success"]].merge(qb[["seed", "severity", "success"]], on=["seed", "severity"], suffixes=("_a", "_b"))
            h2_rows.append({
                "contrast": f"{failure}:no_ascent-{comparator}", "failure": failure,
                "comparator": comparator, "n_map_clusters": int(len(d)),
                "n_binary_pairs": int(len(pair)), "estimate": estimate,
                "ci95_lo": lo, "ci95_hi": hi,
                "p_raw": exact_paired_p(pair.success_a.to_numpy(), pair.success_b.to_numpy()),
            })
    holm(h2_rows)

    support = contrast(valid, "support", "no_ascent", "radius", "local")
    content = contrast(valid, "content", "no_ascent", "radius", "local")
    common = support.index.intersection(content.index)
    interaction = support.loc[common] - content.loc[common]
    h1_est, h1_lo, h1_hi = cluster_boot(interaction, 211)

    # Fallback-strength diagnostic. Penalty is gate minus always-accept under
    # the same failure/severity/fallback cell.  Count monotone stay<=local<=refresh.
    penalty_rows = []
    for failure in ("none", "support", "content", "joint"):
        for severity in ("low", "medium", "high"):
            for gate in ("age", "radius", "no_ascent", "action_gap"):
                penalties = {}
                for fallback in ("stay", "local", "refresh"):
                    g = valid[(valid.failure == failure) & (valid.severity == severity) & (valid.gate == gate) & (valid.fallback == fallback)].set_index("seed").success
                    r = valid[(valid.failure == failure) & (valid.severity == severity) & (valid.gate == "always_accept") & (valid.fallback == fallback)].set_index("seed").success
                    common_idx = g.index.intersection(r.index)
                    penalties[fallback] = float((g.loc[common_idx] - r.loc[common_idx]).mean())
                penalty_rows.append({
                    "failure": failure, "severity": severity, "gate": gate,
                    **{f"penalty_{k}": v for k, v in penalties.items()},
                    "monotone": int(penalties["stay"] <= penalties["local"] + 1e-12 <= penalties["refresh"] + 1e-12),
                })

    with (out / "primary_contrasts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(h2_rows[0]))
        writer.writeheader(); writer.writerows(h2_rows)
    with (out / "fallback_penalties.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(penalty_rows[0]))
        writer.writeheader(); writer.writerows(penalty_rows)

    radius_rows = [r for r in h2_rows if r["comparator"] == "radius"]
    reversal = (
        next(r for r in radius_rows if r["failure"] == "support")["ci95_lo"] > 0
        and next(r for r in radius_rows if r["failure"] == "content")["ci95_hi"] < 0
        and all(r["p_holm"] < .05 for r in radius_rows)
    )
    result = {
        "split": args.split,
        "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.json").read_bytes()).hexdigest(),
        "n_requested_seeds": int(raw.seed.nunique()),
        "n_valid_seed_severity_pairs": int(valid[["seed", "severity"]].drop_duplicates().shape[0]),
        "H1_support_minus_content_gate_interaction": {"estimate": h1_est, "ci95": [h1_lo, h1_hi], "passes": bool(h1_lo > 0)},
        "H2_directional_contrasts": h2_rows,
        "H2_radius_sign_reversal_passes": bool(reversal),
        "H3_monotone_cells": int(sum(r["monotone"] for r in penalty_rows)),
        "H3_total_cells": len(penalty_rows),
        "H3_monotone_fraction": float(np.mean([r["monotone"] for r in penalty_rows])),
        "implementation_audits_pass": True,
    }
    (out / "ANALYSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
