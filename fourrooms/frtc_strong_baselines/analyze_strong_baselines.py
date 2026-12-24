#!/usr/bin/env python3
"""Locked selection and sealed-audit analysis for strong FRTC baselines."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "PROTOCOL.json"
BLOCKS = ("confirm_a", "confirm_b", "confirm_c")
METHODS = ("frtc", "shared", "direct_partial", "successive_halving")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def scores(path: Path) -> tuple[dict[str, float], dict[str, int]]:
    values: dict[str, list[float]] = {}
    for row in read_rows(path):
        values.setdefault(row["policy"], []).append(float(row["normalized_utility"]))
    return ({p: float(np.mean(v)) for p, v in values.items()},
            {p: len(v) for p, v in values.items()})


def rank(s: dict[str, float]) -> list[str]:
    return sorted(s, key=lambda p: (-s[p], p))


def successive_shortlist(path: Path) -> list[str]:
    """Reconstruct the frozen elimination chain; do not resurrect arms."""
    rows = read_rows(path)
    run_audit = json.loads((path.parent / "RUN_AUDIT.json").read_text())
    active = sorted({row["policy"] for row in rows[:run_audit["stages"][0]["stage_rows"]]})
    observations: dict[str, list[float]] = {policy: [] for policy in active}
    offset = 0
    last_three = list(active[:3])
    for stage in run_audit["stages"]:
        stage_n = int(stage["stage_rows"])
        for row in rows[offset:offset + stage_n]:
            observations[row["policy"]].append(float(row["normalized_utility"]))
        offset += stage_n
        ordered = sorted(active, key=lambda p: (-float(np.mean(observations[p])), p))
        if len(ordered) >= 3:
            last_three = ordered[:3]
        active = ordered[:int(stage["active_after"])]
    selected = str(run_audit["selected_policy"])
    if selected not in active:
        raise RuntimeError("runner survivor is absent from reconstructed final active set")
    return [selected] + [policy for policy in last_three if policy != selected][:2]


def selection() -> None:
    result: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL),
        "analyzer_sha256": sha256(Path(__file__)),
        "sealed_audit_absent": not (HERE / "sealed_audit" / "values.csv.gz").exists(),
        "blocks": {},
    }
    if not result["sealed_audit_absent"]:
        raise RuntimeError("selection decisions must be written before sealed audit exists")
    suffix = {
        "frtc": "frtc", "shared": "shared", "direct_partial": "direct_partial",
        "successive_halving": "successive_halving",
    }
    for block in BLOCKS:
        result["blocks"][block] = {}
        for method in METHODS:
            path = HERE / f"selection_{block}_{suffix[method]}" / "values.csv.gz"
            s, n = scores(path)
            ordered = (successive_shortlist(path) if method == "successive_halving"
                       else rank(s))
            audit_path = path.parent / "RUN_AUDIT.json"
            result["blocks"][block][method] = {
                "top1": ordered[0], "top3": ordered[:3],
                "top1_selection_score": s[ordered[0]],
                "n_policy_observations_min": min(n.values()),
                "n_policy_observations_median": float(np.median(list(n.values()))),
                "n_policy_observations_max": max(n.values()),
                "values_sha256": sha256(path), "run_audit_sha256": sha256(audit_path),
            }
    (HERE / "SELECTION_DECISIONS.json").write_text(json.dumps(result, indent=2) + "\n")


def final() -> None:
    decisions_path = HERE / "SELECTION_DECISIONS.json"
    lock_path = HERE / "SELECTION_LOCK.json"
    if not decisions_path.exists() or not lock_path.exists():
        raise RuntimeError("selection decisions and lock required")
    lock = json.loads(lock_path.read_text())
    if lock["selection_decisions_sha256"] != sha256(decisions_path):
        raise RuntimeError("selection decision hash mismatch")
    decisions = json.loads(decisions_path.read_text())
    audit_scores, _ = scores(HERE / "sealed_audit" / "values.csv.gz")
    parent = json.loads((HERE.parent / "frtc_large_library" / "PROTOCOL.json").read_text())
    baseline = parent["library"]["baseline"]
    library = sorted(p for p in audit_scores if p != baseline)
    oracle = rank({p: audit_scores[p] for p in library})[0]
    sealed_top3 = set(rank({p: audit_scores[p] for p in library})[:3])
    result: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL), "selection_lock_sha256": sha256(lock_path),
        "sealed_values_sha256": sha256(HERE / "sealed_audit" / "values.csv.gz"),
        "sealed_oracle": oracle, "sealed_oracle_value": audit_scores[oracle],
        "sealed_baseline_value": audit_scores[baseline], "blocks": {},
    }
    regrets: dict[str, list[float]] = {method: [] for method in METHODS}
    for block in BLOCKS:
        result["blocks"][block] = {}
        for method in METHODS:
            selected = decisions["blocks"][block][method]["top1"]
            path = HERE / f"selection_{block}_{method}" / "values.csv.gz"
            selection_scores, _ = scores(path)
            common = sorted(set(selection_scores) & set(library))
            rho = spearmanr([selection_scores[p] for p in common],
                            [audit_scores[p] for p in common]).statistic
            top3 = set(decisions["blocks"][block][method]["top3"])
            regret = audit_scores[oracle] - audit_scores[selected]
            regrets[method].append(regret)
            result["blocks"][block][method] = {
                "selected": selected, "sealed_value": audit_scores[selected],
                "sealed_top1_regret": regret,
                "sealed_top3_recall": len(top3 & sealed_top3) / 3.0,
                "sealed_spearman": float(rho), "spearman_policy_count": len(common),
            }
    result["mean_regret"] = {m: float(np.mean(v)) for m, v in regrets.items()}
    frtc_wins = {}
    for method in METHODS[1:]:
        frtc_wins[method] = sum(a <= b + 1e-15 for a, b in zip(regrets["frtc"], regrets[method]))
    result["frtc_regret_no_worse_block_counts"] = frtc_wins
    criteria = json.loads(PROTOCOL.read_text())["primary_success_criteria"]
    result["primary_success"] = {
        "no_worse_in_at_least_two_blocks": all(v >= 2 for v in frtc_wins.values()),
        "mean_no_worse_than_each_baseline": all(
            result["mean_regret"]["frtc"] <= result["mean_regret"][m] + 1e-15
            for m in METHODS[1:]),
        "declared_criteria": criteria,
    }
    result["primary_success"]["all"] = all(
        result["primary_success"][key] for key in
        ("no_worse_in_at_least_two_blocks", "mean_no_worse_than_each_baseline"))
    (HERE / "ANALYSIS.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("selection", "final"), required=True)
    args = parser.parse_args()
    selection() if args.stage == "selection" else final()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
