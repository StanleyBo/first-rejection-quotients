#!/usr/bin/env python3
"""Post-confirmation transport audit from discovery cell means.

This diagnostic was not a frozen primary hypothesis.  It asks whether policy
rankings and cost-aware choices learned on discovery transport to independent
confirmation maps.  It never changes the frozen primary analysis.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def load(split: str):
    out = {}
    with (ROOT / split / "summary.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["failure"], r["severity"], r["gate"], r["fallback"])
            out[key] = {
                "success": float(r["success_rate"]),
                "calls": float(r["mean_planner_calls"]),
            }
    return out


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def pearson(x, y):
    mx, my = mean(x), mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den else float("nan")


def score(v, lam):
    return v["success"] - lam * v["calls"]


def main():
    discovery, confirmation = load("discovery"), load("confirmation")
    contexts = [(f, s) for f in ("none", "support", "content", "joint")
                for s in ("low", "medium", "high")]
    per_context_rho = []
    top1_regret = []
    for context in contexts:
        keys = sorted(k for k in discovery if k[:2] == context)
        d = [discovery[k]["success"] for k in keys]
        c = [confirmation[k]["success"] for k in keys]
        per_context_rho.append(pearson(average_ranks(d), average_ranks(c)))
        selected = max(keys, key=lambda k: discovery[k]["success"])
        optimum = max(keys, key=lambda k: confirmation[k]["success"])
        top1_regret.append(confirmation[optimum]["success"] - confirmation[selected]["success"])

    all_keys = sorted(discovery)
    global_rho = pearson(
        average_ranks([discovery[k]["success"] for k in all_keys]),
        average_ranks([confirmation[k]["success"] for k in all_keys]),
    )
    cost = {}
    for lam in (0.001, 0.005, 0.01, 0.02, 0.05):
        regrets, exact = [], 0
        for context in contexts:
            keys = sorted(k for k in discovery if k[:2] == context)
            selected = max(keys, key=lambda k: score(discovery[k], lam))
            optimum = max(keys, key=lambda k: score(confirmation[k], lam))
            regrets.append(score(confirmation[optimum], lam) - score(confirmation[selected], lam))
            exact += selected == optimum
        cost[str(lam)] = {
            "mean_confirmation_regret": mean(regrets),
            "max_confirmation_regret": max(regrets),
            "exact_choice_contexts": exact,
            "n_contexts": len(contexts),
        }

    report = {
        "status": "post_confirmation_diagnostic_not_primary",
        "prediction_source": "discovery cell means",
        "evaluation_target": "independent confirmation cell means",
        "n_policy_cells": len(all_keys),
        "n_failure_severity_contexts": len(contexts),
        "global_spearman": global_rho,
        "context_spearman_mean": mean(per_context_rho),
        "context_spearman_median": median(per_context_rho),
        "context_spearman_range": [min(per_context_rho), max(per_context_rho)],
        "success_only_top1_mean_regret": mean(top1_regret),
        "success_only_top1_max_regret": max(top1_regret),
        "cost_aware_score": "success_rate - lambda * mean_planner_calls",
        "cost_aware_results": cost,
    }
    path = ROOT / "confirmation" / "PREDICTION_AUDIT.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
