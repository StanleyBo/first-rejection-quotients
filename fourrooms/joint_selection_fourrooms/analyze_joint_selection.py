#!/usr/bin/env python3
"""Analyze the prospectively split FourRooms joint-selection benchmark."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_csv(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.open()))


def pair_name(gate: str, fallback: str) -> str:
    return f"{gate}|{fallback}"


def normalized_utility(row: dict[str, str], lam: float, horizon: int) -> float:
    net = int(row["success"]) - lam * (int(row["planner_calls"]) - 1)
    return (net + lam * horizon) / (1.0 + lam * horizon)


def bootstrap_lower(values: np.ndarray, alpha: float, seed: int, draws: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return math.nan, math.nan
    means = np.empty(draws, dtype=float)
    chunk = 1000
    for start in range(0, draws, chunk):
        stop = min(draws, start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[idx].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, alpha))


def analyze_stage_a(protocol: dict[str, Any], stage_a_dir: Path) -> dict[str, Any]:
    rows = [r for r in read_csv(stage_a_dir / "episodes.csv") if r["valid"] == "1"]
    gates = protocol["library"]["gates"]
    fallbacks = protocol["library"]["fallbacks"]
    propensity = float(protocol["stage_a"]["propensity"])
    horizon = 50
    sensitivity: dict[str, Any] = {}
    primary_scores: dict[str, float] = {}
    primary_se: dict[str, float] = {}
    for lam in protocol["utility"]["sensitivity_lambdas"]:
        scores: dict[str, float] = {}
        for gate in gates:
            gate_col = f"gate_{gate}"
            for fallback in fallbacks:
                contributions = []
                for row in rows:
                    g = int(row[gate_col])
                    y = normalized_utility(row, float(lam), horizon)
                    value = ((1 - g) * (row["assigned_arm"] == "raw") * y
                             + g * (row["assigned_arm"] == fallback) * y) / propensity
                    contributions.append(float(value))
                arr = np.asarray(contributions)
                name = pair_name(gate, fallback)
                scores[name] = float(arr.mean())
                if float(lam) == float(protocol["utility"]["primary_lambda_per_extra_planner_call"]):
                    primary_scores[name] = scores[name]
                    primary_se[name] = float(arr.std(ddof=1) / math.sqrt(len(arr)))
        sensitivity[str(lam)] = {
            "scores": scores,
            "ranking": sorted(scores, key=lambda x: (-scores[x], x)),
        }

    ranking = sorted(primary_scores, key=lambda x: (-primary_scores[x], x))
    k = int(protocol["stage_a"]["shortlist_size"])
    shortlist = ranking[:k]
    pairs = sorted(primary_scores)
    random_pairs = sorted(pairs, key=lambda x: int.from_bytes(
        hashlib.sha256(f"{protocol['random_shortlist_seed']}::{x}".encode()).digest()[:8], "big"
    ))[:k]
    gate_marginal = {g: float(np.mean([primary_scores[pair_name(g, b)] for b in fallbacks])) for g in gates}
    fallback_marginal = {b: float(np.mean([primary_scores[pair_name(g, b)] for g in gates])) for b in fallbacks}
    separate_pair = pair_name(max(gate_marginal, key=gate_marginal.get), max(fallback_marginal, key=fallback_marginal.get))
    return {
        "n_requested": len(read_csv(stage_a_dir / "episodes.csv")),
        "n_construct_valid": len(rows),
        "primary_lambda": protocol["utility"]["primary_lambda_per_extra_planner_call"],
        "primary_scores": primary_scores,
        "primary_standard_errors": primary_se,
        "ranking": ranking,
        "shortlist": shortlist,
        "random_shortlist": random_pairs,
        "gate_marginal": gate_marginal,
        "fallback_marginal": fallback_marginal,
        "separate_pair": separate_pair,
        "sensitivity": sensitivity,
    }


def stage_b_map_values(protocol: dict[str, Any], directory: Path, lam: float) -> tuple[dict[str, dict[int, float]], list[int]]:
    rows = read_csv(directory / "episodes.csv")
    valid_severity: dict[int, set[str]] = defaultdict(set)
    for row in rows:
        if row["valid"] == "1":
            valid_severity[int(row["seed"])].add(row["severity"])
    complete = sorted(seed for seed, values in valid_severity.items() if values == {"low", "medium", "high"})
    complete_set = set(complete)
    accum: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        seed = int(row["seed"])
        if row["valid"] != "1" or seed not in complete_set:
            continue
        policy = pair_name(row["gate"], row["fallback"])
        accum[policy][seed].append(normalized_utility(row, lam, 50))
    values: dict[str, dict[int, float]] = {}
    for policy, by_seed in accum.items():
        values[policy] = {}
        for seed, observations in by_seed.items():
            if len(observations) != 12:
                raise RuntimeError(f"{directory}: {policy} seed {seed} has {len(observations)} contexts")
            values[policy][seed] = float(np.mean(observations))
    return values, complete


def certify(shortlist: list[str], values: dict[str, dict[int, float]], seeds: list[int], baseline: str, xi: float, draws: int, seed: int) -> dict[str, Any]:
    rows = []
    alpha_each = 0.05 / max(1, len(shortlist))
    for index, candidate in enumerate(shortlist):
        diffs = np.asarray([values[candidate][s] - values[baseline][s] for s in seeds])
        estimate, lower = bootstrap_lower(diffs, alpha_each, seed + index, draws)
        rows.append({
            "policy": candidate, "n_map_clusters": len(seeds),
            "difference_vs_baseline": estimate,
            "simultaneous_one_sided_lower": lower,
            "certified": bool(lower >= -xi),
        })
    eligible = [r for r in rows if r["certified"]]
    selected = max(eligible, key=lambda r: (r["simultaneous_one_sided_lower"], r["difference_vs_baseline"]))["policy"] if eligible else baseline
    return {"shortlist": shortlist, "candidate_results": rows, "selected": selected, "baseline": baseline, "xi": xi}


def audit_summary(values: dict[str, dict[int, float]], seeds: list[int]) -> dict[str, Any]:
    means = {policy: float(np.mean([by_seed[s] for s in seeds])) for policy, by_seed in values.items()}
    return {"n_complete_map_clusters": len(seeds), "means": means, "ranking": sorted(means, key=lambda x: (-means[x], x))}


def repeated_coverage(shortlist: list[str], cert_values: dict[str, dict[int, float]], cert_seeds: list[int], audit_means: dict[str, float], baseline: str, xi: float, draws: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sizes = sorted(set([min(50, len(cert_seeds)), min(100, len(cert_seeds)), min(200, len(cert_seeds)), len(cert_seeds)]))
    output = {}
    for m in sizes:
        reps = 200 if m < len(cert_seeds) else 1
        selected = []
        for rep in range(reps):
            subset = sorted(rng.choice(cert_seeds, size=m, replace=False).tolist()) if m < len(cert_seeds) else cert_seeds
            decision = certify(shortlist, cert_values, subset, baseline, xi, min(draws, 2000), seed + 1000 * m + rep)
            selected.append(decision["selected"])
        violation = [audit_means[p] < audit_means[baseline] - xi for p in selected]
        output[str(m)] = {
            "repetitions": reps,
            "baseline_violation_rate_on_sealed_audit": float(np.mean(violation)),
            "empirical_nonviolation_coverage": float(1.0 - np.mean(violation)),
            "selection_counts": {p: selected.count(p) for p in sorted(set(selected))},
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    protocol = load_json(HERE / "PROTOCOL.json")
    stage_a_dir = HERE / ("smoke_stage_a" if args.smoke else "stage_a")
    cert_dir = HERE / ("smoke_stage_b" if args.smoke else "stage_b_certification")
    audit_dir = cert_dir if args.smoke else HERE / "stage_b_sealed_audit"
    draws = min(args.draws, 500) if args.smoke else args.draws

    stage_a = analyze_stage_a(protocol, stage_a_dir)
    lam = float(protocol["utility"]["primary_lambda_per_extra_planner_call"])
    cert_values, cert_seeds = stage_b_map_values(protocol, cert_dir, lam)
    audit_values, audit_seeds = stage_b_map_values(protocol, audit_dir, lam)
    audit = audit_summary(audit_values, audit_seeds)
    baseline = pair_name(*protocol["library"]["baseline"])
    xi = float(protocol["stage_b_certification"]["safety_tolerance_normalized"])

    proposed = certify(stage_a["shortlist"], cert_values, cert_seeds, baseline, xi, draws, 2026072011)
    random_shortlist = certify(stage_a["random_shortlist"], cert_values, cert_seeds, baseline, xi, draws, 2026072021)
    separate = certify([stage_a["separate_pair"]], cert_values, cert_seeds, baseline, xi, draws, 2026072031)

    library_pairs = [pair_name(g, b) for g in protocol["library"]["gates"] for b in protocol["library"]["fallbacks"]]
    proposed_budget = (len(stage_a["shortlist"]) + 1) * len(cert_seeds)
    direct_maps = min(len(cert_seeds), max(1, proposed_budget // (len(library_pairs) + 1)))
    direct_seed_order = sorted(cert_seeds, key=lambda s: int.from_bytes(hashlib.sha256(f"2026072041::{s}".encode()).digest()[:8], "big"))
    direct = certify(library_pairs, cert_values, direct_seed_order[:direct_maps], baseline, xi, draws, 2026072041)

    oracle = max(library_pairs, key=lambda p: audit["means"][p])
    audit_top3 = sorted(library_pairs, key=lambda p: (-audit["means"][p], p))[:3]
    correlations = spearmanr(
        [stage_a["primary_scores"][p] for p in library_pairs],
        [audit["means"][p] for p in library_pairs],
    )
    best_fixed_gate = max((pair_name(g, "local") for g in protocol["library"]["gates"]), key=lambda p: audit["means"][p])
    fixed_fallbacks = [pair_name(*x) for x in protocol["library"]["fixed_fallback_controls"]]
    best_fixed_fallback = max(fixed_fallbacks, key=lambda p: audit["means"][p])

    procedures = {"proposed": proposed, "random_shortlist": random_shortlist, "separate": separate, "direct_full_uniform": direct}
    procedure_audit = {}
    for name, decision in procedures.items():
        selected = decision["selected"]
        procedure_audit[name] = {
            "selected": selected,
            "sealed_audit_value": audit["means"][selected],
            "sealed_audit_regret": audit["means"][oracle] - audit["means"][selected],
            "baseline_violation": bool(audit["means"][selected] < audit["means"][baseline] - xi),
            "certification_map_policy_budget": (len(decision["shortlist"]) + 1) * (direct_maps if name == "direct_full_uniform" else len(cert_seeds)),
        }

    result = {
        "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.json").read_bytes()).hexdigest(),
        "stage_a": stage_a,
        "stage_b_certification": {
            "n_complete_map_clusters": len(cert_seeds),
            "proposed": proposed,
            "random_shortlist": random_shortlist,
            "separate": separate,
            "direct_full_uniform": direct,
            "direct_maps_per_policy_for_equal_certification_budget": direct_maps,
        },
        "sealed_audit": audit,
        "benchmark": {
            "oracle_finite_library_pair": oracle,
            "oracle_value": audit["means"][oracle],
            "baseline": baseline,
            "baseline_value": audit["means"][baseline],
            "shortlist_top1_recall": int(oracle in stage_a["shortlist"]),
            "shortlist_top3_recall": len(set(stage_a["shortlist"]) & set(audit_top3)) / 3.0,
            "stage_a_top1_exact": int(stage_a["ranking"][0] == oracle),
            "stage_a_vs_audit_spearman": float(correlations.statistic),
            "stage_a_vs_audit_spearman_p": float(correlations.pvalue),
            "best_gate_with_local_fallback": best_fixed_gate,
            "best_gate_with_local_fallback_value": audit["means"][best_fixed_gate],
            "best_always_reject_fixed_fallback": best_fixed_fallback,
            "best_always_reject_fixed_fallback_value": audit["means"][best_fixed_fallback],
            "procedures": procedure_audit,
            "stage_a_episode_budget": stage_a["n_requested"],
            "proposed_total_episode_budget": stage_a["n_requested"] + procedure_audit["proposed"]["certification_map_policy_budget"] * 12,
        },
        "repeated_certification": repeated_coverage(stage_a["shortlist"], cert_values, cert_seeds, audit["means"], baseline, xi, draws, 2026072051),
    }
    out = HERE / ("SMOKE_ANALYSIS.json" if args.smoke else "ANALYSIS.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "output": str(out),
        "stage_a_shortlist": stage_a["shortlist"],
        "proposed_selected": proposed["selected"],
        "oracle": oracle,
        "proposed_regret": procedure_audit["proposed"]["sealed_audit_regret"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
