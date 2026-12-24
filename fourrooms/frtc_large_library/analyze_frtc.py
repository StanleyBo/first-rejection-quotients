#!/usr/bin/env python3
"""Analyze smoke, selection decisions, certification, and sealed FRTC results."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent


def protocol_path() -> Path:
    frozen = HERE / "PROTOCOL.json"
    return frozen if frozen.exists() else HERE / "PROTOCOL.draft.json"


def load_protocol() -> dict[str, Any]: return json.loads(protocol_path().read_text())
def load_json(path: Path) -> dict[str, Any]: return json.loads(path.read_text())


def read_rows(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt") as handle: return list(csv.DictReader(handle))


def score_block(directory: Path) -> tuple[dict[str, float], dict[str, str], list[int]]:
    rows = read_rows(directory / "values.csv.gz")
    by_policy: dict[str, list[float]] = {}
    tokens: dict[str, list[str]] = {}
    seeds = sorted(set(int(r["seed"]) for r in rows))
    for row in rows:
        by_policy.setdefault(row["policy"], []).append(float(row["normalized_utility"]))
        tokens.setdefault(row["policy"], []).append(f"{row['seed']}:{row['behavior_token']}")
    scores = {p: float(np.mean(v)) for p, v in by_policy.items()}
    signatures = {p: hashlib.sha256("|".join(sorted(tokens[p])).encode()).hexdigest() for p in tokens}
    return scores, signatures, seeds


def ranking(scores: dict[str, float]) -> list[str]: return sorted(scores, key=lambda p: (-scores[p], p))


def analyze_smoke() -> dict[str, Any]:
    protocol = load_protocol()
    frtc = read_rows(HERE / "smoke_frtc" / "values.csv.gz")
    direct = read_rows(HERE / "smoke_direct" / "values.csv.gz")
    fk = {(r["seed"], r["policy"]): r for r in frtc}
    dk = {(r["seed"], r["policy"]): r for r in direct}
    common = sorted(set(fk) & set(dk))
    diffs = [abs(float(fk[k]["normalized_utility"]) - float(dk[k]["normalized_utility"])) for k in common]
    trace_mismatch = sum(fk[k]["behavior_token"] != dk[k]["behavior_token"] for k in common)
    scores, signatures, seeds = score_block(HERE / "smoke_frtc")
    result = {
        "protocol_sha256": hashlib.sha256(protocol_path().read_bytes()).hexdigest(),
        "n_gate_specs_expected": protocol["library"]["expected_gate_count"],
        "n_pairs_expected": protocol["library"]["expected_pair_count"],
        "n_policies_observed": len(scores), "n_valid_maps": len(seeds), "n_common_map_policy_values": len(common),
        "max_abs_frtc_minus_direct": max(diffs) if diffs else math.nan,
        "trace_token_mismatches": trace_mismatch,
        "behaviorally_distinct_pair_signatures": len(set(signatures.values())),
        "frtc_transition_budget": load_json(HERE / "smoke_frtc" / "RUN_AUDIT.json")["environment_transition_budget"],
        "direct_exhaustive_transition_budget": load_json(HERE / "smoke_direct" / "RUN_AUDIT.json")["environment_transition_budget"],
    }
    requirements = {
        "exact_reconstruction": result["max_abs_frtc_minus_direct"] <= 1e-12 and trace_mismatch == 0,
        "gate_count": result["n_policies_observed"] == int(protocol["library"]["expected_pair_count"]),
        "behavioral_diversity": result["behaviorally_distinct_pair_signatures"] >= 80,
    }
    result["requirements"] = requirements; result["all_pass"] = all(requirements.values())
    (HERE / "SMOKE_ANALYSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def make_decisions() -> dict[str, Any]:
    protocol = load_protocol(); k = int(protocol["selection_rule"]["shortlist_size"])
    output: dict[str, Any] = {"protocol_sha256": hashlib.sha256(protocol_path().read_bytes()).hexdigest()}
    for rep in protocol["selection_repetitions"]:
        name = rep["name"]
        fs, fsign, fseeds = score_block(HERE / f"selection_{name}_frtc")
        ds, dsign, dseeds = score_block(HERE / f"selection_{name}_direct")
        if set(fs) != set(ds): raise RuntimeError(f"policy set mismatch in {name}")
        f_rank, d_rank = ranking(fs), ranking(ds)
        output[name] = {
            "frtc_top3": f_rank[:k], "direct_top3": d_rank[:k],
            "frtc_top10": f_rank[:10], "direct_top10": d_rank[:10],
            "frtc_n_valid_maps": len(fseeds), "direct_n_valid_maps": len(dseeds),
            "frtc_transition_budget": load_json(HERE / f"selection_{name}_frtc" / "RUN_AUDIT.json")["environment_transition_budget"],
            "direct_transition_budget": load_json(HERE / f"selection_{name}_direct" / "RUN_AUDIT.json")["used_transition_budget"],
            "frtc_behaviorally_distinct_signatures": len(set(fsign.values())),
            "frtc_scores": fs, "direct_scores": ds,
        }
    (HERE / "SELECTION_DECISIONS.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


def bootstrap_lower(diffs: np.ndarray, alpha: float, seed: int, draws: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed); n = len(diffs); means = np.empty(draws)
    for start in range(0, draws, 1000):
        stop = min(draws, start + 1000); idx = rng.integers(0, n, size=(stop-start, n)); means[start:stop] = diffs[idx].mean(axis=1)
    return float(diffs.mean()), float(np.quantile(means, alpha))


def values_by_policy_seed(directory: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for row in read_rows(directory / "values.csv.gz"):
        out.setdefault(row["policy"], {})[int(row["seed"])] = float(row["normalized_utility"])
    return out


def certify(candidates: list[str], cert: dict[str, dict[int, float]], baseline: str, draws: int, seed: int) -> dict[str, Any]:
    rows = []; alpha = .05 / max(1, len(candidates))
    common_all = set(cert[baseline])
    for p in candidates: common_all &= set(cert[p])
    seeds = sorted(common_all)
    for i, p in enumerate(candidates):
        diffs = np.asarray([cert[p][s] - cert[baseline][s] for s in seeds])
        est, lower = bootstrap_lower(diffs, alpha, seed+i, draws)
        rows.append({"policy": p, "estimate_vs_baseline": est, "simultaneous_lower": lower, "certified": lower >= 0})
    eligible = [r for r in rows if r["certified"]]
    selected = max(eligible, key=lambda r: (r["simultaneous_lower"], r["estimate_vs_baseline"], r["policy"]))["policy"] if eligible else baseline
    return {"n_map_clusters": len(seeds), "candidates": candidates, "results": rows, "selected": selected}


def make_certification_decisions(draws: int) -> dict[str, Any]:
    """Freeze certification decisions before any sealed-audit values are opened."""
    protocol = load_protocol(); decisions = load_json(HERE / "SELECTION_DECISIONS.json")
    baseline = protocol["library"]["baseline"]
    cert = values_by_policy_seed(HERE / "certification")
    output = {
        "protocol_sha256": hashlib.sha256(protocol_path().read_bytes()).hexdigest(),
        "selection_decisions_sha256": hashlib.sha256((HERE / "SELECTION_DECISIONS.json").read_bytes()).hexdigest(),
        "certification_audit_sha256": hashlib.sha256((HERE / "certification" / "RUN_AUDIT.json").read_bytes()).hexdigest(),
        "bootstrap_draws": draws,
        "frtc": certify(decisions["primary"]["frtc_top3"], cert, baseline, draws, 20570101),
        "direct": certify(decisions["primary"]["direct_top3"], cert, baseline, draws, 20570201),
    }
    (HERE / "CERTIFICATION_DECISIONS.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


def analyze_final(draws: int) -> dict[str, Any]:
    protocol = load_protocol(); decisions = load_json(HERE / "SELECTION_DECISIONS.json")
    baseline = protocol["library"]["baseline"]
    certification_decisions = load_json(HERE / "CERTIFICATION_DECISIONS.json")
    sealed = values_by_policy_seed(HERE / "sealed_audit")
    sealed_means = {p: float(np.mean(list(v.values()))) for p, v in sealed.items()}
    library = [p for p in sealed_means if p != baseline]
    oracle = max(library, key=lambda p: (sealed_means[p], p)); sealed_rank = sorted(library, key=lambda p: (-sealed_means[p], p)); sealed_top3 = set(sealed_rank[:3])
    cert_f = certification_decisions["frtc"]
    cert_d = certification_decisions["direct"]
    per_rep = {}
    f_wins = 0
    f_regrets = []; d_regrets = []
    for rep in protocol["selection_repetitions"]:
        name = rep["name"]; item = decisions[name]
        fs, ds = item["frtc_scores"], item["direct_scores"]
        fr, dr = ranking(fs), ranking(ds)
        rho_f = spearmanr([fs[p] for p in library], [sealed_means[p] for p in library])
        rho_d = spearmanr([ds[p] for p in library], [sealed_means[p] for p in library])
        f_regret = sealed_means[oracle] - sealed_means[fr[0]]; d_regret = sealed_means[oracle] - sealed_means[dr[0]]
        f_regrets.append(f_regret); d_regrets.append(d_regret); f_wins += int(f_regret < d_regret - 1e-15)
        per_rep[name] = {
            "frtc_top1": fr[0], "direct_top1": dr[0], "frtc_top1_regret": f_regret, "direct_top1_regret": d_regret,
            "frtc_top3_oracle_recall": len(set(fr[:3]) & sealed_top3) / 3.0,
            "direct_top3_oracle_recall": len(set(dr[:3]) & sealed_top3) / 3.0,
            "frtc_spearman": float(rho_f.statistic), "direct_spearman": float(rho_d.statistic),
            "frtc_n_maps": item["frtc_n_valid_maps"], "direct_n_maps": item["direct_n_valid_maps"],
            "frtc_transition_budget": item["frtc_transition_budget"], "direct_transition_budget": item["direct_transition_budget"],
        }
    f_selected, d_selected = cert_f["selected"], cert_d["selected"]
    f_dep_regret = sealed_means[oracle] - sealed_means[f_selected]; d_dep_regret = sealed_means[oracle] - sealed_means[d_selected]
    minimum_unique = int(protocol["primary_success_criteria"]["minimum_behaviorally_distinct_pair_signatures"])
    criteria = {
        "exact_reconstruction": load_json(HERE / "SMOKE_ANALYSIS.json")["requirements"]["exact_reconstruction"],
        "behavioral_diversity": decisions["primary"]["frtc_behaviorally_distinct_signatures"] >= minimum_unique,
        "primary_top1_regret_strictly_lower": per_rep["primary"]["frtc_top1_regret"] < per_rep["primary"]["direct_top1_regret"],
        "wins_at_least_two_of_three": f_wins >= 2,
        "mean_top1_regret_strictly_lower": float(np.mean(f_regrets)) < float(np.mean(d_regrets)),
        "deployed_regret_no_greater": f_dep_regret <= d_dep_regret + 1e-15,
        "zero_baseline_violations": sealed_means[f_selected] >= sealed_means[baseline] and sealed_means[d_selected] >= sealed_means[baseline],
    }
    result = {
        "protocol_sha256": hashlib.sha256(protocol_path().read_bytes()).hexdigest(),
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sealed_n_maps": len(next(iter(sealed.values()))), "oracle": oracle, "oracle_value": sealed_means[oracle],
        "baseline": baseline, "baseline_value": sealed_means[baseline], "behaviorally_distinct_primary": decisions["primary"]["frtc_behaviorally_distinct_signatures"],
        "per_repetition": per_rep, "frtc_regret_wins": f_wins,
        "mean_top1_regret": {"frtc": float(np.mean(f_regrets)), "direct": float(np.mean(d_regrets))},
        "certification": {"frtc": cert_f, "direct": cert_d},
        "deployed": {
            "frtc": {"policy": f_selected, "sealed_value": sealed_means[f_selected], "regret": f_dep_regret},
            "direct": {"policy": d_selected, "sealed_value": sealed_means[d_selected], "regret": d_dep_regret},
        },
        "success_criteria": criteria, "all_primary_success_criteria_hold": all(criteria.values()),
        "claim_boundary": protocol["claim_boundary"],
    }
    (HERE / "ANALYSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--stage", choices=("smoke", "decide", "certify", "final"), required=True); parser.add_argument("--draws", type=int, default=20000); args = parser.parse_args()
    if args.stage == "smoke": result = analyze_smoke()
    elif args.stage == "decide": result = make_decisions()
    elif args.stage == "certify": result = make_certification_decisions(args.draws)
    else: result = analyze_final(args.draws)
    print(json.dumps({k: result[k] for k in result if k in ("all_pass", "all_primary_success_criteria_hold", "oracle", "deployed", "requirements")}, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
