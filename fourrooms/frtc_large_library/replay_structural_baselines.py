#!/usr/bin/env python3
"""Post-confirmation structural and terminal-tail replays for FRTC.

This script does not alter the frozen protocol or its decisions.  It implements
the single rules in POST_CONFIRMATION_REPLAY_PROTOCOL.json and labels all
outputs as post-confirmation robustness evidence.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

import run_frtc as frtc


HERE = Path(__file__).resolve().parent
REPLAY_PROTOCOL = HERE / "POST_CONFIRMATION_REPLAY_PROTOCOL.json"
OUT = HERE / "post_confirmation_replay"
REPS = ("primary", "validation_a", "validation_b")
MAX_MAP_POLICY_TRANSITIONS = 12 * 50


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_rows(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        handle = gzip.open(path, "wt", newline="")
    else:
        handle = path.open("w", newline="")
    with handle:
        fieldnames = list(rows[0])
        fieldnames.extend(sorted({key for row in rows for key in row} - set(fieldnames)))
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def selection_matrix(rep: str) -> tuple[list[dict[str, str]], dict[int, dict[str, float]]]:
    rows = read_rows(HERE / f"selection_{rep}_frtc" / "values.csv.gz")
    matrix: dict[int, dict[str, float]] = {}
    for row in rows:
        matrix.setdefault(int(row["seed"]), {})[row["policy"]] = float(row["normalized_utility"])
    return rows, matrix


def structural_context(seed: int, failure: str, severity: str, construct: dict[str, Any],
                       protocol: dict[str, Any], base: dict[str, Any]) -> dict[str, int]:
    specs = frtc.make_gate_specs(protocol)
    fallbacks = list(protocol["library"]["fallbacks"])
    env = frtc.make_env(base, seed)
    horizon = int(base["environment"]["horizon"])
    initial = frtc.uf.extract_world(env)
    center = tuple(initial["agent"])
    frozen = frtc.uf.bfs_values(initial)
    first: dict[str, int | None] = {spec["id"]: None for spec in specs}
    snapshots: dict[int, Any] = {}
    raw_length = 0
    try:
        while raw_length < horizon:
            if raw_length == int(construct["event_time"]) and failure != "none":
                frtc.apply_failure(env, failure, construct)
            obs = frtc.uf.make_obs(frtc.uf.extract_world(env))
            newly = False
            for spec in specs:
                if first[spec["id"]] is None and frtc.gate_fires(
                        spec, raw_length, obs, frozen, center):
                    first[spec["id"]] = raw_length
                    newly = True
            if newly and raw_length not in snapshots:
                snapshots[raw_length] = copy.deepcopy(env)
            raw_action, _gap, _supported = frtc.uf.best_action(obs, frozen)
            action = raw_action or frtc.uf.I0_greedy_local(obs)
            _success, done = frtc.step_and_check(env, action)
            raw_length += 1
            if done:
                break
    finally:
        env.close()

    continuation_lengths: dict[tuple[int, str], int] = {}
    try:
        for trigger_t in sorted({int(t) for t in first.values() if t is not None}):
            for fallback in fallbacks:
                result = frtc.simulate_fallback(
                    snapshots[trigger_t], fallback, trigger_t, horizon, failure, construct)
                continuation_lengths[(trigger_t, fallback)] = int(result["transitions"])
    finally:
        for snapshot in snapshots.values():
            snapshot.close()

    rejecting = [int(t) for t in first.values() if t is not None]
    quotient_continuations = sum(continuation_lengths.values())
    shared_continuations = sum(
        continuation_lengths[(trigger_t, fallback)]
        for trigger_t in rejecting for fallback in fallbacks
    )
    direct_transitions = 0
    for trigger_t in first.values():
        for fallback in fallbacks:
            if trigger_t is None:
                direct_transitions += raw_length
            else:
                direct_transitions += int(trigger_t) + continuation_lengths[(int(trigger_t), fallback)]
    return {
        "frtc_transitions": raw_length + quotient_continuations,
        "shared_prefix_transitions": raw_length + shared_continuations,
        "direct_transitions": direct_transitions,
        "frtc_raw_calls": 1,
        "frtc_continuation_calls": len(continuation_lengths),
        "shared_prefix_raw_calls": 1,
        "shared_prefix_continuation_calls": len(rejecting) * len(fallbacks),
        "direct_full_policy_calls": len(specs) * len(fallbacks),
    }


def structural_seed(job: tuple[int, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    seed, protocol, base = job
    constructs = frtc.precheck(seed, base)
    if constructs is None:
        return {"seed": seed, "valid": 0}
    totals = {
        "frtc_transitions": 0,
        "shared_prefix_transitions": 0,
        "direct_transitions": 0,
        "frtc_raw_calls": 0,
        "frtc_continuation_calls": 0,
        "shared_prefix_raw_calls": 0,
        "shared_prefix_continuation_calls": 0,
        "direct_full_policy_calls": 0,
    }
    for failure in protocol["target_distribution"]["failure"]:
        for severity in protocol["target_distribution"]["severity"]:
            result = structural_context(
                seed, failure, severity, constructs[severity], protocol, base)
            for key in totals:
                totals[key] += int(result[key])
    return {"seed": seed, "valid": 1, **totals}


def rank(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda policy: (-scores[policy], policy))


def scores_from_matrix(matrix: dict[int, dict[str, float]], seeds: list[int]) -> dict[str, float]:
    policies = sorted(next(iter(matrix.values())))
    return {policy: float(np.mean([matrix[seed][policy] for seed in seeds])) for policy in policies}


def sealed_reference() -> tuple[dict[str, float], list[str], str, set[str]]:
    rows = read_rows(HERE / "sealed_audit" / "values.csv.gz")
    values: dict[str, list[float]] = {}
    for row in rows:
        values.setdefault(row["policy"], []).append(float(row["normalized_utility"]))
    means = {policy: float(np.mean(observations)) for policy, observations in values.items()}
    baseline = frtc.load_protocol()["library"]["baseline"]
    library = sorted(policy for policy in means if policy != baseline)
    oracle = max(library, key=lambda policy: (means[policy], policy))
    ordered = sorted(library, key=lambda policy: (-means[policy], policy))
    return means, library, oracle, set(ordered[:3])


def ranking_metrics(scores: dict[str, float], sealed: dict[str, float], library: list[str],
                    oracle: str, sealed_top3: set[str]) -> dict[str, Any]:
    ordered = rank({policy: scores[policy] for policy in library})
    rho = spearmanr([scores[policy] for policy in library], [sealed[policy] for policy in library])
    return {
        "top1": ordered[0],
        "sealed_top1_regret": sealed[oracle] - sealed[ordered[0]],
        "sealed_top3_recall": len(set(ordered[:3]) & sealed_top3) / 3.0,
        "sealed_spearman": float(rho.statistic),
    }


def validate_direct_costs(rep: str, structural: dict[int, dict[str, Any]]) -> dict[str, Any]:
    rows = read_rows(HERE / f"selection_{rep}_direct" / "values.csv.gz")
    observed: dict[int, int] = {}
    for row in rows:
        observed[int(row["seed"])] = observed.get(int(row["seed"]), 0) + int(row["transition_cost"])
    common = sorted(set(observed) & set(structural))
    diffs = [abs(observed[seed] - int(structural[seed]["direct_transitions"])) for seed in common]
    return {
        "n_common_maps": len(common),
        "max_abs_direct_transition_difference": max(diffs, default=0),
        "exact": all(diff == 0 for diff in diffs),
    }


def fixed_tail_order(rep: str, seed: int, policies: list[str], parent_hash: str) -> list[str]:
    def key(policy: str) -> tuple[str, str]:
        payload = f"{parent_hash}|{rep}|direct_terminal_tail|{seed}|{policy}"
        return hashlib.sha256(payload.encode()).hexdigest(), policy
    return sorted(policies, key=key)


def next_construct_valid_seed(rep: str, base: dict[str, Any]) -> int:
    audit = load_json(HERE / f"selection_{rep}_direct" / "RUN_AUDIT.json")
    rep_cfg = next(item for item in frtc.load_protocol()["selection_repetitions"] if item["name"] == rep)
    seed = int(rep_cfg["seed_start"]) + int(audit["n_complete_requested_map_rounds"])
    while frtc.precheck(seed, base) is None:
        seed += 1
    return seed


def replay_tail(rep: str, workers: int, sealed: dict[str, float], library: list[str],
                oracle: str, sealed_top3: set[str], parent_hash: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    protocol, base = frtc.load_protocol(), frtc.load_base()
    policies = frtc.policy_ids(protocol)
    audit = load_json(HERE / f"selection_{rep}_direct" / "RUN_AUDIT.json")
    budget = int(audit["target_frtc_transition_budget"])
    used = int(audit["used_transition_budget"])
    seed = next_construct_valid_seed(rep, base)
    jobs = [(seed, policy, protocol, base) for policy in policies]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        computed = list(pool.map(frtc.run_direct_seed_policy, jobs, chunksize=4))
    by_policy = {row["policy"]: row for row in computed if int(row["valid"]) == 1}
    if set(by_policy) != set(policies):
        raise RuntimeError(f"terminal map for {rep} did not yield the complete frozen library")
    order = fixed_tail_order(rep, seed, policies, parent_hash)
    retained: list[dict[str, Any]] = []
    for policy in order:
        if budget - used < MAX_MAP_POLICY_TRANSITIONS:
            break
        row = by_policy[policy]
        used += int(row["transition_cost"])
        retained.append(row)
    if used > budget:
        raise RuntimeError(f"terminal-tail replay exceeded budget in {rep}")

    original = read_rows(HERE / f"selection_{rep}_direct" / "values.csv.gz")
    observations: dict[str, list[float]] = {policy: [] for policy in policies}
    for row in original:
        observations[row["policy"]].append(float(row["normalized_utility"]))
    for row in retained:
        observations[row["policy"]].append(float(row["normalized_utility"]))
    scores = {policy: float(np.mean(values)) for policy, values in observations.items()}
    counts = np.asarray([len(values) for values in observations.values()], dtype=int)
    metrics = ranking_metrics(scores, sealed, library, oracle, sealed_top3)
    result = {
        "method": "direct_terminal_tail",
        "terminal_seed": seed,
        "transition_budget": budget,
        "used_transitions": used,
        "unused_transitions": budget - used,
        "retained_terminal_map_policy_rows": len(retained),
        "map_policy_observations": len(original) + len(retained),
        "full_policy_context_rollouts": 12 * (len(original) + len(retained)),
        "per_policy_n": {
            "min": int(counts.min()),
            "median": float(np.median(counts)),
            "max": int(counts.max()),
        },
        **metrics,
    }
    return result, retained


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repetitions", nargs="*", choices=REPS, default=list(REPS))
    parser.add_argument("--skip-tail", action="store_true")
    parser.add_argument("--reuse-structural", action="store_true")
    args = parser.parse_args()

    protocol = frtc.load_protocol()
    replay_protocol = load_json(REPLAY_PROTOCOL)
    parent_hash = sha256(HERE / "PROTOCOL.json")
    if parent_hash != replay_protocol["parent_protocol_sha256"]:
        raise RuntimeError("parent protocol hash does not match the replay protocol")
    sealed, library, oracle, sealed_top3 = sealed_reference()
    analysis = load_json(HERE / "ANALYSIS.json")
    out_reps: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    OUT.mkdir(parents=True, exist_ok=True)
    for rep in args.repetitions:
        _rows, matrix = selection_matrix(rep)
        valid_seeds = sorted(matrix)
        structural_path = OUT / f"structural_{rep}.csv.gz"
        if args.reuse_structural and structural_path.exists():
            structural_rows = [
                {key: int(value) for key, value in row.items()}
                for row in read_rows(structural_path)
            ]
        else:
            jobs = [(seed, protocol, frtc.load_base()) for seed in valid_seeds]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                structural_rows = list(pool.map(structural_seed, jobs, chunksize=1))
        if any(int(row["valid"]) != 1 for row in structural_rows):
            raise RuntimeError(f"a frozen construct-valid seed became invalid in {rep}")
        structural = {int(row["seed"]): row for row in structural_rows}
        write_rows(structural_path, structural_rows)

        budget = int(load_json(HERE / f"selection_{rep}_frtc" / "RUN_AUDIT.json")["environment_transition_budget"])
        replay_frtc_cost = sum(int(row["frtc_transitions"]) for row in structural_rows)
        if replay_frtc_cost != budget:
            raise RuntimeError(f"FRTC cost replay mismatch in {rep}: {replay_frtc_cost} != {budget}")
        shared_seeds: list[int] = []
        shared_cost = 0
        for seed in valid_seeds:
            cost = int(structural[seed]["shared_prefix_transitions"])
            if shared_cost + cost > budget:
                break
            shared_seeds.append(seed)
            shared_cost += cost
        shared_scores = scores_from_matrix(matrix, shared_seeds)
        shared_metrics = ranking_metrics(shared_scores, sealed, library, oracle, sealed_top3)
        shared = {
            "method": "shared_prefix_no_dedup",
            "n_maps": len(shared_seeds),
            "transition_budget": budget,
            "used_transitions": shared_cost,
            "unused_transitions": budget - shared_cost,
            "raw_calls": sum(int(structural[seed]["shared_prefix_raw_calls"]) for seed in shared_seeds),
            "continuation_calls": sum(int(structural[seed]["shared_prefix_continuation_calls"]) for seed in shared_seeds),
            **shared_metrics,
        }
        frtc_metrics = analysis["per_repetition"][rep]
        frtc_result = {
            "method": "frtc",
            "n_maps": len(valid_seeds),
            "transition_budget": budget,
            "used_transitions": replay_frtc_cost,
            "raw_calls": sum(int(row["frtc_raw_calls"]) for row in structural_rows),
            "continuation_calls": sum(int(row["frtc_continuation_calls"]) for row in structural_rows),
            "top1": frtc_metrics["frtc_top1"],
            "sealed_top1_regret": frtc_metrics["frtc_top1_regret"],
            "sealed_top3_recall": frtc_metrics["frtc_top3_oracle_recall"],
            "sealed_spearman": frtc_metrics["frtc_spearman"],
        }
        original_direct = {
            "method": "direct_complete_rounds",
            "n_maps": frtc_metrics["direct_n_maps"],
            "transition_budget": budget,
            "used_transitions": frtc_metrics["direct_transition_budget"],
            "full_policy_context_rollouts": 12 * 432 * frtc_metrics["direct_n_maps"],
            "top1": frtc_metrics["direct_top1"],
            "sealed_top1_regret": frtc_metrics["direct_top1_regret"],
            "sealed_top3_recall": frtc_metrics["direct_top3_oracle_recall"],
            "sealed_spearman": frtc_metrics["direct_spearman"],
        }
        tail_result = None
        if not args.skip_tail:
            tail_result, retained = replay_tail(
                rep, args.workers, sealed, library, oracle, sealed_top3, parent_hash)
            write_rows(OUT / f"direct_terminal_tail_{rep}.csv.gz", retained)

        direct_validation = validate_direct_costs(rep, structural)
        if not direct_validation["exact"]:
            raise RuntimeError(f"direct transition accounting failed validation in {rep}")
        out_reps[rep] = {
            "frtc": frtc_result,
            "shared_prefix_no_dedup": shared,
            "direct_complete_rounds": original_direct,
            "direct_terminal_tail": tail_result,
            "transition_accounting_validation": direct_validation,
        }
        for record in (frtc_result, shared, original_direct, tail_result):
            if record is not None:
                summary_rows.append({"repetition": rep, **record})
        print(f"completed {rep}: FRTC/shared maps {len(valid_seeds)}/{len(shared_seeds)}", flush=True)

    input_paths = [
        HERE / "PROTOCOL.json",
        HERE / "ANALYSIS.json",
        HERE / "sealed_audit" / "values.csv.gz",
    ]
    for rep in args.repetitions:
        input_paths.extend([
            HERE / f"selection_{rep}_frtc" / "values.csv.gz",
            HERE / f"selection_{rep}_direct" / "values.csv.gz",
        ])
    output = {
        "status": "post-confirmation deterministic robustness replay",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "replay_protocol_sha256": sha256(REPLAY_PROTOCOL),
        "parent_protocol_sha256": parent_hash,
        "script_sha256": sha256(Path(__file__)),
        "input_sha256": {str(path.relative_to(HERE)): sha256(path) for path in input_paths},
        "sealed_audit_role": replay_protocol["sealed_audit_role"],
        "oracle": oracle,
        "repetitions": out_reps,
        "interpretation": (
            "Shared-prefix/no-dedup is an exact structural ablation that repeats nominal "
            "checkpoint-fallback continuations; terminal-tail is a fixed post-confirmation "
            "sensitivity to retaining budget-feasible observations from the last direct map."
        ),
    }
    (HERE / "POST_CONFIRMATION_REPLAY.json").write_text(json.dumps(output, indent=2) + "\n")
    write_rows(OUT / "summary.csv", summary_rows)
    print(json.dumps({rep: out_reps[rep] for rep in args.repetitions}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
