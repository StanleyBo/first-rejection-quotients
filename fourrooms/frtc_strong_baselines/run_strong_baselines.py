#!/usr/bin/env python3
"""Prospectively locked strong-baseline experiment for FRTC."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "frtc_large_library"
sys.path.insert(0, str(PARENT))
import run_frtc as frtc  # noqa: E402
import replay_structural_baselines as structural  # noqa: E402

PROTOCOL = HERE / "PROTOCOL.json"
MAX_COST = 600


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as handle:
        fields = list(rows[0])
        fields.extend(sorted({k for row in rows for k in row} - set(fields)))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(out: Path, payload: dict[str, Any], started: float) -> None:
    payload = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL),
        "runner_sha256": sha256(Path(__file__)),
        "wall_seconds": time.perf_counter() - started,
        "coordinator_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **payload,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "RUN_AUDIT.json").write_text(json.dumps(payload, indent=2) + "\n")


def cfg(block: str) -> dict[str, Any]:
    return next(x for x in load_json(PROTOCOL)["selection_blocks"] if x["name"] == block)


def target_budget(block: str) -> int:
    path = HERE / f"selection_{block}_frtc" / "RUN_AUDIT.json"
    if not path.exists():
        raise RuntimeError("FRTC must be run first to establish its realized ceiling")
    return int(load_json(path)["environment_transition_budget"])


def valid_seed(seed: int, base: dict[str, Any]) -> bool:
    return frtc.precheck(seed, base) is not None


def run_frtc(block: str, workers: int) -> None:
    started = time.perf_counter()
    protocol, base = frtc.load_protocol(), frtc.load_base()
    block_cfg = cfg(block)
    seed_start = int(block_cfg["seed_start"])
    n = int(block_cfg["frtc_requested_maps"])
    jobs = [(seed_start + i, protocol, base) for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(frtc.run_frtc_seed, jobs, chunksize=1))
    rows = [row for result in results for row in result["rows"]]
    out = HERE / f"selection_{block}_frtc"
    write_rows(out / "values.csv.gz", rows)
    audit(out, {
        "method": "frtc", "block": block, "seed_start": seed_start,
        "n_requested_maps": n, "n_valid_maps": sum(int(r["valid"]) for r in results),
        "invalid_seeds": [int(r["seed"]) for r in results if not r["valid"]],
        "n_rows": len(rows),
        "environment_transition_budget": sum(int(r["transition_cost"]) for r in results),
    }, started)


def run_shared(block: str, workers: int) -> None:
    started = time.perf_counter()
    protocol, base = frtc.load_protocol(), frtc.load_base()
    block_cfg = cfg(block)
    seed_start = int(block_cfg["seed_start"])
    n = int(block_cfg["frtc_requested_maps"])
    jobs = [(seed_start + i, protocol, base) for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        costs = list(pool.map(structural.structural_seed, jobs, chunksize=1))
    budget = target_budget(block)
    retained: list[int] = []
    used = 0
    for row in costs:
        if not row["valid"]:
            continue
        cost = int(row["shared_prefix_transitions"])
        if used + cost > budget:
            break
        retained.append(int(row["seed"]))
        used += cost
    frtc_rows = read_rows(HERE / f"selection_{block}_frtc" / "values.csv.gz")
    retained_set = set(retained)
    rows = [row for row in frtc_rows if int(row["seed"]) in retained_set]
    selected_costs = [row for row in costs if int(row["seed"]) in retained_set]
    out = HERE / f"selection_{block}_shared"
    write_rows(out / "values.csv.gz", rows)
    audit(out, {
        "method": "shared_prefix_no_dedup", "block": block,
        "target_transition_budget": budget, "used_transition_budget": used,
        "unused_transition_budget": budget - used, "n_valid_maps": len(retained),
        "n_rows": len(rows),
        "raw_calls": sum(int(x["shared_prefix_raw_calls"]) for x in selected_costs),
        "continuation_calls": sum(int(x["shared_prefix_continuation_calls"]) for x in selected_costs),
        "cost_reconstruction_only": True,
    }, started)


def terminal_order(block: str, seed: int, policies: list[str]) -> list[str]:
    protocol_hash = sha256(PROTOCOL)
    return sorted(policies, key=lambda p: (hashlib.sha256(
        f"{protocol_hash}|{block}|{seed}|{p}".encode()).hexdigest(), p))


def evaluate_policy_map(seed: int, policies: list[str], protocol: dict[str, Any],
                        base: dict[str, Any], workers: int) -> list[dict[str, Any]]:
    jobs = [(seed, policy, protocol, base) for policy in policies]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(frtc.run_direct_seed_policy, jobs, chunksize=4))
    valid = [row for row in rows if int(row["valid"]) == 1]
    if valid and len(valid) != len(policies):
        raise RuntimeError("policy-dependent validity")
    return valid


def run_direct_partial(block: str, workers: int) -> None:
    started = time.perf_counter()
    protocol, base = frtc.load_protocol(), frtc.load_base()
    policies = frtc.policy_ids(protocol)
    budget = target_budget(block)
    seed = int(cfg(block)["seed_start"])
    used = 0
    retained: list[dict[str, Any]] = []
    complete_maps = 0
    terminal_seed = None
    terminal_n = 0
    executed_excluded_cost = 0
    while True:
        if not valid_seed(seed, base):
            seed += 1
            continue
        rows = evaluate_policy_map(seed, policies, protocol, base, workers)
        cost = sum(int(row["transition_cost"]) for row in rows)
        if used + cost <= budget:
            retained.extend(rows); used += cost; complete_maps += 1; seed += 1
            continue
        executed_excluded_cost = cost
        terminal_seed = seed
        available_before_outcomes = budget - used
        terminal_n = min(len(policies), available_before_outcomes // MAX_COST)
        by_policy = {str(row["policy"]): row for row in rows}
        for policy in terminal_order(block, seed, policies)[:terminal_n]:
            row = by_policy[policy]
            retained.append(row); used += int(row["transition_cost"])
        break
    out = HERE / f"selection_{block}_direct_partial"
    write_rows(out / "values.csv.gz", retained)
    audit(out, {
        "method": "direct_terminal_partial", "block": block,
        "target_transition_budget": budget, "used_transition_budget": used,
        "unused_transition_budget": budget - used, "n_complete_valid_maps": complete_maps,
        "terminal_seed": terminal_seed, "terminal_retained_policy_rows": terminal_n,
        "terminal_prefix_length_fixed_with_max_cost_reserve": True,
        "executed_but_excluded_terminal_map_cost": executed_excluded_cost,
        "n_rows": len(retained),
    }, started)


def policy_means(rows: list[dict[str, Any]]) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for row in rows:
        values.setdefault(str(row["policy"]), []).append(float(row["normalized_utility"]))
    return {policy: float(np.mean(obs)) for policy, obs in values.items()}


def run_successive_halving(block: str, workers: int) -> None:
    started = time.perf_counter()
    experiment = load_json(PROTOCOL)
    protocol, base = frtc.load_protocol(), frtc.load_base()
    active = sorted(frtc.policy_ids(protocol))
    budget = target_budget(block)
    seed = int(cfg(block)["seed_start"])
    retained: list[dict[str, Any]] = []
    used = 0
    stages: list[dict[str, Any]] = []
    excluded_terminal_cost = 0
    for stage_index, requested_maps in enumerate(experiment["successive_halving_stage_maps"]):
        if len(active) == 1:
            break
        stage_rows: list[dict[str, Any]] = []
        completed = 0
        stopped = False
        while completed < int(requested_maps):
            while not valid_seed(seed, base):
                seed += 1
            rows = evaluate_policy_map(seed, active, protocol, base, workers)
            cost = sum(int(row["transition_cost"]) for row in rows)
            if used + cost > budget:
                excluded_terminal_cost = cost
                stopped = True
                break
            retained.extend(rows); stage_rows.extend(rows); used += cost
            completed += 1; seed += 1
        means = policy_means(retained)
        ordered = sorted(active, key=lambda p: (-means[p], p))
        keep_n = max(1, (len(active) + 1) // 2)
        next_active = ordered[:keep_n]
        stages.append({
            "stage": stage_index, "requested_new_maps": int(requested_maps),
            "completed_new_maps": completed, "active_before": len(active),
            "active_after": len(next_active), "stage_rows": len(stage_rows),
            "used_transitions_after": used, "stopped_for_budget": stopped,
        })
        active = next_active
        if stopped:
            break
    means = policy_means(retained)
    selected = sorted(active, key=lambda p: (-means[p], p))[0]
    out = HERE / f"selection_{block}_successive_halving"
    write_rows(out / "values.csv.gz", retained)
    audit(out, {
        "method": "direct_successive_halving", "block": block,
        "target_transition_budget": budget, "used_transition_budget": used,
        "unused_transition_budget": budget - used, "n_rows": len(retained),
        "n_distinct_maps": len({int(row["seed"]) for row in retained}),
        "selected_policy": selected, "final_active_count": len(active),
        "stages": stages, "executed_but_excluded_terminal_cost": excluded_terminal_cost,
    }, started)


def run_audit(workers: int) -> None:
    lock = HERE / "SELECTION_LOCK.json"
    if not lock.exists():
        raise RuntimeError("SELECTION_LOCK.json must exist before sealed audit execution")
    started = time.perf_counter()
    experiment = load_json(PROTOCOL)
    cfg_audit = experiment["sealed_audit"]
    protocol, base = frtc.load_protocol(), frtc.load_base()
    policies = frtc.policy_ids(protocol) + [protocol["library"]["baseline"]]
    seed_start, n = int(cfg_audit["seed_start"]), int(cfg_audit["n_requested_maps"])
    jobs = [(seed_start + i, policy, protocol, base) for i in range(n) for policy in policies]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        computed = list(pool.map(frtc.run_direct_seed_policy, jobs, chunksize=4))
    rows = [row for row in computed if int(row["valid"]) == 1]
    out = HERE / "sealed_audit"
    write_rows(out / "values.csv.gz", rows)
    audit(out, {
        "method": "sealed_direct_full_library", "seed_start": seed_start,
        "n_requested_maps": n, "n_valid_maps": len({int(row["seed"]) for row in rows}),
        "n_policies": len(policies), "n_rows": len(rows),
        "environment_transition_budget": sum(int(row["transition_cost"]) for row in rows),
        "selection_lock_sha256": sha256(lock),
    }, started)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True,
                        choices=("frtc", "shared", "direct-partial", "successive-halving", "sealed-audit"))
    parser.add_argument("--block", choices=("confirm_a", "confirm_b", "confirm_c"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.stage != "sealed-audit" and not args.block:
        parser.error("--block is required for selection stages")
    if args.stage == "frtc": run_frtc(args.block, args.workers)
    elif args.stage == "shared": run_shared(args.block, args.workers)
    elif args.stage == "direct-partial": run_direct_partial(args.block, args.workers)
    elif args.stage == "successive-halving": run_successive_halving(args.block, args.workers)
    else: run_audit(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
