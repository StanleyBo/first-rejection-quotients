#!/usr/bin/env python3
"""Flexible single-process timing and component benchmark for FRTC.

This script is deliberately separate from the frozen v1 benchmark.  It uses
the same environment and policy definitions but supports outcome-free nested
gate subsets and unique per-run output files.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "frtc_large_library"
sys.path.insert(0, str(PARENT))
import run_frtc as frtc  # noqa: E402

PROTOCOL_PATH = HERE / "PROTOCOL.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_seeds(n_maps: int) -> list[int]:
    cfg = load_json(PROTOCOL_PATH)
    base = frtc.load_base()
    seed = int(cfg["seed_start"])
    seeds: list[int] = []
    while len(seeds) < n_maps:
        if frtc.precheck(seed, base) is not None:
            seeds.append(seed)
        seed += 1
    return seeds


def selected_specs(gate_count: int, protocol: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = load_json(PROTOCOL_PATH)
    specs = frtc.make_gate_specs(protocol)
    salt = cfg["protocol_name"]
    ordered = sorted(
        specs,
        key=lambda spec: (hashlib.sha256(f"{salt}|{spec['id']}".encode()).hexdigest(), spec["id"]),
    )
    if gate_count > len(ordered):
        raise ValueError(f"requested {gate_count} gates from {len(ordered)}")
    return ordered[:gate_count]


def empty_components() -> dict[str, float]:
    return {
        "initialization_seconds": 0.0,
        "gate_scoring_seconds": 0.0,
        "raw_backbone_seconds": 0.0,
        "snapshot_seconds": 0.0,
        "restore_seconds": 0.0,
        "continuation_seconds": 0.0,
        "materialization_seconds": 0.0,
        "full_policy_seconds": 0.0,
    }


def profiled_fallback(snapshot: Any, fallback: str, logical_t: int, horizon: int,
                      failure: str, construct: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
    started = time.perf_counter()
    env = copy.deepcopy(snapshot)
    restore_seconds = time.perf_counter() - started
    trigger_t = logical_t
    planner_calls = 1
    success = 0
    transitions = 0
    actions: list[str] = []
    started = time.perf_counter()
    try:
        while logical_t < horizon:
            if (trigger_t < int(construct["event_time"])
                    and logical_t == int(construct["event_time"])
                    and failure != "none"):
                frtc.apply_failure(env, failure, construct)
            obs = frtc.uf.make_obs(frtc.uf.extract_world(env))
            action, calls = frtc.uf.fallback_action(fallback, obs)
            planner_calls += int(calls)
            actions.append(action)
            done_success, done = frtc.step_and_check(env, action)
            logical_t += 1
            transitions += 1
            if done_success:
                success = 1
                break
            if done:
                break
    finally:
        env.close()
    continuation_seconds = time.perf_counter() - started
    return ({"success": success, "planner_calls": planner_calls,
             "transitions": transitions, "actions": actions},
            restore_seconds, continuation_seconds)


def branch_context(method: str, specs: list[dict[str, Any]], seed: int, failure: str,
                   severity: str, construct: dict[str, Any], protocol: dict[str, Any],
                   base: dict[str, Any]) -> dict[str, Any]:
    components = empty_components()
    started = time.perf_counter()
    env = frtc.make_env(base, seed)
    horizon = int(base["environment"]["horizon"])
    initial = frtc.uf.extract_world(env)
    center = tuple(initial["agent"])
    frozen = frtc.uf.bfs_values(initial)
    components["initialization_seconds"] += time.perf_counter() - started

    fallbacks = list(protocol["library"]["fallbacks"])
    first: dict[str, int | None] = {spec["id"]: None for spec in specs}
    snapshots: dict[int, Any] = {}
    raw_success = 0
    raw_length = 0
    raw_actions: list[str] = []
    raw_started = time.perf_counter()
    gate_seconds = 0.0
    snapshot_seconds = 0.0
    try:
        while raw_length < horizon:
            if raw_length == int(construct["event_time"]) and failure != "none":
                frtc.apply_failure(env, failure, construct)
            obs = frtc.uf.make_obs(frtc.uf.extract_world(env))
            gate_started = time.perf_counter()
            newly = False
            for spec in specs:
                if first[spec["id"]] is None and frtc.gate_fires(
                        spec, raw_length, obs, frozen, center):
                    first[spec["id"]] = raw_length
                    newly = True
            gate_seconds += time.perf_counter() - gate_started
            if newly and raw_length not in snapshots:
                snapshot_started = time.perf_counter()
                snapshots[raw_length] = copy.deepcopy(env)
                snapshot_seconds += time.perf_counter() - snapshot_started
            raw_action, _gap, _supported = frtc.uf.best_action(obs, frozen)
            action = raw_action or frtc.uf.I0_greedy_local(obs)
            raw_actions.append(action)
            done_success, done = frtc.step_and_check(env, action)
            raw_length += 1
            if done_success:
                raw_success = 1
            if done:
                break
    finally:
        env.close()
    raw_total = time.perf_counter() - raw_started
    components["gate_scoring_seconds"] += gate_seconds
    components["snapshot_seconds"] += snapshot_seconds
    components["raw_backbone_seconds"] += max(0.0, raw_total - gate_seconds - snapshot_seconds)

    payloads: dict[tuple[Any, str], dict[str, Any]] = {}
    transitions = raw_length
    continuation_calls = 0
    try:
        if method == "frtc":
            jobs = [(trigger, fallback) for trigger in sorted(snapshots) for fallback in fallbacks]
        else:
            jobs = [(int(first[spec["id"]]), fallback)
                    for spec in specs if first[spec["id"]] is not None
                    for fallback in fallbacks]
        for job_index, (trigger, fallback) in enumerate(jobs):
            out, restore, continuation = profiled_fallback(
                snapshots[trigger], fallback, trigger, horizon, failure, construct)
            key: tuple[Any, str]
            if method == "frtc":
                key = (trigger, fallback)
            else:
                key = (job_index, fallback)
            payloads[key] = out
            components["restore_seconds"] += restore
            components["continuation_seconds"] += continuation
            transitions += int(out["transitions"])
            continuation_calls += 1

        materialize_started = time.perf_counter()
        checksum = 0.0
        value_records: list[str] = []
        lam = float(protocol["utility"]["lambda_per_extra_planner_call"])
        if method == "frtc":
            for spec in specs:
                trigger = first[spec["id"]]
                for fallback in fallbacks:
                    if trigger is None:
                        success, planner_calls = raw_success, 1
                        actions = list(raw_actions)
                    else:
                        out = payloads[(int(trigger), fallback)]
                        success, planner_calls = int(out["success"]), int(out["planner_calls"])
                        actions = raw_actions[:int(trigger)] + list(out["actions"])
                    utility = frtc.normalized_utility(success, planner_calls, lam, horizon)
                    token_reject = -1 if trigger is None else int(trigger)
                    token = hashlib.sha256(
                        f"{failure}:{severity}:{token_reject}:{','.join(actions)}".encode()
                    ).hexdigest()[:20]
                    checksum += float(utility)
                    value_records.append(
                        f"{seed}|{failure}|{severity}|{spec['id']}|{fallback}|{utility:.17g}|{token}"
                    )
        else:
            job_index = 0
            for spec in specs:
                trigger = first[spec["id"]]
                for fallback in fallbacks:
                    if trigger is None:
                        success, planner_calls = raw_success, 1
                        actions = list(raw_actions)
                    else:
                        out = payloads[(job_index, fallback)]
                        success, planner_calls = int(out["success"]), int(out["planner_calls"])
                        actions = raw_actions[:int(trigger)] + list(out["actions"])
                        job_index += 1
                    utility = frtc.normalized_utility(success, planner_calls, lam, horizon)
                    token_reject = -1 if trigger is None else int(trigger)
                    token = hashlib.sha256(
                        f"{failure}:{severity}:{token_reject}:{','.join(actions)}".encode()
                    ).hexdigest()[:20]
                    checksum += float(utility)
                    value_records.append(
                        f"{seed}|{failure}|{severity}|{spec['id']}|{fallback}|{utility:.17g}|{token}"
                    )
        components["materialization_seconds"] += time.perf_counter() - materialize_started
    finally:
        for snapshot in snapshots.values():
            snapshot.close()

    distinct_edges = len(snapshots) * len(fallbacks)
    return {
        "transitions": transitions,
        "raw_calls": 1,
        "continuation_calls": continuation_calls,
        "full_policy_calls": 0,
        "snapshot_count": len(snapshots),
        "distinct_edges": distinct_edges,
        "checksum": checksum,
        "value_records": value_records,
        "components": components,
    }


def direct_context(spec: dict[str, Any], fallback: str, seed: int, failure: str,
                   severity: str, construct: dict[str, Any], protocol: dict[str, Any],
                   base: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    out = frtc.run_direct_context(
        seed, failure, severity, construct, spec, fallback, protocol, base)
    elapsed = time.perf_counter() - started
    components = empty_components()
    components["full_policy_seconds"] = elapsed
    utility = float(out["utility"])
    policy_id = f"{spec['id']}|{fallback}"
    return {
        "transitions": int(out["transition_cost"]),
        "raw_calls": 0,
        "continuation_calls": 0,
        "full_policy_calls": 1,
        "snapshot_count": 0,
        "distinct_edges": 0,
        "checksum": utility,
        "value_records": [
            f"{seed}|{failure}|{severity}|{policy_id}|{utility:.17g}|{out['trace_token']}"
        ],
        "components": components,
    }


def add_result(total: dict[str, Any], result: dict[str, Any]) -> None:
    for key in ("transitions", "raw_calls", "continuation_calls", "full_policy_calls",
                "snapshot_count", "distinct_edges"):
        total[key] += int(result[key])
    total["checksum"] += float(result["checksum"])
    total["value_records"].extend(result["value_records"])
    for key, value in result["components"].items():
        total["components"][key] += float(value)


def run(method: str, gate_count: int, n_maps: int) -> dict[str, Any]:
    protocol = frtc.load_protocol()
    base = frtc.load_base()
    specs = selected_specs(gate_count, protocol)
    fallbacks = list(protocol["library"]["fallbacks"])
    seeds = valid_seeds(n_maps)
    total: dict[str, Any] = {
        "transitions": 0, "raw_calls": 0, "continuation_calls": 0,
        "full_policy_calls": 0, "snapshot_count": 0, "distinct_edges": 0,
        "checksum": 0.0, "value_records": [], "components": empty_components(),
    }
    per_map: list[dict[str, Any]] = []
    started = time.perf_counter()
    for seed in seeds:
        map_started = time.perf_counter()
        map_total: dict[str, Any] = {
            "transitions": 0, "raw_calls": 0, "continuation_calls": 0,
            "full_policy_calls": 0, "snapshot_count": 0, "distinct_edges": 0,
            "checksum": 0.0, "value_records": [], "components": empty_components(),
        }
        constructs = frtc.precheck(seed, base)
        if constructs is None:
            raise RuntimeError("selected seed became construct-invalid")
        for failure in protocol["target_distribution"]["failure"]:
            for severity in protocol["target_distribution"]["severity"]:
                construct = constructs[severity]
                if method in ("frtc", "shared_prefix_no_dedup"):
                    result = branch_context(
                        method, specs, seed, failure, severity, construct, protocol, base)
                    add_result(map_total, result)
                else:
                    for spec in specs:
                        for fallback in fallbacks:
                            result = direct_context(
                                spec, fallback, seed, failure, severity, construct, protocol, base)
                            add_result(map_total, result)
        map_wall = time.perf_counter() - map_started
        add_result(total, map_total)
        map_denominator = gate_count * len(fallbacks) * len(
            protocol["target_distribution"]["failure"]) * len(
            protocol["target_distribution"]["severity"])
        per_map.append({
            "seed": seed,
            "wall_seconds": map_wall,
            "transitions": map_total["transitions"],
            "raw_calls": map_total["raw_calls"],
            "continuation_calls": map_total["continuation_calls"],
            "full_policy_calls": map_total["full_policy_calls"],
            "snapshot_count": map_total["snapshot_count"],
            "distinct_edges": map_total["distinct_edges"],
            "distinct_edge_ratio": map_total["distinct_edges"] / map_denominator,
            "checksum": map_total["checksum"],
            "value_digest": hashlib.sha256(
                "\n".join(map_total["value_records"]).encode()
            ).hexdigest(),
            "components": map_total["components"],
        })
    total_wall = time.perf_counter() - started
    policy_count = gate_count * len(fallbacks)
    context_count = n_maps * len(protocol["target_distribution"]["failure"]) * len(
        protocol["target_distribution"]["severity"])
    denominator = policy_count * context_count
    value_records = total.pop("value_records")
    return {
        **total,
        "wall_seconds": total_wall,
        "value_digest": hashlib.sha256("\n".join(value_records).encode()).hexdigest(),
        "per_map": per_map,
        "seeds": seeds,
        "gate_count": gate_count,
        "policy_count": policy_count,
        "context_count": context_count,
        "distinct_edge_ratio": total["distinct_edges"] / denominator if denominator else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("frtc", "shared_prefix_no_dedup", "direct_full_library"), required=True)
    parser.add_argument("--gate-count", type=int, choices=(36, 72, 144), required=True)
    parser.add_argument("--maps", type=int, required=True)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    args = parser.parse_args()

    before = resource.getrusage(resource.RUSAGE_SELF)
    result = run(args.method, args.gate_count, args.maps)
    after = resource.getrusage(resource.RUSAGE_SELF)
    payload = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": args.phase,
        "repetition": args.repetition,
        "method": args.method,
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "runner_sha256": sha256(Path(__file__)),
        "pid": os.getpid(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cpu_user_seconds": after.ru_utime - before.ru_utime,
        "cpu_system_seconds": after.ru_stime - before.ru_stime,
        "peak_rss_kib": after.ru_maxrss,
        **result,
    }
    out_dir = HERE / "runs" / args.phase
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"g{args.gate_count:03d}_r{args.repetition:02d}_{args.method}.json"
    if out.exists():
        raise RuntimeError(f"refusing to overwrite {out}")
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
