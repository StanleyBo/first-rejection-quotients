#!/usr/bin/env python3
"""Controlled single-process engineering benchmark for FRTC evaluators."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "frtc_large_library"
sys.path.insert(0, str(PARENT))
import run_frtc as frtc  # noqa: E402
import replay_structural_baselines as structural  # noqa: E402

PROTOCOL = HERE / "PROTOCOL.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_seeds() -> list[int]:
    cfg = json.loads(PROTOCOL.read_text())
    base = frtc.load_base(); seed = int(cfg["seed_start"]); seeds = []
    while len(seeds) < int(cfg["n_construct_valid_maps"]):
        if frtc.precheck(seed, base) is not None: seeds.append(seed)
        seed += 1
    return seeds


def shared_context(seed: int, failure: str, severity: str, construct: dict[str, Any],
                   protocol: dict[str, Any], base: dict[str, Any]) -> dict[str, int]:
    specs = frtc.make_gate_specs(protocol); fallbacks = list(protocol["library"]["fallbacks"])
    env = frtc.make_env(base, seed); horizon = int(base["environment"]["horizon"])
    initial = frtc.uf.extract_world(env); center = tuple(initial["agent"])
    frozen = frtc.uf.bfs_values(initial)
    first: dict[str, int | None] = {spec["id"]: None for spec in specs}
    snapshots: dict[int, Any] = {}; raw_length = 0
    try:
        while raw_length < horizon:
            if raw_length == int(construct["event_time"]) and failure != "none":
                frtc.apply_failure(env, failure, construct)
            obs = frtc.uf.make_obs(frtc.uf.extract_world(env)); newly = False
            for spec in specs:
                if first[spec["id"]] is None and frtc.gate_fires(spec, raw_length, obs, frozen, center):
                    first[spec["id"]] = raw_length; newly = True
            if newly and raw_length not in snapshots: snapshots[raw_length] = copy.deepcopy(env)
            raw_action, _gap, _supported = frtc.uf.best_action(obs, frozen)
            action = raw_action or frtc.uf.I0_greedy_local(obs)
            _success, done = frtc.step_and_check(env, action); raw_length += 1
            if done: break
    finally:
        env.close()
    transitions = raw_length; continuation_calls = 0
    try:
        for spec in specs:
            trigger = first[spec["id"]]
            if trigger is None: continue
            for fallback in fallbacks:
                out = frtc.simulate_fallback(snapshots[int(trigger)], fallback, int(trigger),
                                             horizon, failure, construct)
                transitions += int(out["transitions"]); continuation_calls += 1
    finally:
        for snapshot in snapshots.values(): snapshot.close()
    return {"transitions": transitions, "raw_calls": 1,
            "continuation_calls": continuation_calls, "snapshot_count": len(snapshots)}


def run_shared(seeds: list[int]) -> dict[str, int]:
    protocol, base = frtc.load_protocol(), frtc.load_base()
    totals = {"transitions": 0, "raw_calls": 0, "continuation_calls": 0, "snapshot_count": 0}
    for seed in seeds:
        constructs = frtc.precheck(seed, base)
        if constructs is None: raise RuntimeError("locked seed unexpectedly invalid")
        for failure in protocol["target_distribution"]["failure"]:
            for severity in protocol["target_distribution"]["severity"]:
                out = shared_context(seed, failure, severity, constructs[severity], protocol, base)
                for key in totals: totals[key] += int(out[key])
    return totals


def run_frtc(seeds: list[int]) -> dict[str, int]:
    protocol, base = frtc.load_protocol(), frtc.load_base()
    totals = {"transitions": 0, "raw_calls": 0, "continuation_calls": 0, "snapshot_count": 0}
    for seed in seeds:
        out = structural.structural_seed((seed, protocol, base))
        totals["transitions"] += int(out["frtc_transitions"])
        totals["raw_calls"] += int(out["frtc_raw_calls"])
        totals["continuation_calls"] += int(out["frtc_continuation_calls"])
        totals["snapshot_count"] += int(out["frtc_continuation_calls"]) // len(protocol["library"]["fallbacks"])
    return totals


def run_direct(seeds: list[int]) -> dict[str, int]:
    protocol, base = frtc.load_protocol(), frtc.load_base(); policies = frtc.policy_ids(protocol)
    transitions = calls = 0
    for seed in seeds:
        for policy in policies:
            out = frtc.run_direct_seed_policy((seed, policy, protocol, base))
            transitions += int(out["transition_cost"]); calls += 12
    return {"transitions": transitions, "raw_calls": 0, "continuation_calls": 0,
            "full_policy_calls": calls, "snapshot_count": 0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("frtc", "shared_prefix_no_dedup", "direct_full_library"), required=True)
    args = parser.parse_args(); seeds = valid_seeds()
    before = resource.getrusage(resource.RUSAGE_SELF); tracemalloc.start(); started = time.perf_counter()
    if args.method == "frtc": totals = run_frtc(seeds)
    elif args.method == "shared_prefix_no_dedup": totals = run_shared(seeds)
    else: totals = run_direct(seeds)
    wall = time.perf_counter() - started; _current, peak_heap = tracemalloc.get_traced_memory(); tracemalloc.stop()
    after = resource.getrusage(resource.RUSAGE_SELF)
    payload = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": args.method, "seeds": seeds, "protocol_sha256": sha256(PROTOCOL),
        "runner_sha256": sha256(Path(__file__)), **totals, "wall_seconds": wall,
        "cpu_user_seconds": after.ru_utime - before.ru_utime,
        "cpu_system_seconds": after.ru_stime - before.ru_stime,
        "peak_python_heap_bytes": peak_heap, "peak_rss_kib": after.ru_maxrss,
    }
    out = HERE / f"METRICS_{args.method.upper()}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n"); print(json.dumps(payload, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
