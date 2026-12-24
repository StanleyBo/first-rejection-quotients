#!/usr/bin/env python3
"""First-rejection transport and matched direct-policy benchmark runner."""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "unified_fourrooms"
sys.path.insert(0, str(BASE))
import run_factorial as uf  # noqa: E402


def protocol_path() -> Path:
    frozen = HERE / "PROTOCOL.json"
    return frozen if frozen.exists() else HERE / "PROTOCOL.draft.json"


def load_protocol() -> dict[str, Any]:
    return json.loads(protocol_path().read_text())


def load_base() -> dict[str, Any]:
    return json.loads((BASE / "PROTOCOL.json").read_text())


def normalized_utility(success: int, planner_calls: int, lam: float, horizon: int) -> float:
    net = float(success) - lam * float(planner_calls - 1)
    value = (net + lam * horizon) / (1.0 + lam * horizon)
    if not (-1e-12 <= value <= 1.0 + 1e-12):
        raise RuntimeError(f"utility outside [0,1]: {value}")
    return min(1.0, max(0.0, value))


def make_gate_specs(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = protocol["library"]["gate_generator"]
    specs: list[dict[str, Any]] = []
    for t in cfg["age_thresholds"]:
        specs.append({"id": f"age_t{int(t):02d}", "kind": "age", "age": int(t)})
    for r in cfg["radius_thresholds"]:
        specs.append({"id": f"radius_r{int(r):02d}", "kind": "radius", "radius": int(r)})
    for e in cfg["gap_epsilons"]:
        specs.append({"id": f"gap_e{int(round(100*float(e))):03d}", "kind": "gap", "epsilon": float(e)})
    specs.append({"id": "no_ascent", "kind": "no_ascent"})
    for r in cfg["radius_or_no_ascent"]:
        specs.append({"id": f"radius_r{int(r):02d}_or_noasc", "kind": "radius_or_no_ascent", "radius": int(r)})
    for t in cfg["age_or_no_ascent"]:
        specs.append({"id": f"age_t{int(t):02d}_or_noasc", "kind": "age_or_no_ascent", "age": int(t)})
    for t in cfg["age_or_radius_age"]:
        for r in cfg["age_or_radius_radius"]:
            specs.append({"id": f"age_t{int(t):02d}_or_radius_r{int(r):02d}", "kind": "age_or_radius", "age": int(t), "radius": int(r)})
    for t in cfg["age_and_radius_age"]:
        for r in cfg["age_and_radius_radius"]:
            specs.append({"id": f"age_t{int(t):02d}_and_radius_r{int(r):02d}", "kind": "age_and_radius", "age": int(t), "radius": int(r)})
    for t in cfg["age_or_gap_age"]:
        for e in cfg["age_or_gap_epsilon"]:
            specs.append({"id": f"age_t{int(t):02d}_or_gap_e{int(round(100*float(e))):03d}", "kind": "age_or_gap", "age": int(t), "epsilon": float(e)})
    for r in cfg["radius_or_gap_radius"]:
        for e in cfg["radius_or_gap_epsilon"]:
            specs.append({"id": f"radius_r{int(r):02d}_or_gap_e{int(round(100*float(e))):03d}", "kind": "radius_or_gap", "radius": int(r), "epsilon": float(e)})
    for t in cfg["age_and_no_ascent"]:
        specs.append({"id": f"age_t{int(t):02d}_and_noasc", "kind": "age_and_no_ascent", "age": int(t)})
    ids = [s["id"] for s in specs]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate gate identifiers")
    expected = int(protocol["library"]["expected_gate_count"])
    if len(specs) != expected:
        raise RuntimeError(f"gate count {len(specs)} != {expected}")
    return specs


def policy_ids(protocol: dict[str, Any]) -> list[str]:
    return [f"{g['id']}|{b}" for g in make_gate_specs(protocol) for b in protocol["library"]["fallbacks"]]


def gate_fires(spec: dict[str, Any], logical_t: int, obs: dict[str, Any], frozen: dict[tuple[int, int], float], center: tuple[int, int]) -> bool:
    raw_action, gap, supported = uf.best_action(obs, frozen)
    if raw_action is None:
        return True
    distance = max(abs(obs["agent"][0] - center[0]), abs(obs["agent"][1] - center[1]))
    no_ascent = not uf.has_ascent(obs, frozen)
    gap_bad = not (supported and gap > 2.0 * float(spec.get("epsilon", 0.0)))
    age = logical_t >= int(spec.get("age", 10**9))
    radius = distance > int(spec.get("radius", 10**9))
    kind = spec["kind"]
    if kind == "age": return age
    if kind == "radius": return radius
    if kind == "gap": return gap_bad
    if kind == "no_ascent": return no_ascent
    if kind == "radius_or_no_ascent": return radius or no_ascent
    if kind == "age_or_no_ascent": return age or no_ascent
    if kind == "age_or_radius": return age or radius
    if kind == "age_and_radius": return age and radius
    if kind == "age_or_gap": return age or gap_bad
    if kind == "radius_or_gap": return radius or gap_bad
    if kind == "age_and_no_ascent": return age and no_ascent
    raise ValueError(kind)


def make_env(base: dict[str, Any], seed: int):
    env_cfg = base["environment"]
    proto = uf.Protocol(
        env_id=env_cfg["id"], max_steps=int(env_cfg["horizon"]),
        patch_half=int(env_cfg["message_patch_half_width"]),
        conf_radius=int(env_cfg["confidence_radius"]),
        delta_start=10**9, t_refresh=10**9,
    )
    return uf.make_env(proto, seed)


def precheck(seed: int, base: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    env = make_env(base, seed)
    try:
        initial = uf.extract_world(env)
        env_cfg = base["environment"]
        constructs = {}
        for severity in ("low", "medium", "high"):
            construct = uf.make_construct(initial, severity, base["severity_schedule"][severity], int(env_cfg["message_patch_half_width"]), seed)
            if construct is None:
                return None
            constructs[severity] = construct
        return constructs
    finally:
        env.close()


def apply_failure(env, failure: str, construct: dict[str, Any]) -> None:
    if failure in ("content", "joint"):
        uf.add_wall(env, tuple(construct["block"]))
    if failure in ("support", "joint"):
        uf.set_agent(env, tuple(construct["displaced"]))


def step_and_check(env, action: str) -> tuple[bool, bool]:
    _obs, _reward, terminated, truncated, info = uf.execute_cardinal(env, action)
    world = uf.extract_world(env)
    success = tuple(world["agent"]) == tuple(world["goal"]) or bool(info.get("success", False))
    return bool(success), bool(terminated or truncated)


def simulate_fallback(snapshot, fallback: str, logical_t: int, horizon: int,
                      failure: str, construct: dict[str, Any]) -> dict[str, Any]:
    env = copy.deepcopy(snapshot)
    trigger_t = logical_t
    actions: list[str] = []
    planner_calls = 1
    success = 0
    transitions = 0
    try:
        while logical_t < horizon:
            if (trigger_t < int(construct["event_time"])
                    and logical_t == int(construct["event_time"])
                    and failure != "none"):
                apply_failure(env, failure, construct)
            obs = uf.make_obs(uf.extract_world(env))
            action, calls = uf.fallback_action(fallback, obs)
            planner_calls += int(calls)
            actions.append(action)
            done_success, done = step_and_check(env, action)
            logical_t += 1
            transitions += 1
            if done_success:
                success = 1
                break
            if done:
                break
    finally:
        env.close()
    return {"success": success, "planner_calls": planner_calls, "transitions": transitions, "actions": actions}


def run_frtc_context(seed: int, failure: str, severity: str, construct: dict[str, Any], protocol: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    specs = make_gate_specs(protocol)
    fallbacks = list(protocol["library"]["fallbacks"])
    env = make_env(base, seed)
    env_cfg = base["environment"]
    horizon = int(env_cfg["horizon"])
    lam = float(protocol["utility"]["lambda_per_extra_planner_call"])
    initial = uf.extract_world(env)
    center = tuple(initial["agent"])
    frozen = uf.bfs_values(initial)
    first: dict[str, int | None] = {s["id"]: None for s in specs}
    snapshots: dict[int, Any] = {}
    raw_actions: list[str] = []
    logical_t = 0
    raw_success = 0
    transitions = 0
    try:
        while logical_t < horizon:
            if logical_t == int(construct["event_time"]) and failure != "none":
                apply_failure(env, failure, construct)
            obs = uf.make_obs(uf.extract_world(env))
            newly = []
            for spec in specs:
                if first[spec["id"]] is None and gate_fires(spec, logical_t, obs, frozen, center):
                    first[spec["id"]] = logical_t
                    newly.append(spec["id"])
            if newly and logical_t not in snapshots:
                snapshots[logical_t] = copy.deepcopy(env)
            raw_action, _gap, _supported = uf.best_action(obs, frozen)
            action = raw_action or uf.I0_greedy_local(obs)
            raw_actions.append(action)
            done_success, done = step_and_check(env, action)
            logical_t += 1
            transitions += 1
            if done_success:
                raw_success = 1
                break
            if done:
                break
    finally:
        env.close()

    continuations: dict[tuple[int, str], dict[str, Any]] = {}
    for trigger_t in sorted(set(t for t in first.values() if t is not None)):
        for fallback in fallbacks:
            out = simulate_fallback(snapshots[int(trigger_t)], fallback, int(trigger_t), horizon,
                                    failure, construct)
            continuations[(int(trigger_t), fallback)] = out
            transitions += int(out["transitions"])
    for snap in snapshots.values():
        snap.close()

    values: dict[str, dict[str, Any]] = {}
    for spec in specs:
        trigger_t = first[spec["id"]]
        for fallback in fallbacks:
            policy = f"{spec['id']}|{fallback}"
            if trigger_t is None:
                success, planner_calls, actions = raw_success, 1, list(raw_actions)
            else:
                out = continuations[(int(trigger_t), fallback)]
                success, planner_calls = int(out["success"]), int(out["planner_calls"])
                actions = raw_actions[:int(trigger_t)] + list(out["actions"])
            token_reject = -1 if trigger_t is None else int(trigger_t)
            token = f"{failure}:{severity}:{token_reject}:{','.join(actions)}"
            values[policy] = {
                "utility": normalized_utility(success, planner_calls, lam, horizon),
                "success": success, "planner_calls": planner_calls,
                "first_reject": -1 if trigger_t is None else int(trigger_t),
                "trace_token": hashlib.sha256(token.encode()).hexdigest()[:20],
            }
    return {"values": values, "transition_cost": transitions, "raw_success": raw_success, "raw_actions": raw_actions}


def run_frtc_seed(job: tuple[int, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    seed, protocol, base = job
    constructs = precheck(seed, base)
    if constructs is None:
        return {"seed": seed, "valid": 0, "transition_cost": 0, "rows": []}
    accum: dict[str, list[dict[str, Any]]] = {p: [] for p in policy_ids(protocol)}
    total_cost = 0
    for failure in protocol["target_distribution"]["failure"]:
        for severity in protocol["target_distribution"]["severity"]:
            result = run_frtc_context(seed, failure, severity, constructs[severity], protocol, base)
            total_cost += int(result["transition_cost"])
            for policy, value in result["values"].items():
                accum[policy].append(value)
    rows = []
    for policy, values in accum.items():
        gate, fallback = policy.rsplit("|", 1)
        signature = hashlib.sha256("|".join(v["trace_token"] for v in values).encode()).hexdigest()
        triggered = [v["first_reject"] >= 0 for v in values]
        reject_times = [v["first_reject"] for v in values if v["first_reject"] >= 0]
        rows.append({
            "seed": seed, "gate": gate, "fallback": fallback, "policy": policy,
            "normalized_utility": float(np.mean([v["utility"] for v in values])),
            "success": float(np.mean([v["success"] for v in values])),
            "planner_calls": float(np.mean([v["planner_calls"] for v in values])),
            "trigger_rate": float(np.mean(triggered)),
            "mean_first_reject": float(np.mean(reject_times)) if reject_times else -1.0,
            "behavior_token": signature,
        })
    return {"seed": seed, "valid": 1, "transition_cost": total_cost, "rows": rows}


def run_direct_context(seed: int, failure: str, severity: str, construct: dict[str, Any], gate_spec: dict[str, Any] | None, fallback: str, protocol: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    env = make_env(base, seed)
    horizon = int(base["environment"]["horizon"])
    lam = float(protocol["utility"]["lambda_per_extra_planner_call"])
    initial = uf.extract_world(env)
    center = tuple(initial["agent"])
    frozen = uf.bfs_values(initial)
    latched = False
    logical_t = 0
    success = 0
    planner_calls = 1
    actions: list[str] = []
    first_reject = -1
    try:
        while logical_t < horizon:
            if logical_t == int(construct["event_time"]) and failure != "none":
                apply_failure(env, failure, construct)
            obs = uf.make_obs(uf.extract_world(env))
            raw_action, _gap, _supported = uf.best_action(obs, frozen)
            if gate_spec is None:
                fired = raw_action is None
            else:
                latched = latched or gate_fires(gate_spec, logical_t, obs, frozen, center)
                fired = latched
            if fired:
                action, calls = uf.fallback_action(fallback, obs)
                planner_calls += int(calls)
                if first_reject < 0:
                    first_reject = logical_t
            else:
                action = raw_action or uf.I0_greedy_local(obs)
            actions.append(action)
            done_success, done = step_and_check(env, action)
            logical_t += 1
            if done_success:
                success = 1
                break
            if done:
                break
    finally:
        env.close()
    token = f"{failure}:{severity}:{first_reject}:{','.join(actions)}"
    return {
        "utility": normalized_utility(success, planner_calls, lam, horizon),
        "success": success, "planner_calls": planner_calls,
        "first_reject": first_reject, "actions": actions,
        "transition_cost": logical_t,
        "trace_token": hashlib.sha256(token.encode()).hexdigest()[:20],
    }


def parse_policy(policy: str, protocol: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    if policy == protocol["library"]["baseline"]:
        return None, "local"
    gate, fallback = policy.rsplit("|", 1)
    specs = {s["id"]: s for s in make_gate_specs(protocol)}
    return specs[gate], fallback


def run_direct_seed_policy(job: tuple[int, str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    seed, policy, protocol, base = job
    constructs = precheck(seed, base)
    if constructs is None:
        return {"seed": seed, "policy": policy, "valid": 0, "transition_cost": 0}
    gate_spec, fallback = parse_policy(policy, protocol)
    values = []
    total_cost = 0
    tokens = []
    successes = []
    planner_calls = []
    reject_times = []
    for failure in protocol["target_distribution"]["failure"]:
        for severity in protocol["target_distribution"]["severity"]:
            out = run_direct_context(seed, failure, severity, constructs[severity], gate_spec, fallback, protocol, base)
            values.append(out["utility"]); successes.append(out["success"]); planner_calls.append(out["planner_calls"])
            reject_times.append(out["first_reject"]); tokens.append(out["trace_token"]); total_cost += int(out["transition_cost"])
    gate = "always_accept" if gate_spec is None else gate_spec["id"]
    return {
        "seed": seed, "gate": gate, "fallback": fallback, "policy": policy, "valid": 1,
        "normalized_utility": float(np.mean(values)), "success": float(np.mean(successes)),
        "planner_calls": float(np.mean(planner_calls)),
        "trigger_rate": float(np.mean([t >= 0 for t in reject_times])),
        "mean_first_reject": float(np.mean([t for t in reject_times if t >= 0])) if any(t >= 0 for t in reject_times) else -1.0,
        "behavior_token": hashlib.sha256("|".join(tokens).encode()).hexdigest(),
        "transition_cost": total_cost,
    }


def write_gzip_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("cannot write empty CSV")
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def write_audit(out: Path, payload: dict[str, Any]) -> None:
    payload = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": protocol_path().name,
        "protocol_sha256": hashlib.sha256(protocol_path().read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        **payload,
    }
    (out / "RUN_AUDIT.json").write_text(json.dumps(payload, indent=2) + "\n")


def run_frtc_block(name: str, seed_start: int, n: int, workers: int, smoke: bool = False) -> Path:
    protocol, base = load_protocol(), load_base()
    out = HERE / ("smoke_frtc" if smoke else f"selection_{name}_frtc")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(seed_start + i, protocol, base) for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_frtc_seed, jobs, chunksize=1))
    rows = [row for result in results for row in result["rows"]]
    write_gzip_csv(out / "values.csv.gz", rows)
    write_audit(out, {
        "method": "frtc", "block": name, "seed_start": seed_start,
        "n_requested_maps": n, "n_valid_maps": sum(r["valid"] for r in results),
        "n_rows": len(rows), "environment_transition_budget": sum(r["transition_cost"] for r in results),
        "invalid_seeds": [r["seed"] for r in results if not r["valid"]],
    })
    return out


def run_direct_smoke(seed_start: int, n: int, workers: int) -> Path:
    protocol, base = load_protocol(), load_base()
    out = HERE / "smoke_direct"; out.mkdir(parents=True, exist_ok=True)
    policies = policy_ids(protocol)
    jobs = [(seed_start + i, p, protocol, base) for i in range(n) for p in policies]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_direct_seed_policy, jobs, chunksize=4))
    valid = [r for r in rows if r["valid"]]
    write_gzip_csv(out / "values.csv.gz", valid)
    write_audit(out, {"method": "direct_smoke", "seed_start": seed_start, "n_requested_maps": n,
                      "n_rows": len(valid), "environment_transition_budget": sum(r["transition_cost"] for r in valid)})
    return out


def find_rep(protocol: dict[str, Any], name: str) -> dict[str, Any]:
    return next(x for x in protocol["selection_repetitions"] if x["name"] == name)


def run_direct_matched(name: str, workers: int, batch_maps: int) -> Path:
    protocol, base = load_protocol(), load_base()
    rep = find_rep(protocol, name)
    frtc_dir = HERE / f"selection_{name}_frtc"
    target = int(json.loads((frtc_dir / "RUN_AUDIT.json").read_text())["environment_transition_budget"])
    out = HERE / f"selection_{name}_direct"; out.mkdir(parents=True, exist_ok=True)
    policies = policy_ids(protocol)
    seed_start = int(rep["seed_start"])
    used_rows: list[dict[str, Any]] = []
    used_cost = 0
    next_index = 0
    executed_overshoot_maps = 0
    stop = False
    while not stop:
        seeds = [seed_start + next_index + i for i in range(batch_maps)]
        jobs = [(seed, p, protocol, base) for seed in seeds for p in policies]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batch = list(pool.map(run_direct_seed_policy, jobs, chunksize=4))
        by_seed: dict[int, list[dict[str, Any]]] = {s: [] for s in seeds}
        for row in batch: by_seed[int(row["seed"])].append(row)
        for position, seed in enumerate(seeds):
            seed_rows = by_seed[seed]
            seed_cost = sum(int(r["transition_cost"]) for r in seed_rows)
            if used_cost + seed_cost > target:
                executed_overshoot_maps = len(seeds) - position
                stop = True
                break
            valid_rows = [r for r in seed_rows if r["valid"]]
            if valid_rows and len(valid_rows) != len(policies):
                raise RuntimeError("policy-dependent validity")
            used_rows.extend(valid_rows); used_cost += seed_cost; next_index += 1
        if used_cost == target:
            stop = True
        if next_index > int(rep["frtc_requested_maps"]) * 3:
            raise RuntimeError("direct matched runner exceeded safety map limit")
    write_gzip_csv(out / "values.csv.gz", used_rows)
    write_audit(out, {
        "method": "direct_uniform_full_policy", "block": name, "seed_start": seed_start,
        "target_frtc_transition_budget": target, "used_transition_budget": used_cost,
        "unused_transition_budget": target - used_cost,
        "n_complete_requested_map_rounds": next_index,
        "n_valid_maps": len(set(int(r["seed"]) for r in used_rows)),
        "n_rows": len(used_rows), "executed_but_excluded_overshoot_maps": executed_overshoot_maps,
    })
    return out


def load_decisions() -> dict[str, Any]:
    return json.loads((HERE / "SELECTION_DECISIONS.json").read_text())


def run_policy_block(stage: str, workers: int) -> Path:
    protocol, base = load_protocol(), load_base()
    if stage == "certification":
        cfg = protocol["certification"]
        decisions = load_decisions()
        policies = sorted(set(decisions["primary"]["frtc_top3"] + decisions["primary"]["direct_top3"] + [protocol["library"]["baseline"]]))
        out = HERE / "certification"
    elif stage == "sealed_audit":
        cfg = protocol["sealed_audit"]
        policies = policy_ids(protocol) + [protocol["library"]["baseline"]]
        out = HERE / "sealed_audit"
    else:
        raise ValueError(stage)
    out.mkdir(parents=True, exist_ok=True)
    seed_start, n = int(cfg["seed_start"]), int(cfg["n_requested_maps"])
    jobs = [(seed_start + i, p, protocol, base) for i in range(n) for p in policies]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_direct_seed_policy, jobs, chunksize=4))
    valid = [r for r in rows if r["valid"]]
    write_gzip_csv(out / "values.csv.gz", valid)
    write_audit(out, {
        "method": "direct_sustained_rollout", "stage": stage, "seed_start": seed_start,
        "n_requested_maps": n, "n_policies": len(policies), "policies": policies,
        "n_valid_maps": len(set(int(r["seed"]) for r in valid)), "n_rows": len(valid),
        "environment_transition_budget": sum(int(r["transition_cost"]) for r in valid),
    })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("smoke-frtc", "smoke-direct", "selection-frtc", "selection-direct", "certification", "sealed-audit"))
    parser.add_argument("--rep", choices=("primary", "validation_a", "validation_b"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--batch-maps", type=int, default=3)
    args = parser.parse_args()
    protocol = load_protocol()
    if args.stage == "smoke-frtc":
        cfg = protocol["smoke"]; out = run_frtc_block("smoke", int(cfg["seed_start"]), int(cfg["n_requested_maps"]), args.workers, smoke=True)
    elif args.stage == "smoke-direct":
        cfg = protocol["smoke"]; out = run_direct_smoke(int(cfg["seed_start"]), int(cfg["n_requested_maps"]), args.workers)
    elif args.stage == "selection-frtc":
        if not args.rep: parser.error("--rep required")
        cfg = find_rep(protocol, args.rep); out = run_frtc_block(args.rep, int(cfg["seed_start"]), int(cfg["frtc_requested_maps"]), args.workers)
    elif args.stage == "selection-direct":
        if not args.rep: parser.error("--rep required")
        out = run_direct_matched(args.rep, args.workers, args.batch_maps)
    elif args.stage == "certification": out = run_policy_block("certification", args.workers)
    else: out = run_policy_block("sealed_audit", args.workers)
    print(json.dumps({"output": str(out)}, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
