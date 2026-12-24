#!/usr/bin/env python3
"""Prospective Stage-A / Stage-B benchmark for joint gate-fallback selection."""
from __future__ import annotations

import argparse
import csv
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


def load_protocol() -> dict[str, Any]:
    return json.loads((HERE / "PROTOCOL.json").read_text())


def load_base_protocol() -> dict[str, Any]:
    return json.loads((BASE / "PROTOCOL.json").read_text())


def stable_rank(seed: int, *parts: object) -> int:
    text = "::".join(map(str, (seed, *parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def normalized_utility(success: int, planner_calls: int, lam: float, horizon: int) -> tuple[float, float]:
    net = float(success) - lam * float(planner_calls - 1)
    value = (net + lam * horizon) / (1.0 + lam * horizon)
    if not (-1e-12 <= value <= 1.0 + 1e-12):
        raise RuntimeError(f"normalized utility out of range: {value}")
    return net, min(1.0, max(0.0, value))


def gate_fires(gate: str, logical_t: int, obs: dict[str, Any], frozen: dict[tuple[int, int], float], center: tuple[int, int], base: dict[str, Any]) -> bool:
    raw_action, gap, supported = uf.best_action(obs, frozen)
    params = base["environment"]["gate_parameters"]
    distance = max(abs(obs["agent"][0] - center[0]), abs(obs["agent"][1] - center[1]))
    if gate == "age":
        return logical_t >= int(params["age_threshold"])
    if gate == "radius":
        return distance > int(params["radius_threshold"])
    if gate == "no_ascent":
        return not uf.has_ascent(obs, frozen)
    if gate == "action_gap":
        eps = float(params["action_gap_epsilon"])
        return not (raw_action is not None and supported and gap > 2.0 * eps)
    raise ValueError(gate)


def make_stage_a_manifest(protocol: dict[str, Any]) -> dict[str, Any]:
    cfg = protocol["stage_a"]
    contexts = [(f, s) for f in protocol["target_distribution"]["failure"] for s in protocol["target_distribution"]["severity"]]
    arms = list(cfg["action_arms"])
    n = int(cfg["n_unique_seed_units"])
    if n % len(contexts) or (n // len(contexts)) % len(arms):
        raise ValueError("Stage-A size must be divisible by contexts and action arms")
    per_context = n // len(contexts)
    per_arm = per_context // len(arms)
    rows: list[dict[str, Any]] = []
    start = int(cfg["seed_start"])
    for context_index, (failure, severity) in enumerate(contexts):
        seeds = list(range(start + context_index * per_context, start + (context_index + 1) * per_context))
        seeds.sort(key=lambda x: stable_rank(2026072001, "stage-a-arm", failure, severity, x))
        for rank, seed in enumerate(seeds):
            rows.append({
                "seed": seed,
                "failure": failure,
                "severity": severity,
                "assigned_arm": arms[rank // per_arm],
                "propensity": 1.0 / len(arms),
            })
    rows.sort(key=lambda r: r["seed"])
    manifest = {
        "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.json").read_bytes()).hexdigest(),
        "n": len(rows),
        "counts": {arm: sum(r["assigned_arm"] == arm for r in rows) for arm in arms},
        "rows": rows,
    }
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    return manifest


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_stage_a_unit(job: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    item, protocol, base = job
    seed = int(item["seed"])
    failure, severity, assigned_arm = item["failure"], item["severity"], item["assigned_arm"]
    env_cfg = base["environment"]
    proto = uf.Protocol(
        env_id=env_cfg["id"], max_steps=int(env_cfg["horizon"]),
        patch_half=int(env_cfg["message_patch_half_width"]),
        conf_radius=int(env_cfg["confidence_radius"]),
        delta_start=10**9, t_refresh=10**9,
    )
    env = uf.make_env(proto, seed)
    initial = uf.extract_world(env)
    construct = uf.make_construct(
        initial, severity, base["severity_schedule"][severity],
        int(env_cfg["message_patch_half_width"]), seed,
    )
    if construct is None:
        env.close()
        return {"valid": 0, **item}

    center = tuple(initial["agent"])
    frozen = uf.bfs_values(initial)
    logical_t = 0
    success = 0
    planner_calls = 1
    intervention_action = ""
    gates = list(protocol["library"]["gates"])
    gate_values = {g: 0 for g in gates}
    event_obs: dict[str, Any] | None = None
    try:
        while logical_t < int(env_cfg["horizon"]):
            if logical_t == int(construct["event_time"]):
                if failure in ("content", "joint"):
                    uf.add_wall(env, tuple(construct["block"]))
                if failure in ("support", "joint"):
                    uf.set_agent(env, tuple(construct["displaced"]))
                event_obs = uf.make_obs(uf.extract_world(env))
                for gate in gates:
                    gate_values[gate] = int(gate_fires(gate, logical_t, event_obs, frozen, center, base))
                raw_action, _gap, _supported = uf.best_action(event_obs, frozen)
                if assigned_arm == "raw":
                    action, extra_calls = (raw_action or "Stay"), 0
                else:
                    action, extra_calls = uf.fallback_action(assigned_arm, event_obs)
                intervention_action = action
                planner_calls += extra_calls
            else:
                obs = uf.make_obs(uf.extract_world(env))
                raw_action, _gap, _supported = uf.best_action(obs, frozen)
                action = raw_action or "Stay"

            _obs, _reward, terminated, truncated, info = uf.execute_cardinal(env, action)
            logical_t += 1
            world = uf.extract_world(env)
            if tuple(world["agent"]) == tuple(world["goal"]) or bool(info.get("success", False)):
                success = 1
                break
            if terminated or truncated:
                break
    finally:
        env.close()

    lam = float(protocol["utility"]["primary_lambda_per_extra_planner_call"])
    net, utility = normalized_utility(success, planner_calls, lam, int(env_cfg["horizon"]))
    assert event_obs is not None
    return {
        "valid": 1, **item, "event_time": int(construct["event_time"]),
        "assigned_action": intervention_action, "success": success,
        "steps": logical_t, "planner_calls": planner_calls,
        "net_utility": net, "normalized_utility": utility,
        "distance_from_center": max(abs(event_obs["agent"][0] - center[0]), abs(event_obs["agent"][1] - center[1])),
        **{f"gate_{g}": gate_values[g] for g in gates},
    }


def run_stage_a(protocol: dict[str, Any], workers: int, smoke: bool = False) -> Path:
    manifest = make_stage_a_manifest(protocol)
    if smoke:
        manifest["rows"] = manifest["rows"][:96]
    out = HERE / ("smoke_stage_a" if smoke else "stage_a")
    out.mkdir(parents=True, exist_ok=True)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    base = load_base_protocol()
    jobs = [(row, protocol, base) for row in manifest["rows"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_stage_a_unit, jobs, chunksize=16))
    rows.sort(key=lambda r: int(r["seed"]))
    write_csv(out / "episodes.csv", rows)
    audit = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "n_requested": len(rows), "n_valid": sum(int(r["valid"]) for r in rows),
        "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.json").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / "RUN_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    return out


def stage_b_cells(protocol: dict[str, Any]) -> list[uf.Cell]:
    cells = [uf.Cell(f, s, g, b)
             for f in protocol["target_distribution"]["failure"]
             for s in protocol["target_distribution"]["severity"]
             for g in protocol["library"]["gates"]
             for b in protocol["library"]["fallbacks"]]
    controls = [tuple(protocol["library"]["baseline"]), *map(tuple, protocol["library"]["fixed_fallback_controls"])]
    cells += [uf.Cell(f, s, g, b)
              for f in protocol["target_distribution"]["failure"]
              for s in protocol["target_distribution"]["severity"]
              for g, b in controls]
    return cells


def run_stage_b(protocol: dict[str, Any], split: str, workers: int, smoke: bool = False) -> Path:
    cfg = protocol[split]
    n = 4 if smoke else int(cfg["n_requested_maps"])
    start = 20490001 if smoke else int(cfg["seed_start"])
    base = load_base_protocol()
    cells = stage_b_cells(protocol)
    jobs = [(cell, start + i, base) for i in range(n) for cell in cells]
    out = HERE / ("smoke_stage_b" if smoke else split)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(uf.run_episode, jobs, chunksize=32))
    rows.sort(key=lambda r: (r["failure"], r["severity"], r["gate"], r["fallback"], int(r["seed"])))
    write_csv(out / "episodes.csv", rows)
    audit = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "seed_start": start, "n_requested_maps": n, "n_policy_context_cells": len(cells),
        "n_rows": len(rows), "n_valid_rows": sum(int(r["valid"]) for r in rows),
        "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.json").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "base_runner_sha256": hashlib.sha256((BASE / "run_factorial.py").read_bytes()).hexdigest(),
    }
    (out / "RUN_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke-a", "smoke-b", "stage-a", "stage-b-cert", "stage-b-audit"), required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    protocol = load_protocol()
    if args.stage == "smoke-a":
        out = run_stage_a(protocol, args.workers, smoke=True)
    elif args.stage == "smoke-b":
        out = run_stage_b(protocol, "stage_b_certification", args.workers, smoke=True)
    elif args.stage == "stage-a":
        out = run_stage_a(protocol, args.workers)
    elif args.stage == "stage-b-cert":
        out = run_stage_b(protocol, "stage_b_certification", args.workers)
    else:
        out = run_stage_b(protocol, "stage_b_sealed_audit", args.workers)
    print(json.dumps({"output": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
