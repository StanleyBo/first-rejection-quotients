#!/usr/bin/env python3
"""Stochastic Racetrack validation of first-rejection trajectory quotients."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
RAMP_ROOT = HERE / "vendor"
sys.path.insert(0, str(RAMP_ROOT))
from ramp.racetrack import ACTIONS, Racetrack, State, generate_racetrack  # noqa: E402
from ramp.rtdp import RTDPOutput, bounded_rtdp, q_value  # noqa: E402

PROTOCOL = HERE / "PROTOCOL.json"


def seed_of(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol() -> dict[str, Any]:
    return json.loads(PROTOCOL.read_text())


def make_track(seed: int) -> Racetrack:
    return generate_racetrack(random.Random(seed_of(seed, "track")), difficulty="ood2")


def stale_track(track: Racetrack, offset: float) -> Racetrack:
    return Racetrack(track.width, track.height, set(track.driveable), list(track.centerline),
                     track.vmax, max(0.0, track.p_fail + offset))


def gate_specs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    g = cfg["library"]["gate_generator"]
    specs: list[dict[str, Any]] = []
    specs.extend({"id": f"time_t{t:02d}", "kind": "time", "time": t} for t in g["time"])
    specs.extend({"id": f"gap_e{int(100*e):03d}", "kind": "gap", "gap": e} for e in g["gap"])
    specs.extend({"id": f"risk_r{int(100*r):02d}", "kind": "risk", "risk": r} for r in g["risk"])
    specs.append({"id": "missing", "kind": "missing"})
    specs.extend({"id": f"time_t{t:02d}_or_missing", "kind": "time_or_missing", "time": t}
                 for t in g["time_or_missing"])
    specs.extend({"id": f"time_t{t:02d}_or_risk_r{int(100*r):02d}", "kind": "time_or_risk",
                  "time": t, "risk": r} for t, r in g["time_or_risk"])
    specs.extend({"id": f"gap_e{int(100*e):03d}_or_missing", "kind": "gap_or_missing", "gap": e}
                 for e in g["gap_or_missing"])
    if len(specs) != int(cfg["library"]["gate_count"]):
        raise RuntimeError(f"gate count mismatch: {len(specs)}")
    return specs


def raw_action(track: Racetrack, planner: RTDPOutput, state: State):
    return planner.policy.get(state, track.default_action(state))


def features(track: Racetrack, stale: Racetrack, planner: RTDPOutput,
             state: State, action) -> tuple[bool, float, float]:
    missing = state not in planner.policy
    scored = sorted(q_value(stale, planner.values, state, candidate) for candidate in ACTIONS)
    gap = max(0.0, scored[1] - scored[0])
    risk = sum(probability for probability, _nxt, cost in track.transitions(state, action)
               if cost > 1.0)
    return missing, gap, risk


def gate_fires(spec: dict[str, Any], t: int, missing: bool, gap: float, risk: float) -> bool:
    time_bad = t >= int(spec.get("time", 10**9))
    gap_bad = gap <= float(spec.get("gap", -1.0))
    risk_bad = risk >= float(spec.get("risk", 2.0))
    kind = spec["kind"]
    if kind == "time": return time_bad
    if kind == "gap": return gap_bad
    if kind == "risk": return risk_bad
    if kind == "missing": return missing
    if kind == "time_or_missing": return time_bad or missing
    if kind == "time_or_risk": return time_bad or risk_bad
    if kind == "gap_or_missing": return gap_bad or missing
    raise ValueError(kind)


def fallback_action(kind: str, track: Racetrack, fresh: RTDPOutput, state: State):
    if kind == "default":
        return track.default_action(state)
    if kind == "fresh":
        return fresh.policy.get(state, track.default_action(state))
    default = track.default_action(state)
    candidates = sorted(ACTIONS, key=lambda a: (abs(a[0] - default[0]) + abs(a[1] - default[1]), a))[:3]
    return min(candidates, key=lambda a: (q_value(track, {}, state, a), a))


def normalized_utility(cost: float, track: Racetrack, horizon: int) -> float:
    ceiling = 4.0 * horizon + 100.0 + 2.0 * track.width
    return min(1.0, max(0.0, 1.0 - cost / ceiling))


@dataclass
class Snapshot:
    state: State
    t: int
    cost: float
    collisions: int
    rng_state: object


def finish(track: Racetrack, state: State, cost: float) -> float:
    if not track.goal(state):
        cost += 100.0 + max(0, track.width - 1 - state[0]) * 2.0
    return cost


def continue_fallback(track: Racetrack, fresh: RTDPOutput, snapshot: Snapshot,
                      fallback: str, horizon: int) -> dict[str, Any]:
    state, t, cost, collisions = snapshot.state, snapshot.t, snapshot.cost, snapshot.collisions
    rng = random.Random(); rng.setstate(snapshot.rng_state)
    actions = []
    transitions = 0
    while t < horizon and not track.goal(state):
        action = fallback_action(fallback, track, fresh, state)
        actions.append(action)
        state, step_cost = track.sample(state, action, rng)
        cost += step_cost; collisions += int(step_cost > 1.0)
        t += 1; transitions += 1
    cost = finish(track, state, cost)
    return {"utility": normalized_utility(cost, track, horizon), "cost": cost,
            "success": int(track.goal(state)), "collisions": collisions,
            "actions": actions, "transitions": transitions}


def run_direct(track: Racetrack, stale: Racetrack, planner: RTDPOutput, fresh: RTDPOutput,
               spec: dict[str, Any], fallback: str, seed: int, horizon: int) -> dict[str, Any]:
    state = track.start; t = 0; cost = 0.0; collisions = 0; latched = False; actions = []
    rng = random.Random(seed_of(seed, "execution"))
    first = -1
    while t < horizon and not track.goal(state):
        raw = raw_action(stale, planner, state)
        if not latched:
            missing, gap, risk = features(track, stale, planner, state, raw)
            latched = gate_fires(spec, t, missing, gap, risk)
        if latched:
            if first < 0: first = t
            action = fallback_action(fallback, track, fresh, state)
        else:
            action = raw
        actions.append(action)
        state, step_cost = track.sample(state, action, rng)
        cost += step_cost; collisions += int(step_cost > 1.0); t += 1
    cost = finish(track, state, cost)
    return {"utility": normalized_utility(cost, track, horizon), "cost": cost,
            "success": int(track.goal(state)), "collisions": collisions,
            "first_reject": first, "transitions": t, "actions": actions}


def run_instance(seed: int) -> dict[str, Any]:
    cfg = protocol(); env_cfg = cfg["environment"]; horizon = int(env_cfg["horizon"])
    specs = gate_specs(cfg); fallbacks = list(cfg["library"]["fallbacks"])
    track = make_track(seed)
    stale = stale_track(track, float(env_cfg["stale_planner_p_fail_offset"]))
    effort = int(env_cfg["planner_effort"])
    planner = bounded_rtdp(stale, effort, seed_of(seed, "stale_planner"))
    fresh = bounded_rtdp(track, effort, seed_of(seed, "fresh_planner"))

    state = track.start; t = 0; cost = 0.0; collisions = 0; raw_actions = []
    rng = random.Random(seed_of(seed, "execution"))
    first: dict[str, int | None] = {spec["id"]: None for spec in specs}
    snapshots: dict[int, Snapshot] = {}
    while t < horizon and not track.goal(state):
        action = raw_action(stale, planner, state)
        missing, gap, risk = features(track, stale, planner, state, action)
        newly = [spec for spec in specs if first[spec["id"]] is None and
                 gate_fires(spec, t, missing, gap, risk)]
        if newly:
            snapshots.setdefault(t, Snapshot(state, t, cost, collisions, rng.getstate()))
            for spec in newly: first[spec["id"]] = t
        raw_actions.append(action)
        state, step_cost = track.sample(state, action, rng)
        cost += step_cost; collisions += int(step_cost > 1.0); t += 1
    raw_transitions = t
    raw_cost = finish(track, state, cost)
    raw_value = normalized_utility(raw_cost, track, horizon)

    continuations: dict[tuple[int, str], dict[str, Any]] = {}
    for checkpoint in sorted(snapshots):
        for fallback in fallbacks:
            continuations[(checkpoint, fallback)] = continue_fallback(
                track, fresh, snapshots[checkpoint], fallback, horizon)

    rows = []
    max_error = 0.0
    direct_transitions = 0
    for spec in specs:
        checkpoint = first[spec["id"]]
        for fallback in fallbacks:
            policy = f"{spec['id']}|{fallback}"
            if checkpoint is None:
                frtc_value = raw_value
                continuation_transitions = 0
            else:
                out = continuations[(checkpoint, fallback)]
                frtc_value = float(out["utility"])
                continuation_transitions = int(out["transitions"])
            direct = run_direct(track, stale, planner, fresh, spec, fallback, seed, horizon)
            error = abs(frtc_value - float(direct["utility"]))
            max_error = max(max_error, error)
            direct_transitions += int(direct["transitions"])
            rows.append({
                "seed": seed, "policy": policy, "gate": spec["id"], "fallback": fallback,
                "normalized_utility": frtc_value, "direct_utility": direct["utility"],
                "abs_error": error, "first_reject": -1 if checkpoint is None else checkpoint,
                "direct_transitions": direct["transitions"],
                "continuation_transitions": continuation_transitions,
            })
    frtc_transitions = raw_transitions + sum(int(x["transitions"]) for x in continuations.values())
    shared_transitions = raw_transitions
    for checkpoint in first.values():
        if checkpoint is not None:
            shared_transitions += sum(int(continuations[(checkpoint, fb)]["transitions"])
                                      for fb in fallbacks)
    return {
        "seed": seed, "rows": rows, "max_abs_error": max_error,
        "frtc_transitions": frtc_transitions, "shared_transitions": shared_transitions,
        "direct_transitions": direct_transitions, "unique_checkpoints": len(snapshots),
        "rejecting_gates": sum(value is not None for value in first.values()),
        "raw_transitions": raw_transitions,
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run_stage(stage: str, workers: int) -> None:
    cfg = protocol()
    if stage == "audit" and not (HERE / "SELECTION_LOCK.json").exists():
        raise RuntimeError("SELECTION_LOCK.json required before audit")
    stage_cfg = cfg["smoke" if stage == "smoke" else ("selection" if stage == "selection" else "sealed_audit")]
    seed_start, n = int(stage_cfg["seed_start"]), int(stage_cfg["n_instances"])
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_instance, range(seed_start, seed_start + n), chunksize=1))
    rows = [row for result in results for row in result["rows"]]
    out = HERE / ("smoke" if stage == "smoke" else ("selection" if stage == "selection" else "sealed_audit"))
    write_rows(out / "values.csv.gz", rows)
    summary_rows = [{k: v for k, v in result.items() if k != "rows"} for result in results]
    write_rows(out / "instance_costs.csv.gz", summary_rows)
    audit = {
        "completed_utc": datetime.now(timezone.utc).isoformat(), "stage": stage,
        "protocol_sha256": sha256(PROTOCOL), "runner_sha256": sha256(Path(__file__)),
        "seed_start": seed_start, "n_instances": n, "n_rows": len(rows),
        "max_abs_error": max(float(x["max_abs_error"]) for x in results),
        "frtc_transitions": sum(int(x["frtc_transitions"]) for x in results),
        "shared_transitions": sum(int(x["shared_transitions"]) for x in results),
        "direct_transitions": sum(int(x["direct_transitions"]) for x in results),
        "mean_unique_checkpoints": float(np.mean([x["unique_checkpoints"] for x in results])),
        "mean_rejecting_gates": float(np.mean([x["rejecting_gates"] for x in results])),
        "wall_seconds": time.perf_counter() - started,
        "coordinator_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if stage == "audit": audit["selection_lock_sha256"] = sha256(HERE / "SELECTION_LOCK.json")
    (out / "RUN_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "selection", "audit"), required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(); run_stage(args.stage, args.workers); return 0


if __name__ == "__main__":
    raise SystemExit(main())
