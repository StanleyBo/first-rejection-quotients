#!/usr/bin/env python3
"""Frozen same-environment gate x failure x fallback factorial.

The experiment intentionally holds the map, horizon, t=0 value message, gate
parameters, and action semantics fixed.  Only the declared failure kernel,
severity, gate, and fallback vary.  Every policy cell for a valid seed is
paired on the same generated FourRooms map.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from minigrid.core.world_object import Wall

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SOURCE_REPO = Path("<FOURROOMS_SOURCE_ROOT>")
sys.path.insert(0, str(SOURCE_REPO))

from consume.policies import I0_greedy_local, _blocked, _next_cell
from env.grid import ACTIONS, ACTION_DELTA
from scripts.X5.minigrid_core import Protocol, execute_cardinal, extract_world, make_env, make_obs

ACTION_ORDER = ["Stay", *ACTIONS]


@dataclass(frozen=True)
class Cell:
    failure: str
    severity: str
    gate: str
    fallback: str


def load_protocol() -> dict[str, Any]:
    return json.loads((HERE / "PROTOCOL.json").read_text())


def bfs_values(world: dict[str, Any], extra_wall: tuple[int, int] | None = None) -> dict[tuple[int, int], float]:
    obstacles = set(map(tuple, world["obstacles"]))
    if extra_wall is not None:
        obstacles.add(tuple(extra_wall))
    goal = tuple(world["goal"])
    size = int(world["size"])
    dist = {goal: 0}
    queue = deque([goal])
    while queue:
        cur = queue.popleft()
        for action in ACTIONS:
            di, dj = ACTION_DELTA[action]
            nxt = (cur[0] + di, cur[1] + dj)
            if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                continue
            if nxt in obstacles or nxt in dist:
                continue
            dist[nxt] = dist[cur] + 1
            queue.append(nxt)
    return {cell: -float(d) for cell, d in dist.items()}


def deterministic_path(world: dict[str, Any], values: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    cur = tuple(world["agent"])
    goal = tuple(world["goal"])
    path = [cur]
    while cur != goal:
        options = []
        for order, action in enumerate(ACTIONS):
            nxt = _next_cell(cur, action)
            if nxt in values and values[nxt] > values.get(cur, -math.inf):
                options.append((-values[nxt], order, nxt))
        if not options:
            return []
        cur = min(options)[2]
        path.append(cur)
    return path


def make_construct(world: dict[str, Any], severity: str, severity_cfg: dict[str, Any], patch_half: int, seed: int) -> dict[str, Any] | None:
    values = bfs_values(world)
    path = deterministic_path(world, values)
    displacement = int(severity_cfg["displacement_steps"])
    if len(path) < 7:
        return None

    admissible: list[tuple[int, int, tuple[int, int]]] = []
    max_t = min(12, len(path) - 4)
    for event_t in range(2, max_t + 1):
        for block_idx in range(event_t + 2, len(path) - 1):
            block = path[block_idx]
            predecessor = path[block_idx - 1]
            successors = [
                _next_cell(predecessor, action)
                for action in ACTIONS
                if _next_cell(predecessor, action) in values
                and values[_next_cell(predecessor, action)] > values[predecessor]
            ]
            if successors != [block]:
                continue
            changed = bfs_values(world, block)
            if tuple(world["agent"]) in changed and predecessor in changed:
                admissible.append((event_t, block_idx, block))
    if not admissible:
        return None

    admissible.sort(key=lambda x: (x[0], x[1], x[2]))
    chunks = np.array_split(np.arange(len(admissible)), 3)
    chunk_index = {"high": 0, "medium": 1, "low": 2}[severity]
    eligible_indices = list(map(int, chunks[chunk_index]))
    if not eligible_indices:
        return None
    rng = np.random.default_rng(int(seed) * 7919 + 1709 + 101 * chunk_index)
    event_t, block_idx, block = admissible[eligible_indices[int(rng.integers(0, len(eligible_indices)))]]

    # Displacement follows the same frozen route.  It crosses the fixed
    # confidence radius but remains inside the identically transmitted patch.
    disp_idx = min(len(path) - 2, event_t + displacement)
    displaced = path[disp_idx]
    center = tuple(world["agent"])
    if max(abs(displaced[0] - center[0]), abs(displaced[1] - center[1])) <= 2:
        return None
    if max(abs(displaced[0] - center[0]), abs(displaced[1] - center[1])) > patch_half:
        return None
    if displaced == block:
        alternatives = [idx for idx in range(event_t + 1, min(len(path) - 1, event_t + displacement + 3)) if path[idx] != block]
        if not alternatives:
            return None
        disp_idx = alternatives[-1]
        displaced = path[disp_idx]
    return {
        "event_time": event_t,
        "block": block,
        "displaced": displaced,
        "path_length": len(path) - 1,
        "block_index": block_idx,
        "displacement_index": disp_idx,
    }


def set_agent(env, cell: tuple[int, int]) -> None:
    row, col = cell
    u = env.unwrapped
    if u.grid.get(col, row) is not None:
        raise RuntimeError("displacement endpoint is occupied")
    u.agent_pos = np.asarray((col, row), dtype=int)


def add_wall(env, cell: tuple[int, int]) -> None:
    row, col = cell
    u = env.unwrapped
    if u.grid.get(col, row) is not None:
        raise RuntimeError("block cell is occupied")
    agent = tuple(map(int, u.agent_pos[::-1]))
    if agent == cell:
        raise RuntimeError("block cell equals current agent")
    u.grid.set(col, row, Wall())


def feasible(obs: dict[str, Any]) -> list[tuple[str, tuple[int, int]]]:
    out = [("Stay", tuple(obs["agent"]))]
    for action in ACTIONS:
        nxt = _next_cell(tuple(obs["agent"]), action)
        if not _blocked(obs, nxt):
            out.append((action, nxt))
    return out


def best_action(obs: dict[str, Any], values: dict[tuple[int, int], float]) -> tuple[str | None, float, bool]:
    candidates = feasible(obs)
    supported = all(cell in values for _, cell in candidates)
    scored = [(float(values.get(cell, -math.inf)), -ACTION_ORDER.index(action), action) for action, cell in candidates]
    scored.sort(reverse=True)
    if not scored or not math.isfinite(scored[0][0]):
        return None, -math.inf, False
    gap = math.inf if len(scored) == 1 else scored[0][0] - scored[1][0]
    return scored[0][2], float(gap), supported


def has_ascent(obs: dict[str, Any], values: dict[tuple[int, int], float]) -> bool:
    agent = tuple(obs["agent"])
    if agent not in values:
        return False
    return any(
        action != "Stay" and values.get(cell, -math.inf) > values[agent]
        for action, cell in feasible(obs)
    )


def refreshed_action(obs: dict[str, Any]) -> str:
    current = bfs_values({
        "obstacles": obs["obstacles"],
        "goal": obs["goal"],
        "size": obs["size"],
        "agent": obs["agent"],
    })
    action, _gap, _supported = best_action(obs, current)
    return action or I0_greedy_local(obs)


def fallback_action(kind: str, obs: dict[str, Any]) -> tuple[str, int]:
    if kind == "stay":
        return "Stay", 0
    if kind == "local":
        return I0_greedy_local(obs), 0
    if kind == "refresh":
        return refreshed_action(obs), 1
    raise ValueError(kind)


def run_episode(job: tuple[Cell, int, dict[str, Any]]) -> dict[str, Any]:
    cell, seed, protocol = job
    env_cfg = protocol["environment"]
    proto = Protocol(
        env_id=env_cfg["id"], max_steps=int(env_cfg["horizon"]),
        patch_half=int(env_cfg["message_patch_half_width"]),
        conf_radius=int(env_cfg["confidence_radius"]),
        delta_start=10**9, t_refresh=10**9,
    )
    env = make_env(proto, seed)
    initial = extract_world(env)
    construct = make_construct(
        initial, cell.severity, protocol["severity_schedule"][cell.severity],
        int(env_cfg["message_patch_half_width"]), seed,
    )
    if construct is None:
        env.close()
        return {"valid": 0, "seed": seed, **cell.__dict__}

    center = tuple(initial["agent"])
    frozen = bfs_values(initial)
    event_applied = False
    latched = cell.gate == "always_reject"
    logical_t = 0
    success = 0
    rejected = 0
    accepted = 0
    planner_calls = 1
    first_reject = -1
    try:
        while logical_t < int(env_cfg["horizon"]):
            if logical_t == int(construct["event_time"]) and cell.failure != "none":
                if cell.failure in ("content", "joint"):
                    add_wall(env, tuple(construct["block"]))
                if cell.failure in ("support", "joint"):
                    set_agent(env, tuple(construct["displaced"]))
                event_applied = True

            obs = make_obs(extract_world(env))
            raw_action, gap, supported = best_action(obs, frozen)
            age = logical_t
            distance = max(abs(obs["agent"][0] - center[0]), abs(obs["agent"][1] - center[1]))
            if cell.gate == "always_accept":
                fired = raw_action is None
            elif cell.gate == "always_reject":
                fired = True
            elif cell.gate == "age":
                fired = age >= int(env_cfg["gate_parameters"]["age_threshold"])
            elif cell.gate == "radius":
                fired = distance > int(env_cfg["gate_parameters"]["radius_threshold"])
            elif cell.gate == "no_ascent":
                fired = not has_ascent(obs, frozen)
            elif cell.gate == "action_gap":
                eps = float(env_cfg["gate_parameters"]["action_gap_epsilon"])
                fired = not (supported and gap > 2.0 * eps)
            else:
                raise ValueError(cell.gate)
            if cell.gate not in ("always_accept", "always_reject"):
                latched = latched or fired
                fired = latched

            if fired or raw_action is None:
                action, calls = fallback_action(cell.fallback, obs)
                planner_calls += calls
                rejected += 1
                if first_reject < 0:
                    first_reject = logical_t
            else:
                action = raw_action
                accepted += 1

            _obs, _reward, terminated, truncated, info = execute_cardinal(env, action)
            logical_t += 1
            world = extract_world(env)
            if tuple(world["agent"]) == tuple(world["goal"]) or bool(info.get("success", False)):
                success = 1
                break
            if terminated or truncated:
                break
    finally:
        env.close()

    return {
        "valid": 1, "seed": seed, **cell.__dict__, "success": success,
        "steps": logical_t, "accepted": accepted, "rejected": rejected,
        "first_reject": first_reject, "planner_calls": planner_calls,
        "event_applied": int(event_applied), "path_length": construct["path_length"],
        "block_index": construct["block_index"],
        "displacement_index": construct["displacement_index"],
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_split(split: str, seed_start: int, n: int, workers: int, protocol: dict[str, Any]) -> Path:
    factors = protocol["factors"]
    cells = [Cell(f, s, g, b) for f in factors["failure"] for s in factors["severity"] for g in factors["gate"] for b in factors["fallback"]]
    jobs = [(cell, seed_start + i, protocol) for i in range(n) for cell in cells]
    out_dir = HERE / split
    out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_episode, jobs, chunksize=max(1, len(cells) // 3)))
    rows.sort(key=lambda r: (r["failure"], r["severity"], r["gate"], r["fallback"], r["seed"]))
    write_csv(out_dir / "episodes.csv", rows)
    valid = [r for r in rows if r["valid"] == 1]
    summary = []
    for cell in cells:
        rr = [r for r in valid if all(r[k] == v for k, v in cell.__dict__.items())]
        if not rr:
            continue
        decisions = sum(r["accepted"] + r["rejected"] for r in rr)
        summary.append({
            **cell.__dict__, "n": len(rr), "success_rate": float(np.mean([r["success"] for r in rr])),
            "mean_steps": float(np.mean([r["steps"] for r in rr])),
            "rejection_rate": sum(r["rejected"] for r in rr) / max(1, decisions),
            "mean_planner_calls": float(np.mean([r["planner_calls"] for r in rr])),
        })
    write_csv(out_dir / "summary.csv", summary)
    audit = {
        "split": split, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.json").read_bytes()).hexdigest(),
        "seed_start": seed_start, "n_requested": n, "n_cells": len(cells),
        "n_rows": len(rows), "n_valid_rows": len(valid),
        "invalid_seeds": sorted({r["seed"] for r in rows if r["valid"] == 0}),
    }
    (out_dir / "RUN_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("discovery", "confirmation"), required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--n", type=int)
    args = parser.parse_args()
    protocol = load_protocol()
    cfg = protocol[args.split]
    out = run_split(args.split, int(cfg["seed_start"]), int(args.n or cfg["n_maps"]), args.workers, protocol)
    print(json.dumps({"output": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
