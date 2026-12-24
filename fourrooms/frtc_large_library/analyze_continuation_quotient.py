#!/usr/bin/env python3
"""Post-formal diagnostic for the FRTC continuation quotient.

This script never reads policy outcomes.  It replays only the common raw
backbone and records the distinct first-rejection checkpoints induced by the
frozen gate library.  The output instantiates the structural query count in the
continuation-quotient theorem; it is descriptive, not part of primary inference.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import glob
import json
from pathlib import Path

import numpy as np

import run_frtc as frtc


HERE = Path(__file__).resolve().parent


def selection_seeds() -> list[int]:
    path = HERE / "selection_primary_frtc" / "values.csv.gz"
    with gzip.open(path, "rt") as handle:
        return sorted({int(row["seed"]) for row in csv.DictReader(handle)})


def quotient_for_context(seed: int, failure: str, severity: str, construct: dict,
                         protocol: dict, base: dict) -> dict:
    specs = frtc.make_gate_specs(protocol)
    env = frtc.make_env(base, seed)
    horizon = int(base["environment"]["horizon"])
    initial = frtc.uf.extract_world(env)
    center = tuple(initial["agent"])
    frozen = frtc.uf.bfs_values(initial)
    first = {spec["id"]: None for spec in specs}
    logical_t = 0
    try:
        while logical_t < horizon:
            if logical_t == int(construct["event_time"]) and failure != "none":
                frtc.apply_failure(env, failure, construct)
            obs = frtc.uf.make_obs(frtc.uf.extract_world(env))
            for spec in specs:
                if first[spec["id"]] is None and frtc.gate_fires(
                        spec, logical_t, obs, frozen, center):
                    first[spec["id"]] = logical_t
            raw_action, _gap, _supported = frtc.uf.best_action(obs, frozen)
            action = raw_action or frtc.uf.I0_greedy_local(obs)
            _success, done = frtc.step_and_check(env, action)
            logical_t += 1
            if done:
                break
    finally:
        env.close()

    rejected = [t for t in first.values() if t is not None]
    checkpoints = sorted(set(int(t) for t in rejected))
    n_fallbacks = len(protocol["library"]["fallbacks"])
    n_gates = len(specs)
    return {
        "seed": seed,
        "failure": failure,
        "severity": severity,
        "raw_prefix_length": logical_t,
        "distinct_rejection_checkpoints": len(checkpoints),
        "rejecting_gates": len(rejected),
        "never_rejecting_gates": n_gates - len(rejected),
        "frtc_continuation_queries": len(checkpoints) * n_fallbacks,
        "quotient_oracle_queries_including_raw": 1 + len(checkpoints) * n_fallbacks,
        "direct_policy_rollouts": n_gates * n_fallbacks,
    }


def summarize(rows: list[dict], protocol: dict) -> dict:
    q = np.asarray([r["distinct_rejection_checkpoints"] for r in rows], dtype=float)
    frtc_calls = int(sum(r["quotient_oracle_queries_including_raw"] for r in rows))
    direct_calls = int(sum(r["direct_policy_rollouts"] for r in rows))
    return {
        "status": "post-formal structural diagnostic",
        "outcome_data_used": False,
        "n_maps": len({r["seed"] for r in rows}),
        "n_contexts": len(rows),
        "n_gates": int(protocol["library"]["expected_gate_count"]),
        "n_fallbacks": len(protocol["library"]["fallbacks"]),
        "distinct_checkpoint_distribution": {
            "mean": float(q.mean()),
            "median": float(np.median(q)),
            "p90": float(np.quantile(q, .9)),
            "min": int(q.min()),
            "max": int(q.max()),
        },
        "total_quotient_oracle_queries_including_raw": frtc_calls,
        "total_direct_policy_rollouts": direct_calls,
        "oracle_call_compression": direct_calls / frtc_calls,
        "interpretation": (
            "Counts instantiate the continuation quotient and exact-query lower bound; "
            "they are whole-continuation oracle calls, not environment transitions."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-maps", type=int)
    parser.add_argument("--merge-pattern")
    parser.add_argument("--output", type=Path, default=HERE / "CONTINUATION_QUOTIENT_DIAGNOSTIC.json")
    args = parser.parse_args()
    protocol = frtc.load_protocol()
    base = frtc.load_base()
    if args.merge_pattern:
        paths = sorted(glob.glob(args.merge_pattern))
        if not paths:
            raise RuntimeError(f"no diagnostic shards match {args.merge_pattern}")
        rows = [row for path in paths for row in json.loads(Path(path).read_text())["contexts"]]
        if len({(r["seed"], r["failure"], r["severity"]) for r in rows}) != len(rows):
            raise RuntimeError("duplicate context found while merging diagnostic shards")
        result = {"summary": summarize(rows, protocol), "contexts": rows}
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summary"], indent=2))
        return 0
    rows = []
    seeds = selection_seeds()[args.start_index:]
    if args.max_maps is not None:
        seeds = seeds[:args.max_maps]
    for index, seed in enumerate(seeds, start=1):
        constructs = frtc.precheck(seed, base)
        if constructs is None:
            raise RuntimeError(f"frozen construct-valid seed became invalid: {seed}")
        for failure in protocol["target_distribution"]["failure"]:
            for severity in protocol["target_distribution"]["severity"]:
                rows.append(quotient_for_context(
                    seed, failure, severity, constructs[severity], protocol, base))
        if index % 20 == 0 or index == len(seeds):
            print(f"processed {index}/{len(seeds)} maps", flush=True)
    result = {"summary": summarize(rows, protocol), "contexts": rows}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
