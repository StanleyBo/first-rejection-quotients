#!/usr/bin/env python3
"""Outcome-free family and random-sublibrary audit for FRTC compression."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LARGE = PROJECT / "experiments" / "frtc_large_library"
ENGINEERING = PROJECT / "experiments" / "frtc_engineering_v2"
sys.path.insert(0, str(LARGE))
import run_frtc as frtc  # noqa: E402


FAILURES = ("none", "support", "content", "joint")
SEVERITIES = ("low", "medium", "high")
POPCOUNT8 = np.asarray([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def selection_seeds() -> list[int]:
    path = LARGE / "selection_primary_frtc" / "values.csv.gz"
    with gzip.open(path, "rt") as handle:
        return sorted({int(row["seed"]) for row in csv.DictReader(handle)})


def replay_context(seed: int, failure: str, severity: str, construct: dict,
                   protocol: dict, base: dict) -> tuple[list[int], int]:
    specs = frtc.make_gate_specs(protocol)
    env = frtc.make_env(base, seed)
    horizon = int(base["environment"]["horizon"])
    initial = frtc.uf.extract_world(env)
    center = tuple(initial["agent"])
    frozen = frtc.uf.bfs_values(initial)
    first = {spec["id"]: -1 for spec in specs}
    logical_t = 0
    try:
        while logical_t < horizon:
            if logical_t == int(construct["event_time"]) and failure != "none":
                frtc.apply_failure(env, failure, construct)
            obs = frtc.uf.make_obs(frtc.uf.extract_world(env))
            for spec in specs:
                if first[spec["id"]] < 0 and frtc.gate_fires(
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
    return [int(first[spec["id"]]) for spec in specs], logical_t


def replay_seed(seed: int) -> list[dict]:
    protocol = frtc.load_protocol()
    base = frtc.load_base()
    constructs = frtc.precheck(seed, base)
    if constructs is None:
        raise RuntimeError(f"frozen construct-valid seed became invalid: {seed}")
    rows = []
    for failure in FAILURES:
        for severity in SEVERITIES:
            times, length = replay_context(
                seed, failure, severity, constructs[severity], protocol, base)
            rows.append({
                "seed": seed,
                "failure": failure,
                "severity": severity,
                "raw_prefix_length": length,
                "first_times": times,
            })
    return rows


def generate_matrix(workers: int) -> tuple[np.ndarray, list[dict], list[dict]]:
    protocol = frtc.load_protocol()
    specs = frtc.make_gate_specs(protocol)
    seeds = selection_seeds()
    all_rows: list[dict] = []
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(replay_seed, seed): seed for seed in seeds}
        done = 0
        for job in futures.as_completed(jobs):
            all_rows.extend(job.result())
            done += 1
            if done % 20 == 0 or done == len(seeds):
                print(f"replayed {done}/{len(seeds)} maps", flush=True)
    failure_order = {x: i for i, x in enumerate(FAILURES)}
    severity_order = {x: i for i, x in enumerate(SEVERITIES)}
    all_rows.sort(key=lambda r: (r["seed"], failure_order[r["failure"]],
                                 severity_order[r["severity"]]))
    matrix = np.asarray([r.pop("first_times") for r in all_rows], dtype=np.int16)
    return matrix, all_rows, specs


def save_matrix(matrix: np.ndarray, rows: list[dict], specs: list[dict]) -> None:
    np.savez_compressed(
        HERE / "first_rejection_times.npz",
        first_times=matrix,
        seeds=np.asarray([r["seed"] for r in rows], dtype=np.int64),
        failures=np.asarray([r["failure"] for r in rows]),
        severities=np.asarray([r["severity"] for r in rows]),
        raw_prefix_lengths=np.asarray([r["raw_prefix_length"] for r in rows], dtype=np.int16),
        gate_ids=np.asarray([s["id"] for s in specs]),
        gate_kinds=np.asarray([s["kind"] for s in specs]),
    )


def load_matrix() -> tuple[np.ndarray, list[dict], list[dict]]:
    data = np.load(HERE / "first_rejection_times.npz")
    rows = [{
        "seed": int(seed), "failure": str(failure), "severity": str(severity),
        "raw_prefix_length": int(length),
    } for seed, failure, severity, length in zip(
        data["seeds"], data["failures"], data["severities"],
        data["raw_prefix_lengths"])]
    specs = [{"id": str(gid), "kind": str(kind)}
             for gid, kind in zip(data["gate_ids"], data["gate_kinds"])]
    return data["first_times"].astype(np.int16), rows, specs


def distinct_counts(times: np.ndarray) -> np.ndarray:
    bits = np.zeros(times.shape, dtype=np.uint64)
    mask = times >= 0
    bits[mask] = np.left_shift(np.uint64(1), times[mask].astype(np.uint64))
    joined = np.bitwise_or.reduce(bits, axis=1)
    return POPCOUNT8[joined.view(np.uint8).reshape(-1, 8)].sum(axis=1).astype(int)


def metrics(times: np.ndarray, n_fallbacks: int = 3) -> dict:
    n_contexts, n_gates = times.shape
    rejecting_by_context = (times >= 0).sum(axis=1)
    distinct_by_context = distinct_counts(times)
    rejecting = int(rejecting_by_context.sum())
    distinct = int(distinct_by_context.sum())
    backbones = n_contexts
    direct = n_contexts * n_gates * n_fallbacks
    edge_calls = distinct * n_fallbacks
    shared_cont = rejecting * n_fallbacks
    frtc_total = backbones + edge_calls
    shared_total = backbones + shared_cont
    return {
        "n_contexts": n_contexts,
        "n_gates": n_gates,
        "rejecting_gate_instances": rejecting,
        "distinct_checkpoint_instances": distinct,
        "raw_backbone_executions": backbones,
        "frtc_continuation_edge_executions": edge_calls,
        "shared_prefix_nominal_continuations": shared_cont,
        "direct_policy_executions": direct,
        "frtc_total_executions": frtc_total,
        "shared_prefix_total_executions": shared_total,
        "suffix_dedup_gain": rejecting / distinct if distinct else 1.0,
        "direct_execution_compression": direct / frtc_total,
        "shared_execution_compression": shared_total / frtc_total,
        "edge_ratio": frtc_total / direct,
    }


def gate_groups(specs: list[dict], audit_protocol: dict) -> tuple[dict, dict]:
    fine: dict[str, list[int]] = {}
    for i, spec in enumerate(specs):
        fine.setdefault(spec["kind"], []).append(i)
    broad = {}
    for name, kinds in audit_protocol["library"]["broad_families"].items():
        broad[name] = [i for i, spec in enumerate(specs) if spec["kind"] in kinds]
    return fine, broad


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def family_analysis(matrix: np.ndarray, contexts: list[dict], groups: dict,
                    level: str) -> tuple[list[dict], list[dict]]:
    aggregate = []
    map_rows = []
    seeds = np.asarray([r["seed"] for r in contexts])
    for family, indices in groups.items():
        family_matrix = matrix[:, indices]
        row = {"level": level, "family": family, **metrics(family_matrix)}
        aggregate.append(row)
        for seed in sorted(set(seeds.tolist())):
            m = metrics(family_matrix[seeds == seed])
            map_rows.append({"level": level, "family": family, "seed": int(seed), **m})
    return aggregate, map_rows


def random_sublibraries(matrix: np.ndarray, sizes: list[int], draws: int,
                        seed: int) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    n_gates = matrix.shape[1]
    random_rows = []
    fixed_rows = []
    for size in sizes:
        n_draws = 1 if size == n_gates else draws
        for draw in range(n_draws):
            indices = (np.arange(n_gates) if size == n_gates else
                       np.sort(rng.choice(n_gates, size=size, replace=False)))
            random_rows.append({"gate_count": size, "draw": draw,
                                **metrics(matrix[:, indices])})
        fixed_rows.append({"gate_count": size, "design": "fixed_prefix",
                           **metrics(matrix[:, :size])})
        print(f"random sublibraries: size {size}, draws {n_draws}", flush=True)
    return random_rows, fixed_rows


def random_summary(rows: list[dict]) -> list[dict]:
    out = []
    metrics_names = ("suffix_dedup_gain", "direct_execution_compression",
                     "shared_execution_compression", "edge_ratio")
    for size in sorted({int(r["gate_count"]) for r in rows}):
        subset = [r for r in rows if int(r["gate_count"]) == size]
        row = {"gate_count": size, "draws": len(subset)}
        for name in metrics_names:
            values = np.asarray([float(r[name]) for r in subset])
            row[f"{name}_p05"] = float(np.quantile(values, .05))
            row[f"{name}_median"] = float(np.median(values))
            row[f"{name}_p95"] = float(np.quantile(values, .95))
            row[f"{name}_min"] = float(values.min())
            row[f"{name}_max"] = float(values.max())
        out.append(row)
    return out


def engineering_rows() -> list[dict]:
    analysis = load_json(ENGINEERING / "ANALYSIS_FULL.json")
    rows = []
    for gate_count, block in sorted(analysis["gate_counts"].items(), key=lambda x: int(x[0])):
        policies = int(gate_count) * 3
        for seed, mrow in sorted(block["maps"].items()):
            rows.append({
                "gate_count": int(gate_count),
                "policy_count": policies,
                "seed": int(seed),
                "edge_ratio": float(mrow["distinct_edge_ratio"]),
                "shared_frtc_speedup": float(mrow["paired_speedups_to_frtc"]["shared_prefix_no_dedup"]["median"]),
                "direct_frtc_speedup": float(mrow["paired_speedups_to_frtc"]["direct_full_library"]["median"]),
            })
    return rows


def validate_against_existing(matrix: np.ndarray, contexts: list[dict]) -> dict:
    diagnostic = load_json(LARGE / "CONTINUATION_QUOTIENT_DIAGNOSTIC.json")
    lookup = {(int(r["seed"]), r["failure"], r["severity"]): r
              for r in diagnostic["contexts"]}
    failures = []
    d = distinct_counts(matrix)
    r = (matrix >= 0).sum(axis=1)
    for i, meta in enumerate(contexts):
        key = (meta["seed"], meta["failure"], meta["severity"])
        old = lookup[key]
        if int(d[i]) != int(old["distinct_rejection_checkpoints"]) or int(r[i]) != int(old["rejecting_gates"]):
            failures.append({"key": key, "new_d": int(d[i]), "old_d": int(old["distinct_rejection_checkpoints"]),
                             "new_r": int(r[i]), "old_r": int(old["rejecting_gates"])})
    full = metrics(matrix)
    return {
        "contexts_checked": len(contexts),
        "context_mismatches": failures,
        "full_metrics": full,
        "expected_total_including_raw": int(diagnostic["summary"]["total_quotient_oracle_queries_including_raw"]),
        "total_matches": full["frtc_total_executions"] == int(diagnostic["summary"]["total_quotient_oracle_queries_including_raw"]),
    }


def inclusion_decision(broad_rows: list[dict], summary: list[dict], validation: dict) -> dict:
    broad_gains = [float(r["suffix_dedup_gain"]) for r in broad_rows]
    row72 = next(r for r in summary if int(r["gate_count"]) == 72)
    medians = [float(r["direct_execution_compression_median"]) for r in summary]
    checks = {
        "all_broad_families_gain_gt_1": all(x > 1.0 for x in broad_gains),
        "at_least_three_broad_families_gain_ge_1_5": sum(x >= 1.5 for x in broad_gains) >= 3,
        "random_size72_p05_suffix_gain_ge_3": float(row72["suffix_dedup_gain_p05"]) >= 3.0,
        "random_size72_p05_direct_compression_ge_4": float(row72["direct_execution_compression_p05"]) >= 4.0,
        "random_median_direct_compression_nondecreasing": all(b >= a - 1e-12 for a, b in zip(medians, medians[1:])),
        "full_replay_exact": not validation["context_mismatches"] and validation["total_matches"],
    }
    return {"checks": checks, "passes_paper_inclusion_gate": all(checks.values())}


def make_report(result: dict) -> str:
    lines = [
        "# FRTC library-compression audit", "",
        "This structural analysis does not read policy outcomes. "
        "Random-sublibrary percentiles describe sensitivity to gate-set "
        "composition; they are not confidence intervals.", "",
        "## Library composition", "",
        "| Fine family | Gates |",
        "|---|---:|",
    ]
    for row in result["family_fine"]:
        lines.append(f"| {row['family']} | {row['n_gates']} |")
    lines += ["", "## Broad-family compression", "",
              "| Family | Gates | Suffix dedup gain | Direct/quotient executions | Shared/quotient executions |",
              "|---|---:|---:|---:|---:|"]
    for row in result["family_broad"]:
        lines.append(f"| {row['family']} | {row['n_gates']} | {row['suffix_dedup_gain']:.3f}x | {row['direct_execution_compression']:.3f}x | {row['shared_execution_compression']:.3f}x |")
    lines += ["", "## Random-sublibrary sensitivity", "",
              "| Gates | Draws | Suffix gain p05/median/p95 | Direct compression p05/median/p95 |",
              "|---:|---:|---:|---:|"]
    for row in result["random_summary"]:
        lines.append(
            f"| {row['gate_count']} | {row['draws']} | "
            f"{row['suffix_dedup_gain_p05']:.2f}/{row['suffix_dedup_gain_median']:.2f}/{row['suffix_dedup_gain_p95']:.2f} | "
            f"{row['direct_execution_compression_p05']:.2f}/{row['direct_execution_compression_median']:.2f}/{row['direct_execution_compression_p95']:.2f} |")
    lines += ["", "## Integrity", "",
              f"- Contexts checked: {result['validation']['contexts_checked']}",
              f"- Context mismatches: {len(result['validation']['context_mismatches'])}",
              f"- Full backbone-plus-edge executions: {result['validation']['full_metrics']['frtc_total_executions']:,}",
              f"- Exact match to prior diagnostic: {result['validation']['total_matches']}",
              "- No policy outcomes, values, rankings, regrets, or selection decisions were read.", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--reuse-matrix", action="store_true")
    args = parser.parse_args()
    audit_protocol = load_json(HERE / "PROTOCOL.json")
    if args.reuse_matrix and (HERE / "first_rejection_times.npz").exists():
        matrix, contexts, specs = load_matrix()
    else:
        matrix, contexts, specs = generate_matrix(args.workers)
        save_matrix(matrix, contexts, specs)
    if matrix.shape != (2340, 144):
        raise RuntimeError(f"unexpected matrix shape: {matrix.shape}")
    fine, broad = gate_groups(specs, audit_protocol)
    fine_rows, fine_map = family_analysis(matrix, contexts, fine, "fine")
    broad_rows, broad_map = family_analysis(matrix, contexts, broad, "broad")
    random_rows, fixed_rows = random_sublibraries(
        matrix,
        audit_protocol["random_sublibraries"]["sizes"],
        int(audit_protocol["random_sublibraries"]["draws_per_nonfull_size"]),
        int(audit_protocol["random_sublibraries"]["seed"]),
    )
    rsummary = random_summary(random_rows)
    validation = validate_against_existing(matrix, contexts)
    inclusion = inclusion_decision(broad_rows, rsummary, validation)
    eng_rows = engineering_rows()
    write_csv(HERE / "family_aggregate.csv", fine_rows + broad_rows)
    write_csv(HERE / "family_map_level.csv", fine_map + broad_map)
    write_csv(HERE / "random_sublibraries.csv", random_rows)
    write_csv(HERE / "random_sublibrary_summary.csv", rsummary)
    write_csv(HERE / "fixed_prefix_scaling.csv", fixed_rows)
    write_csv(HERE / "engineering_map_scaling.csv", eng_rows)
    result = {
        "status": "complete",
        "outcome_data_used": False,
        "matrix_shape": list(matrix.shape),
        "gate_kind_counts": dict(sorted(Counter(s["kind"] for s in specs).items())),
        "family_fine": fine_rows,
        "family_broad": broad_rows,
        "random_summary": rsummary,
        "fixed_prefix_scaling": fixed_rows,
        "validation": validation,
        "inclusion": inclusion,
    }
    (HERE / "ANALYSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    (HERE / "REPORT.md").write_text(make_report(result))
    digest_files = ["PROTOCOL.json", "analyze_library_compression.py",
                    "first_rejection_times.npz", "family_aggregate.csv",
                    "family_map_level.csv", "random_sublibraries.csv",
                    "random_sublibrary_summary.csv", "fixed_prefix_scaling.csv",
                    "engineering_map_scaling.csv", "ANALYSIS.json", "REPORT.md"]
    with (HERE / "SHA256SUMS.txt").open("w") as handle:
        for name in digest_files:
            digest = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            handle.write(f"{digest}  {name}\n")
    print(json.dumps({"inclusion": inclusion, "validation": validation}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
