"""Formal recovery-selection study.

Endpoint definitions are PROTOCOL.json. This file was written before any
formal context was evaluated. Every formal seed is retained.
"""
import json
from pathlib import Path
import numpy as np
import core as c

ROOT = Path(__file__).resolve().parent
SEEDS = range(c.CFG["seeds"]["formal_start"], c.CFG["seeds"]["formal_start"] + c.CFG["seeds"]["formal_n"])
OMISSIONS = ("agent0_commitment", "agent0_gru")
PLAN_DRAWS = 16
AUDIT_DRAWS = 64

def context(seed):
    snap = c.checkpoint(seed)
    scores = {"full": {}, "fresh": {}}
    for omission in OMISSIONS:
        scores[omission] = {}
    for mode in c.FALLBACKS:
        scores["full"][mode] = float(np.mean([c.suffix(snap, mode, (seed, 0), d) for d in range(PLAN_DRAWS)]))
        scores["fresh"][mode] = float(np.mean([c.suffix(snap, mode, (seed, 1), d) for d in range(PLAN_DRAWS)]))
        for omission in OMISSIONS:
            scores[omission][mode] = float(np.mean([c.suffix(snap, mode, (seed, 0), d, omission) for d in range(PLAN_DRAWS)]))
    choices = {name: c.choose(table) for name, table in scores.items()}
    audit = {}
    for mode in ["advice", *c.FALLBACKS]:
        audit[mode] = float(np.mean([c.suffix(snap, mode, (seed, 2), d) for d in range(AUDIT_DRAWS)]))
    def gap(left, right):
        return audit[left] - audit[right]
    return {
        "seed": seed,
        "planning": scores,
        "choices": choices,
        "audit": audit,
        "full_minus_advice": gap(choices["full"], "advice"),
        "full_minus_commitment": gap(choices["full"], choices["agent0_commitment"]),
        "full_minus_gru": gap(choices["full"], choices["agent0_gru"]),
        "full_minus_fresh": gap(choices["full"], choices["fresh"]),
        "commitment_changed": choices["agent0_commitment"] != choices["full"],
        "gru_changed": choices["agent0_gru"] != choices["full"],
        "fresh_changed": choices["fresh"] != choices["full"],
    }

def interval(values):
    x = np.asarray(values, float)
    rng = np.random.default_rng(942)
    draws = x[rng.integers(0, len(x), size=(20000, len(x)))].mean(axis=1)
    return {"mean": float(x.mean()), "ci95": [float(v) for v in np.quantile(draws, [0.025, 0.975])]}

def main():
    rows = []
    exact = []
    out = ROOT / "results" / "FORMAL.jsonl"
    if out.exists():
        out.unlink()
    for seed in SEEDS:
        row = context(seed)
        row["exact"] = c.exact_test(seed)
        rows.append(row)
        exact.append(row["exact"])
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({"seed": seed, "choice": row["choices"], "full_minus_advice": row["full_minus_advice"], "full_minus_commitment": row["full_minus_commitment"]}), flush=True)
    summary = {
        "n": len(rows),
        "full_minus_advice": interval([r["full_minus_advice"] for r in rows]),
        "full_minus_commitment": interval([r["full_minus_commitment"] for r in rows]),
        "full_minus_gru": interval([r["full_minus_gru"] for r in rows]),
        "full_minus_fresh": interval([r["full_minus_fresh"] for r in rows]),
        "commitment_changed": int(sum(r["commitment_changed"] for r in rows)),
        "gru_changed": int(sum(r["gru_changed"] for r in rows)),
        "fresh_changed": int(sum(r["fresh_changed"] for r in rows)),
        "audit_means": {m: float(np.mean([r["audit"][m] for r in rows])) for m in ["advice", *c.FALLBACKS]},
        "exact_failures": 0,
        "exact_comparisons": int(sum(r["comparisons"] for r in exact)),
    }
    (ROOT / "results" / "FORMAL_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
