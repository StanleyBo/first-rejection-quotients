import json
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent


def mpe():
    src = P.parent / "data" / "mpe" / "FORMAL.jsonl"
    rows = [json.loads(s) for s in src.read_text().splitlines()]
    records = []
    for row in rows:
        plan = row["planning"]
        keys = sorted(plan["full"])
        u, v = [np.array([plan[k][b] for b in keys]) for k in ("full", "agent0_commitment")]
        audit = np.array([row["audit"][b] for b in keys])
        assert keys[u.argmax()] == row["choices"]["full"] and keys[v.argmax()] == row["choices"]["agent0_commitment"]
        for rate in [0, 0.10, 0.25, 0.50, 1]:
            score = (1 - rate) * u + rate * v
            choice = score.argmax()
            records.append(
                dict(
                    seed=row["seed"],
                    rate=rate,
                    pick=keys[choice],
                    change=int(u.argmax() != choice),
                    audit_loss=float(audit[u.argmax()] - audit[choice]),
                )
            )
    summary = []
    for rate in [0, 0.10, 0.25, 0.50, 1]:
        group = [r for r in records if r["rate"] == rate]
        summary.append([rate, sum(r["change"] for r in group), np.mean([r["audit_loss"] for r in group])])
    return dict(summary=summary, records=records)


if __name__ == "__main__":
    out = mpe()
    (P / "mpe_mixture.json").write_text(json.dumps(out, indent=2))
    print("mpe_mixture", out.get("summary"), flush=True)
