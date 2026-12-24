"""Repeat the controlled gate experiment on a fresh Racetrack block."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def gate():
    from exact_gate import exact

    seeds = list(range(88031001, 88031129))
    with ProcessPoolExecutor(4) as pool:
        values = np.asarray(list(pool.map(exact, seeds, chunksize=2)))
    prior = values.mean(axis=1)
    target = 0.2 * values[:, 0] + 0.8 * values[:, 1]
    ix = np.arange(len(seeds))
    selected = prior.argmax(axis=1)
    regret = target.max(axis=1) - target[ix, selected]
    assert np.all(prior.max(axis=1) - prior[ix, selected] == 0)
    changed = regret > 1e-10
    count = int(changed.sum())
    rate = count / len(seeds)
    z = 1.95996398454
    denom = 1 + z**2 / len(seeds)
    center = (rate + z**2 / (2 * len(seeds))) / denom
    radius = z / denom * np.sqrt(rate * (1 - rate) / len(seeds) + z**2 / (4 * len(seeds) ** 2))
    per = np.abs(prior - target).mean(axis=1)
    np.savez_compressed(ROOT / "gate_confirmation_roots.npz", seeds=seeds, values=values, regret=regret)
    return dict(
        n=len(seeds),
        flips=count,
        wilson=[center - radius, center + radius],
        mean_regret=regret.mean(),
        changed_regret=regret[changed].tolist(),
        mae=per.mean(),
        flipped_seeds=np.asarray(seeds)[changed].tolist(),
    )


if __name__ == "__main__":
    result = gate()
    (ROOT / "gate_confirmation.json").write_text(json.dumps(result, indent=2))
    print(result)
