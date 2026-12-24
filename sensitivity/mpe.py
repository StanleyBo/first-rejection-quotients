"""Graded planning-time replacement, matched native action draws and untouched independent audit."""
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / 'mpe'
sys.path.insert(0, str(SRC / 'recovery_value_artifact'))
import core
from formal import interval

LEVELS = [0, .1, .25, .5, 1]

def context(row):
    seed = row['seed']
    snap = core.checkpoint(seed)
    # Common switch for every candidate on this planning draw, nested across strengths.
    u = np.random.default_rng([seed, 20261121]).random(16)
    modes = core.FALLBACKS
    draws = np.empty((2, 16, len(modes)))
    mismatch = np.zeros((16, len(modes)), bool)
    for j, mode in enumerate(modes):
        for d in range(16):
            outputs = [core.suffix(snap, mode, (seed, 0), d, om, trace=True)
                       for om in (None, 'agent0_commitment')]
            draws[:, d, j] = [v for v, _ in outputs]
            # Native observations/actions/rewards/termination/truncation and physical states.
            mismatch[d, j] = any(a[:6] != b[:6] for a,b in zip(outputs[0][1], outputs[1][1], strict=True))
        for k, field in enumerate(['full','agent0_commitment']):
            np.testing.assert_allclose(draws[k,:,j].mean(), row['planning'][field][mode], rtol=0, atol=1e-7)
    full = row['choices']['full']
    baseline = draws[0].mean(axis=0)
    margin = np.sort(baseline)[-1] - np.sort(baseline)[-2]
    result = []
    for level in LEVELS:
        switched = u < level
        scores = np.where(switched[:,None],draws[1],draws[0]).mean(axis=0)
        pick = core.choose(dict(zip(modes,scores)))
        if level in (0,1):
            assert pick == row['choices']['full' if level == 0 else 'agent0_commitment']
        result.append(dict(seed=seed,level=level,full=full,pick=pick,changed=int(pick!=full),
            full_audit=row['audit'][full],chosen_audit=row['audit'][pick],gap=row['audit'][full]-row['audit'][pick],
            planning_margin=margin,env_mismatch_rate=(switched[:,None] & mismatch).mean(),
            switched_draws=int(switched.sum()),**{'shift_'+m:scores[j]-baseline[j] for j,m in enumerate(modes)}))
    return result

if __name__=='__main__':
    records = [json.loads(l) for l in (SRC / 'recovery_value_artifact' / 'results' / 'FORMAL.jsonl').read_text().splitlines()]
    with ProcessPoolExecutor(max_workers=min(6,os.cpu_count() or 1)) as pool:
        rows = [r for batch in pool.map(context, records) for r in batch]
    with (OUT/'mpe_contexts.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    ordered = sorted(records,key=lambda r: (np.diff(sorted(r['planning']['full'].values())[-2:])[0],r['seed']))
    low = {r['seed'] for r in ordered[:16]}
    summary = []
    for level in LEVELS:
        group = [r for r in rows if r['level']==level]
        summary.append(dict(level=level,changed=sum(r['changed'] for r in group),audit_gap=interval([r['gap'] for r in group]),
            changed_low16=sum(r['changed'] for r in group if r['seed'] in low),
            changed_high16=sum(r['changed'] for r in group if r['seed'] not in low),
            **{k:float(np.mean([r[k] for r in group])) for k in ['env_mismatch_rate','full_audit','chosen_audit',*['shift_'+m for m in core.FALLBACKS]]}))
    (OUT/'mpe.json').write_text(json.dumps(summary,indent=2))
