"""Post-run deterministic ledger audit, additional to the frozen statistical plan.

Written after launching formal runs. Does not select data or change inference.
"""
import hashlib
import json
from pathlib import Path
from run import verify_lock

ROOT = Path(__file__).resolve().parent
cfg = json.loads((ROOT/'PROTOCOL.json').read_text())
lock_hash = verify_lock()
rows = [json.loads(line) for line in (ROOT/'results/FORMAL_INSTANCES.jsonl').read_text().splitlines()]
expected = {(layout,library,cfg['seed_blocks']['formal']['start']+1000*li+j)
    for li,layout in enumerate(cfg['layouts']) for library in cfg['libraries']
    for j in range(cfg['seed_blocks']['formal']['n_per_layout'])}
assert len(rows)==len(expected)
assert {(r['layout'],r['library'],r['seed']) for r in rows}==expected
assert not (ROOT/'results/FAILURE.json').exists()
for r in rows:
    assert r['code_lock_sha256']==lock_hash
    gates=cfg['libraries'][r['library']]
    assert set(r['first_rejection'])==set(gates)
    keys={g+'|'+f for g in gates for f in cfg['fallbacks']}
    assert set(r['returns'])==keys and r['policy_count']==len(keys)
    assert r['exact_policy_comparisons']==2*len(keys)
    times={t for t in r['first_rejection'].values() if t is not None}
    assert all(0<=t<cfg['horizon'] for t in times)
    assert len(times)==r['used_checkpoint_count']
    # Native environment has no success termination; all policies run to horizon.
    expected_direct=len(keys)*cfg['horizon']
    expected_shared=cfg['horizon']+len(cfg['fallbacks'])*sum(cfg['horizon']-t for t in times)
    assert r['methods']['direct']['transitions']==expected_direct
    for m in ('frtc','snapshot_memo_prekey'):
        assert r['methods'][m]['transitions']==expected_shared
        assert r['methods'][m]['calls']==len(times)*len(cfg['fallbacks'])
    assert all(r['methods'][m]['measurement']['seconds']>0 for m in cfg['methods'])
out={'status':'passed','rows':len(rows),'full_policy_comparisons':sum(r['exact_policy_comparisons'] for r in rows),
     'complete_expected_seed_grid':True,'exact_transition_formula_all_rows':True,
     'memo_frtc_transition_identity_all_rows':True,'code_lock_sha256':lock_hash,
     'raw_sha256':hashlib.sha256((ROOT/'results/FORMAL_INSTANCES.jsonl').read_bytes()).hexdigest(),
     'note':'Deterministic audit added after run launch, separate from frozen inferential analysis.'}
(ROOT/'results/VALIDATION.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
