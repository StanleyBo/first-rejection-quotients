"""Resume-safe serial benchmark, with exact policy trace checks outside timing."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'PROTOCOL.json').read_text())

def verify_lock():
    lock = json.loads((ROOT/'CODE_LOCK.json').read_text())
    for name, expected in lock['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Source lock mismatch: ' + name)
    return hashlib.sha256((ROOT/'CODE_LOCK.json').read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['pilot', 'formal'], required=True)
    args = parser.parse_args()
    lock_hash = verify_lock()
    output = ROOT/'results'/f'{args.stage.upper()}_INSTANCES.jsonl'
    done = {}
    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            key = (row['layout'], row['library'], row['seed'])
            if key in done or row['code_lock_sha256'] != lock_hash:
                raise RuntimeError('Invalid resume ledger')
            done[key] = row
    block = CFG['seed_blocks'][args.stage]
    orders = list(itertools.permutations(CFG['methods']))
    expected = len(CFG['layouts'])*len(CFG['libraries'])*block['n_per_layout']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with output.open('a') as sink:
        for li, layout in enumerate(CFG['layouts']):
            for j in range(block['n_per_layout']):
                seed = block['start'] + li*1000+j
                for ki, (library, gates) in enumerate(CFG['libraries'].items()):
                    if (layout, library, seed) in done:
                        continue
                    verify_lock()
                    order = orders[(j+li+ki) % len(orders)]
                    records = {}
                    with tempfile.TemporaryDirectory(prefix='scaling-', dir=ROOT/'results') as temp:
                        for method in order:
                            path = Path(temp)/(method+'.pkl')
                            p = subprocess.run([sys.executable, str(ROOT/'worker.py'), layout,
                                library, str(seed), method, str(path)], env=env,
                                capture_output=True, text=True)
                            if p.returncode:
                                raise RuntimeError(p.stdout+'\n'+p.stderr)
                            with path.open('rb') as src:
                                records[method] = pickle.load(src)
                    ref = records['direct']
                    checks = 0
                    for method in ('frtc', 'snapshot_memo_prekey'):
                        cur = records[method]
                        for field in ('values', 'traces', 'first', 'policy_steps'):
                            if cur[field] != ref[field]:
                                fail = {'layout':layout,'library':library,'seed':seed,
                                    'method':method,'field':field}
                                (ROOT/'results/FAILURE.json').write_text(json.dumps(fail, indent=2))
                                raise AssertionError(fail)
                        checks += len(ref['values'])
                    assert records['frtc']['transitions'] == records['snapshot_memo_prekey']['transitions']
                    row = {'layout':layout,'library':library,'seed':seed,'method_order':order,
                        'policy_count':len(ref['values']),'exact_policy_comparisons':checks,
                        'returns':ref['values'],'first_rejection':ref['first'],
                        'used_checkpoint_count':len({t for t in ref['first'].values() if t is not None}),
                        'methods':{m:{k:v for k,v in r.items() if k in
                            ('transitions','calls','snapshot_bytes','measurement')} for m,r in records.items()},
                        'code_lock_sha256':lock_hash}
                    sink.write(json.dumps(row,sort_keys=True)+'\n'); sink.flush(); os.fsync(sink.fileno())
                    done[(layout,library,seed)] = row
                    status = {'stage':args.stage,'completed':len(done),'expected':expected,
                        'state':'complete' if len(done)==expected else 'running',
                        'updated_unix':time.time(),'last_cell':[layout,library,seed]}
                    (ROOT/'results'/f'{args.stage.upper()}_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
                    print(json.dumps(status), flush=True)
                    del records, ref, cur

if __name__ == '__main__':
    main()
