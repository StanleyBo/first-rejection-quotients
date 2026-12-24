"""Complete exactness ledgers, with independent held-out audit outcomes."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import core as c

ROOT=Path(__file__).resolve().parent

def require_lock():
    for fn in ['CODE_LOCK.json','models/MODEL_LOCK.json']:
        lock=json.loads((ROOT/fn).read_text())
        for n,h in lock['sha256'].items():
            assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,(fn,n)
    return hashlib.sha256((ROOT/'CODE_LOCK.json').read_bytes()).hexdigest()

def one(seed):
    results={m:c.evaluate(seed,m) for m in c.CFG['methods']}
    ref=results['direct']
    for m in ['frtc','snapshot_memo']:
        for key in ['values','traces','first']:
            if results[m][key]!=ref[key]:raise AssertionError((seed,m,key))
    expected=c.H+len(c.CFG['fallbacks'])*sum(c.H-t for t in set(ref['first'].values()) if t is not None)
    assert results['frtc']['transitions']==results['snapshot_memo']['transitions']==expected
    return {'seed':seed,'values':ref['values'],'first':ref['first'],
        'exact_policy_comparisons':2*len(c.POLICIES),
        'counts':{m:{k:r[k] for k in ['transitions','calls','snapshot_bytes']} for m,r in results.items()}}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['pilot','selection','audit'],required=True)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    lock=require_lock();cfg=c.CFG['seed_blocks'][args.stage]
    path=ROOT/'results'/f'{args.stage.upper()}.jsonl';done={}
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line);assert r['seed'] not in done and r['code_lock_sha256']==lock;done[r['seed']]=r
    seeds=list(range(cfg['start'],cfg['start']+cfg['n']))
    assert set(done)<=set(seeds)
    todo=[s for s in seeds if s not in done]
    start=time.time()
    with path.open('a') as sink,mp.get_context('spawn').Pool(args.workers) as pool:
        for row in pool.imap(one,todo,chunksize=1):
            row['code_lock_sha256']=lock;sink.write(json.dumps(row,sort_keys=True)+'\n');sink.flush()
            done[row['seed']]=row
            status={'stage':args.stage,'completed':len(done),'expected':cfg['n'],
                    'state':'complete' if len(done)==cfg['n'] else 'running','elapsed_seconds':time.time()-start}
            (ROOT/'results'/f'{args.stage.upper()}_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
            if len(done)%16==0 or len(done)==cfg['n']:print(json.dumps(status),flush=True)
    require_lock()

if __name__=='__main__':main()
