"""Isolated serial learned-evaluator wall time; separate from transition budgets."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import gc
import resource
import core as c
from collect import require_lock
ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');parser.add_argument('--seed',type=int);parser.add_argument('--method');args=parser.parse_args()
    require_lock()
    if args.worker:
        c.evaluate(21039001,args.method);gc.collect()
        start=c.initial(args.seed)
        t=time.perf_counter();out=c.evaluate(args.seed,args.method,start);seconds=time.perf_counter()-t
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        h=hashlib.sha256(repr([out['traces'][p] for p in c.POLICIES]).encode()).hexdigest()
        print(json.dumps({'seed':args.seed,'method':args.method,'seconds':seconds,'peak_rss_kib':rss,'trace_sha256':h,'transitions':out['transitions']}));return
    orders=list(itertools.permutations(c.CFG['methods']));rows=[];cfg=c.CFG['seed_blocks']['timing']
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for i,seed in enumerate(range(cfg['start'],cfg['start']+cfg['n'])):
        group=[]
        for method in orders[i%len(orders)]:
            p=subprocess.run([sys.executable,str(Path(__file__)),'--worker','--seed',str(seed),'--method',method],capture_output=True,text=True,env=env,check=True)
            group.append(json.loads(p.stdout))
        assert len({r['trace_sha256'] for r in group})==1
        rows.extend(group)
        (ROOT/'results/TIMING.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps({'timing_seeds_completed':i+1,'expected':cfg['n']}),flush=True)

if __name__=='__main__':main()
