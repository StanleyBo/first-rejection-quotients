"""Pilot, locked formal equality/cost run, and isolated timing experiments."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import pickle
import platform
import resource
import time
from datetime import datetime,timezone
from pathlib import Path
import warehouse_core as w

ROOT=Path(__file__).resolve().parent

def sources():
    files=[ROOT/'PROTOCOL.json',ROOT/'warehouse_core.py',ROOT/'run.py',ROOT/'analyze.py']
    files+=sorted((ROOT/'vendor/rware').rglob('*.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def require_lock():
    lock=json.loads((ROOT/'CODE_LOCK.json').read_text())
    assert lock['source_sha256']==sources(), 'Code/protocol changed after lock'
    return lock

def one(job):
    stage,layout,seed=job
    initial=w.make_context(layout,seed); libraries={}; started=time.perf_counter()
    before=pickle.dumps(initial,protocol=5); w.features(initial)
    assert before==pickle.dumps(initial,protocol=5),'Gate scoring mutated state'
    for library,gates in w.CFG['libraries'].items():
        reference=w.evaluate(initial,gates,'direct'); counts={}
        for method in w.CFG['methods']:
            tic=time.perf_counter()
            out=reference if method=='direct' else w.evaluate(initial,gates,method)
            for policy,trace in reference['traces'].items():
                assert out['values'][policy]==reference['values'][policy],(layout,seed,method,policy,'return')
                assert out['traces'][policy]==trace,(layout,seed,method,policy,'trace')
            counts[method]={k:out[k] for k in ('transitions','calls','snapshot_bytes')}
            # Formal timings are diagnostics, not the isolated timing endpoint.
            if method!='direct': counts[method]['diagnostic_seconds']=time.perf_counter()-tic
        assert counts['snapshot_memo_prekey']['transitions']==counts['frtc']['transitions']
        assert counts['snapshot_memo_prekey']['calls']==counts['frtc']['calls']
        libraries[library]=dict(values=reference['values'],counts=counts,first=reference['first'],
            policy_steps=reference['policy_steps'],
            trace_sha256={p:hashlib.sha256(pickle.dumps(t,protocol=5)).hexdigest()
                          for p,t in reference['traces'].items()},
            exact_policy_checks=len(reference['values'])*len(w.CFG['methods']))
    return dict(stage=stage,layout=layout,seed=seed,libraries=libraries,
        source_sha256=sources(),
        seconds=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def isolated_timing(job):
    layout,seed,library,method,repeat=job
    initial=w.make_context(layout,seed)
    rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tic=time.perf_counter(); out=w.evaluate(initial,w.CFG['libraries'][library],method)
    seconds=time.perf_counter()-tic
    return dict(layout=layout,seed=seed,library=library,method=method,repeat=repeat,
        seconds=seconds,transitions=out['transitions'],calls=out['calls'],
        snapshot_bytes=out['snapshot_bytes'],peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        initial_peak_rss_kib=rss0,values=out['values'])

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['pilot','lock','formal','timing'])
    p.add_argument('--workers',type=int,default=4); a=p.parse_args()
    (ROOT/'results').mkdir(exist_ok=True)
    if a.stage=='lock':
        if (ROOT/'CODE_LOCK.json').exists():
            require_lock(); print('Existing lock verified'); return
        assert len(list((ROOT/'results/pilot').glob('*.json')))==4,'Pilot incomplete'
        (ROOT/'CODE_LOCK.json').write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),
            source_sha256=sources(),python=platform.python_version(),platform=platform.platform(),
            protocol_note='design fixed before pilot; code frozen after passing pilot'),indent=2)+'\n')
        print('CODE LOCK WRITTEN'); return
    if a.stage!='pilot': require_lock()
    if a.stage=='timing':
        import random
        outdir=ROOT/'results/timing'; outdir.mkdir(exist_ok=True)
        cfg=w.CFG['seed_blocks']['timing']; jobs=[]
        for layout in w.CFG['layouts']:
            for seed in range(cfg['start'],cfg['start']+cfg['n']):
                for library in w.CFG['libraries']:
                    for repeat in range(w.CFG['timing']['repeats']):
                        methods=list(w.CFG['methods'])
                        random.Random(w.seed_of(seed,layout,library,repeat,930)).shuffle(methods)
                        jobs.extend((layout,seed,library,m,repeat) for m in methods)
        for i,job in enumerate(jobs):
            path=outdir/('_'.join(map(str,job))+'.json')
            if path.exists(): continue
            # A brand-new process for each method/repetition; no concurrent timing jobs.
            with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool:
                result=pool.submit(isolated_timing,job).result()
            path.write_text(json.dumps(result)+'\n')
            if i%16==0: print(f'timing {i+1}/{len(jobs)}',flush=True)
        return
    stages=['pilot'] if a.stage=='pilot' else ['selection','audit']
    jobs=[]
    for stage in stages:
        cfg=w.CFG['seed_blocks'][stage]; outdir=ROOT/'results'/stage; outdir.mkdir(exist_ok=True)
        for layout in w.CFG['layouts']:
            for seed in range(cfg['start'],cfg['start']+cfg['n']):
                if not (outdir/f'{layout}_{seed}.json').exists(): jobs.append((stage,layout,seed))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        pending={pool.submit(one,job):job for job in jobs}
        for i,f in enumerate(concurrent.futures.as_completed(pending)):
            job=pending[f]; result=f.result()
            path=ROOT/'results'/job[0]/f'{job[1]}_{job[2]}.json'
            path.write_text(json.dumps(result)+'\n')
            print(f'{a.stage} {i+1}/{len(jobs)} {job}: {result["seconds"]:.2f}s',flush=True)

if __name__=='__main__': main()
