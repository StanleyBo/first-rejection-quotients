import csv, json, random, sys, types
from dataclasses import replace
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent/'racetrack'))
if sys.platform=='win32':
    # The original CLI imports resource for RSS logging; the evaluator does not use it.
    sys.modules.setdefault('resource', types.ModuleType('resource'))
import benchmark as bench
c=bench.c

def main():
    cfg=c.protocol()
    modes=cfg['library']['fallbacks']
    gates=c.gate_specs(cfg)
    libraries=[random.Random(8211000+i).sample(gates,8) for i in range(8)]
    rows=[]; shifts=[]
    for seed in range(82051001,82051033):
        data=bench.prepare(seed)
        for i,lib in enumerate(libraries):
            direct,dt,_,_=bench.evaluate(data,seed,lib,'direct')
            f,ft,calls,k=bench.evaluate(data,seed,lib,'frtc')
            m,mt,mc,_=bench.evaluate(data,seed,lib,'snapshot_memo')
            duplicate,_,rejects,_=bench.evaluate(data,seed,lib,'prefix_no_dedup')
            assert direct==f==m==duplicate and (ft,calls)==(mt,mc)
            rows.append(dict(seed=seed,library=i,policies=len(f),rejects=rejects,edges=calls,
                             distinct=k,frtc_steps=ft,direct_steps=dt))
        track,stale,planner,fresh,hor=data
        rng=random.Random(c.seed_of(seed,'execution')); state=track.start; cost=0.; collisions=0
        for t in range(5):
            assert not track.goal(state)
            prev=rng.getstate()
            a=c.raw_action(stale,planner,state)
            state,sc=track.sample(state,a,rng); cost+=sc;collisions+=int(sc>1)
        if track.goal(state):continue
        snap=c.Snapshot(state,5,cost,collisions,rng.getstate())
        outs=[[c.continue_fallback(track,fresh,s,b,hor) for b in modes] for s in [snap,replace(snap,rng_state=prev)]]
        u,v=np.array([[o['utility'] for o in row] for row in outs])
        si,sj=np.triu_indices(len(u),1)
        signs=np.sign(u[si]-u[sj])*np.sign(v[si]-v[sj])
        shifts.append(dict(seed=seed,full=u.tolist(),stale=v.tolist(),nonidentical=int(np.sum(u!=v)),
                reversals=int(sum(signs<0)),tie_in_either=int(sum(signs==0)),flip=int(u.argmax()!=v.argmax()),
                regret=float(u.max()-u[v.argmax()])))
    def store(name,obj):(P/name).write_text(json.dumps(obj,indent=2))
    ratios=[sum(r['rejects'] for r in rows if r['library']==i)/sum(r['edges'] for r in rows if r['library']==i) for i in range(8)]
    summary=dict(ratios=ratios,policies=sum(r['policies'] for r in rows),n=len(shifts),
        changed=sum(r['nonidentical'] for r in shifts),strict=sum(r['reversals'] for r in shifts),
        tied=sum(r['tie_in_either'] for r in shifts),choices=sum(r['flip'] for r in shifts),positive_loss=sum(r['regret']>0 for r in shifts),
        loss=np.mean([r['regret'] for r in shifts]))
    store('race_results.json',dict(summary=summary,libraries=libraries,tracks=rows,shift=shifts))
    print(summary)
if __name__=='__main__':main()
