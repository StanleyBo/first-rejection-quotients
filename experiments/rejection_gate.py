"""Controlled first-rejection experiment with the Racetrack transition law."""
from functools import lru_cache
from pathlib import Path
import json, random
import numpy as np
from race import bench,c

P=Path(__file__).resolve().parent
def evaluate(seed):
    track,stale,planner,fresh,hor=bench.prepare(seed)
    modes=c.protocol()['library']['fallbacks']
    prefix=random.Random(c.seed_of(seed,'execution'))
    state=track.start; cost=0.;collisions=0
    for t in range(5):
        assert not track.goal(state)
        state,sc=track.sample(state,c.raw_action(stale,planner,state),prefix)
        cost+=sc;collisions+=sc>1
    assert not track.goal(state)
    @lru_cache(None)
    def action(s,b):return c.fallback_action(b,track,fresh,s)
    @lru_cache(None)
    def kernel(s,b,z):return track.transitions(s,action(s,b),[.05,.40][z])
    def run(b,z,tape):
        rng=random.Random(tape);s=state;tot=cost
        for _ in range(5,hor):
            if track.goal(s):break
            choices=kernel(s,b,z);u=rng.random()
            idx=int(len(choices)==2 and u>choices[0][0])
            _,s,sc=choices[idx];tot+=sc
        return c.normalized_utility(c.finish(track,s,tot),track,hor)
    # Check the cached transition implementation against native sample() calls.
    for b in modes:
        for z in range(2):
            rg=random.Random(seed);s=state;tot=cost
            for _ in range(5,hor):
                if track.goal(s):break
                s,sc=track.sample(s,c.fallback_action(b,track,fresh,s),rg,p_fail=[.05,.40][z]);tot+=sc
            assert run(b,z,seed)==c.normalized_utility(c.finish(track,s,tot),track,hor)
    mu=np.array([[np.mean([run(b,z,c.seed_of(seed,'audit',d)) for d in range(512)]) for b in modes] for z in range(2)])
    result={}
    for name,pr in [('informative',.8),('control',.5)]:
        target=(1-pr)*mu[0]+pr*mu[1];marg=mu.mean(0)
        values={};high={}
        for arm in ['intact','conditional','marginal']:
            rg=random.Random(c.seed_of(seed,name,arm,'draw'));roll=[]
            zs=[]
            while len(roll)<128:
                z=int(rg.random()<.5)
                if arm=='intact':
                    if rg.random()>=[1-pr,pr][z]:continue
                elif arm=='conditional':z=int(rg.random()<pr)
                zs.append(z);d=len(roll)
                roll.append([run(b,z,c.seed_of(seed,name,arm,'plan',d)) for b in modes])
            values[arm]=np.mean(roll,axis=0).tolist();high[arm]=sum(zs)
        result[name]=dict(target=target.tolist(),marginal_reference=marg.tolist(),estimates=values,high=high)
    return dict(seed=seed,modes=modes,mode_means=mu.tolist(),**result)

def main():
    rows=[evaluate(s) for s in range(87021001,87021033)]
    out={}
    for name in ['informative','control']:
        targets=np.array([r[name]['target'] for r in rows]);margin=np.array([r[name]['marginal_reference'] for r in rows])
        delta=np.abs(margin-targets).mean(1)
        rng=np.random.default_rng(870205)
        boot=delta[rng.integers(32,size=(20000,32))].mean(1)
        block=dict(structural_mae=delta.mean(),interval=np.quantile(boot,[.025,.975]).tolist(),changed=int(np.sum(margin.argmax(1)!=targets.argmax(1))))
        for a in ['intact','conditional','marginal']:
            v=np.array([r[name]['estimates'][a] for r in rows])
            block[a]=dict(mae=np.abs(v-targets).mean(),high_rate=sum(r[name]['high'][a] for r in rows)/(32*128))
        out[name]=block
    (P/'rejection_gate_results.json').write_text(json.dumps(dict(summary=out,tracks=rows),indent=2))
    print(out)
if __name__=='__main__':main()
