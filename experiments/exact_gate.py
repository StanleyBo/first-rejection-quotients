"""Independent finite-horizon dynamic-programming check of the Monte Carlo reference."""
from functools import lru_cache
from pathlib import Path
import json,random
import numpy as np
from race import c,bench
P=Path(__file__).resolve().parent
def exact(seed):
    track,stale,planner,fresh,hor=bench.prepare(seed)
    s=track.start;prefix=0;rg=random.Random(c.seed_of(seed,'execution'))
    for _ in range(5):
        s,sc=track.sample(s,c.raw_action(stale,planner,s),rg);prefix+=sc
    @lru_cache(None)
    def options(s,b,z):
        return track.transitions(s,c.fallback_action(b,track,fresh,s),[.05,.4][z])
    @lru_cache(None)
    def value(s,t,b,z):
        if track.goal(s) or t==hor:return c.finish(track,s,0.)
        return sum(p*(sc+value(n,t+1,b,z)) for p,n,sc in options(s,b,z) if p)
    # Every step costs at most four and terminal cost at most 100+2*width.
    # Thus utility is affine on every achievable path and expectation commutes.
    v=np.array([[c.normalized_utility(prefix+value(s,5,b,z),track,hor) for b in c.protocol()['library']['fallbacks']] for z in range(2)])
    value.cache_clear();options.cache_clear()
    return v.tolist()
if __name__=='__main__':
    records=json.loads((P/'rejection_gate_results.json').read_text())['tracks']
    mu=np.array([exact(r['seed']) for r in records])
    report={}
    for n,pr in [('informative',.8),('control',.5)]:
        true=(1-pr)*mu[:,0]+pr*mu[:,1];prior=mu.mean(1)
        per=np.abs(prior-true).mean(1);rng=np.random.default_rng(870205)
        boot=per[rng.integers(32,size=(20000,32))].mean(1)
        picks=prior.argmax(1);best=true.argmax(1)
        out=dict(bias=per.mean(),interval=np.quantile(boot,[.025,.975]).tolist(),
            changed=int(sum(picks!=best)),decision_regret=(true.max(1)-true[np.arange(len(picks)),picks]).mean(),
            controller_signed=(prior-true).mean(0).tolist())
        for a in ['intact','conditional','marginal']:
            est=np.array([r[n]['estimates'][a] for r in records])
            out[a]=np.abs(est-true).mean()
        report[n]=out
    (P/'exact_gate_results.json').write_text(json.dumps(dict(summary=report,mu=mu.tolist(),seeds=[r['seed'] for r in records]),indent=2))
    print(report)
