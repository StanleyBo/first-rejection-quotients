"""Independent development seed: exactness and hard budget boundaries, no tuning."""
import json
import pickle
from pathlib import Path
import numpy as np
import core as c
from selection import replay_row

ROOT=Path(__file__).resolve().parent
seed=21090001
results={m:c.evaluate(seed,m) for m in c.CFG['methods']}
for m in c.CFG['methods']:
    assert results[m]['values']==results['direct']['values']
    assert results[m]['traces']==results['direct']['traces']
row={'seed':seed,'first':results['direct']['first'],'values':results['direct']['values']}
order=np.random.default_rng(seed+935).permutation(c.POLICIES).tolist()
checks=[]
for m in c.CFG['methods']:
    for limit in [0,199,200,201,1000,7200]:
        a=c.Budget(limit);b=c.Budget(limit)
        expected=replay_row(row,set(c.POLICIES),m,a,order)
        actual=c.live_row(seed,set(c.POLICIES),m,b,order)
        assert actual==expected and a.spent==b.spent<=limit,(m,limit)
        checks.append({'method':m,'limit':limit,'spent':a.spent,'completed_policies':len(actual)})
ctx=c.initial(seed)
for _ in range(7):c.advance(ctx,'advice')
snap=pickle.dumps(ctx,protocol=5)
truth=c.suffix(snap,'ppo131')
assert c.suffix(snap,'ppo131')==truth
broken=pickle.loads(snap);broken.rng=np.random.default_rng(999)
assert c.suffix(pickle.dumps(broken,protocol=5),'ppo131')[1]!=truth[1]
report={'seed':seed,'exactness':True,'budget_boundary_checks':checks,
        'full_rng_restore_exact':True,'omitting_policy_rng_breaks_trace':True,
        'scope':'Development checks only; seed excluded from pilot/selection/audit/timing; no policy-value tuning.'}
(ROOT/'results/DEVELOPMENT_TESTS.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':'passed','boundary_checks':len(checks),'model_rng_counterexample':True}))
