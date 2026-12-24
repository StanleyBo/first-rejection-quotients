"""Frozen single-primary crossed-bootstrap inference and full budget curves."""
import json
from pathlib import Path
import numpy as np
import core as c
from collect import require_lock

ROOT=Path(__file__).resolve().parent

def load(stage):
    rows=sorted([json.loads(x) for x in (ROOT/f'results/{stage.upper()}.jsonl').read_text().splitlines()],key=lambda r:r['seed'])
    cfg=c.CFG['seed_blocks'][stage]
    assert [r['seed'] for r in rows]==list(range(cfg['start'],cfg['start']+cfg['n']))
    return rows

def main():
    require_lock()
    assert json.loads((ROOT/'results/LIVE_REPLAY_VALIDATION.json').read_text())['status']=='passed'
    selection=load('selection');audit=load('audit');pilot=load('pilot')
    choices=json.loads((ROOT/'results/CHOICES.json').read_text())
    cfg=c.CFG['selection'];nb=cfg['blocks'];na=len(audit)
    expected={(b,budget,a) for b in range(nb) for budget in cfg['budgets'] for a in cfg['allocations']}
    assert len(choices)==len(expected) and {(r['block'],r['budget'],r['allocation']) for r in choices}==expected
    av=np.array([[r['values'][p] for p in c.POLICIES] for r in audit]);pi={p:i for i,p in enumerate(c.POLICIES)}
    rng=np.random.default_rng(935)
    wb=rng.multinomial(nb,np.ones(nb)/nb,size=10000)/nb
    wa=rng.multinomial(na,np.ones(na)/na,size=10000)/na
    def estimate(diff):
        draws=np.einsum('bi,ij,bj->b',wb,diff,wa,optimize=True)
        return {'mean':float(diff.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist()}
    primary=np.zeros((nb,na));cells=[]
    for budget in cfg['budgets']:
        for allocation in cfg['allocations']:
            group=sorted([r for r in choices if r['budget']==budget and r['allocation']==allocation],key=lambda r:r['block'])
            diff=np.empty((nb,na))
            for i,r in enumerate(group):
                assert r['methods']['frtc']==r['methods']['snapshot_memo']
                f=pi[r['methods']['frtc']['selected']];d=pi[r['methods']['direct']['selected']]
                diff[i]=av[:,f]-av[:,d]
            primary+=diff/(len(cfg['budgets'])*len(cfg['allocations']))
            cell={'budget':budget,'allocation':allocation,'frtc_minus_direct':estimate(diff),'methods':{}}
            for m in c.CFG['methods']:
                means=[float(av[:,pi[r['methods'][m]['selected']]].mean()) for r in group]
                cell['methods'][m]={'audit_return_mean':float(np.mean(means)),
                    'mean_spent':float(np.mean([r['methods'][m]['spent'] for r in group])),
                    'mean_attempted_instances':float(np.mean([r['methods'][m]['attempted_rows'] for r in group])),
                    'pool_exhausted_blocks':sum(r['methods'][m]['pool_exhausted'] for r in group),
                    'chosen_policies':[r['methods'][m]['selected'] for r in group]}
            cells.append(cell)
    result=estimate(primary);result['practical_margin']=c.CFG['primary']['practical_margin'];result['success']=result['ci95'][0]>result['practical_margin']
    controllers={name:float(np.mean([r['values'][('accept|ppo131' if name=='advice' else 'reject|'+name)] for r in pilot])) for name in ['advice']+c.CFG['fallbacks']}
    allrows=selection+audit
    report={'primary':result,'selection_blocks':nb,'audit_instances':na,'cells':cells,
        'exact_comparisons_formal':sum(r['exact_policy_comparisons'] for r in allrows),
        'pilot_controller_returns':controllers,'pilot_n':len(pilot),
        'transition_totals':{m:sum(r['counts'][m]['transitions'] for r in allrows) for m in c.CFG['methods']},
        'scope':c.CFG['limitations']}
    (ROOT/'results/ANALYSIS.json').write_text(json.dumps(report,indent=2)+'\n')
    lo,hi=result['ci95']
    lines=['# Learned stochastic control and budgeted selection','',
        f"Formal exact trace/return comparisons: {report['exact_comparisons_formal']:,}, all passed.",
        f"Single primary contrast (FRTC minus direct audit return, averaged across all six budget/allocation cells): {result['mean']:.3f}, 95% crossed-bootstrap CI [{lo:.3f}, {hi:.3f}].",
        f"Prespecified practical-success criterion: lower bound > 20. Met: {result['success']}.",'',
        'Memoization and FRTC have identical costs, selected policies and audit outcomes.','',
        '| Budget | Allocation | FRTC - direct return | Pointwise 95% CI |',
        '|---:|---|---:|---|']
    for r in cells:
        d=r['frtc_minus_direct'];lo,hi=d['ci95'];lines.append(f"| {r['budget']} | {r['allocation']} | {d['mean']:.3f} | [{lo:.3f}, {hi:.3f}] |")
    lines+=['','All individual cells are descriptive. Six budget/allocation cells share 16 selection blocks and 256 paired audit instances; they are not independent replications.','',
        'The selection experiment uses causal transition-budget replay. Six genuinely budget-stopped live cases independently validate choices, costs and counts. This is not a wall-clock-budget selection trial.','',
        'Initial weak PPO development was retained; reward-only normalization and a fixed larger training budget were adopted before any pilot, selection or audit evaluation. All three revised training seeds were retained.','']+['- '+s for s in c.CFG['limitations']]
    (ROOT/'results/REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for ax,allocation in zip(axes,cfg['allocations']):
        group=[r for r in cells if r['allocation']==allocation];x=np.array([r['budget'] for r in group]);y=np.array([r['frtc_minus_direct']['mean'] for r in group]);ci=np.array([r['frtc_minus_direct']['ci95'] for r in group])
        ax.errorbar(x,y,yerr=np.maximum(0,np.vstack((y-ci[:,0],ci[:,1]-y))),fmt='o-',capsize=4)
        ax.set_xscale('log',base=2);ax.set_xticks(x,[f'{v//1000}k' for v in x]);ax.axhline(0,color='grey',ls='--');ax.axhline(20,color='#c18535',ls=':');ax.set_title(allocation.replace('_',' '));ax.set_xlabel('Transition budget');ax.set_ylabel('FRTC - direct audit return');ax.grid(alpha=.2)
    fig.savefig(ROOT/'results/selection_curves.pdf');fig.savefig(ROOT/'results/selection_curves.png',dpi=160)
    print(json.dumps({'primary':result,'formal_comparisons':report['exact_comparisons_formal']}))

if __name__=='__main__':main()
