"""Frozen descriptive analysis; full independent audit required, no seed selection."""
import json
from pathlib import Path
import numpy as np
import warehouse_core as w

ROOT=Path(__file__).resolve().parent

def load(stage,layout):
    records=[json.loads(p.read_text()) for p in sorted((ROOT/'results'/stage).glob(f'{layout}_*.json'))]
    cfg=w.CFG['seed_blocks'][stage]
    assert [r['seed'] for r in records]==list(range(cfg['start'],cfg['start']+cfg['n'])), (stage,layout,'incomplete')
    return records

def choose_uniform(values,costs,order,budget):
    used=[]; spent=0
    for i in order:
        if spent+costs[i]>budget: break
        used.append(i); spent+=costs[i]
    if not used: return None,0,0
    return int(np.argmax(values[used].mean(axis=0))),len(used),int(spent)

def choose_halving(values,steps,order,budget,method,policies,first):
    # Successive elimination from complete paired rounds; direct cost for each active arm.
    active=list(range(values.shape[1])); sums=np.zeros(values.shape[1]); counts=np.zeros(values.shape[1])
    spent=0; used=0; stage=1
    for i in order:
        if method=='direct':
            cost=sum(steps[i,j] for j in active)
        else:
            edges=[(first[i][policies[j].split('|')[0]],policies[j].split('|')[1]) for j in active
                   if first[i][policies[j].split('|')[0]] is not None]
            used_edges=edges if method=='prefix_no_dedup' else set(edges)
            cost=w.CFG['horizon']+sum(w.CFG['horizon']-t for t,b in used_edges)
        if spent+cost>budget: break
        spent+=cost; used+=1; sums[active]+=values[i,active]; counts[active]+=1
        if used>=stage and len(active)>1:
            active=sorted(active,key=lambda j:(-sums[j]/counts[j],j))[:(len(active)+1)//2]
            stage*=2
    if not used: return None,0,0
    best=min(active,key=lambda j:(-sums[j]/counts[j],j))
    return int(best),used,int(spent)

def main():
    from run import require_lock
    require_lock(); output={}; total_checks=0
    for layout in w.CFG['layouts']:
        selection=load('selection',layout); audit=load('audit',layout)
        output[layout]={}
        for library in w.CFG['libraries']:
            policies=sorted(selection[0]['libraries'][library]['values'])
            vals=np.array([[r['libraries'][library]['values'][p] for p in policies] for r in selection])
            av=np.array([[r['libraries'][library]['values'][p] for p in policies] for r in audit])
            means=av.mean(axis=0); oracle=int(np.argmax(means)); costs={}
            for method in w.CFG['methods']:
                costs[method]=np.array([r['libraries'][library]['counts'][method]['transitions'] for r in selection])
            steps=np.array([[r['libraries'][library]['policy_steps'][p] for p in policies] for r in selection])
            budget_results={}
            rng=np.random.default_rng(w.CFG['selection']['replicate_seed'])
            size=w.CFG['selection']['instances_per_replicate']
            assert len(selection)==size*w.CFG['selection']['replicates']
            orders=[rng.permutation(np.arange(j*size,(j+1)*size)).tolist()
                    for j in range(w.CFG['selection']['replicates'])]
            first=[r['libraries'][library]['first'] for r in selection]
            for budget in w.CFG['selection']['budgets']:
                entries={}
                for allocation in ('uniform','halving'):
                  for method in w.CFG['methods']:
                    rows=[]
                    for order in orders:
                        chosen,n,spent=choose_halving(vals,steps,order,budget,method,policies,first) if allocation=='halving' else choose_uniform(vals,costs[method],order,budget)
                        rows.append(dict(policy=policies[chosen] if chosen is not None else None,
                            instances=n,transitions=spent,regret=float(means[oracle]-means[chosen]) if chosen is not None else None))
                    valid=[r for r in rows if r['regret'] is not None]
                    entries[method+'_'+allocation]=dict(mean_audit_regret=float(np.mean([r['regret'] for r in valid])) if valid else None,
                        epsilon_optimal_fraction=float(np.mean([r['regret']<=w.CFG['selection']['epsilon_deliveries'] for r in valid])) if valid else None,
                        mean_instances=float(np.mean([r['instances'] for r in rows])),replicates=rows)
                for allocation in ('uniform','halving'):
                    assert entries['snapshot_memo_prekey_'+allocation]==entries['frtc_'+allocation], 'Equal costs must give equal selection'
                budget_results[str(budget)]=entries
            all_records=selection+audit
            total_checks+=sum(r['libraries'][library]['exact_policy_checks'] for r in all_records)
            out=dict(n_selection=len(selection),n_audit=len(audit),policies=policies,
                audit_oracle=policies[oracle],audit_oracle_mean=float(means[oracle]),
                audit_policy_means=dict(zip(policies,means.tolist())),
                total_transitions={m:sum(r['libraries'][library]['counts'][m]['transitions'] for r in all_records) for m in w.CFG['methods']},
                budget_results=budget_results,
                mean_unique_rejections=float(np.mean([len(set(t for t in r['libraries'][library]['first'].values() if t is not None)) for r in all_records])))
            # Bootstrap independent audit instances for uncertainty in the best fixed-policy mean.
            rng=np.random.default_rng(931); idx=rng.integers(0,len(audit),(5000,len(audit)))
            out['fixed_audit_oracle_mean_bootstrap_ci']=np.percentile(av[idx,oracle].mean(axis=1),[2.5,97.5]).tolist()
            out['oracle_ci_caveat']='Conditional on the empirically selected audit oracle; does not correct winner selection.'
            output[layout][library]=out
    payload=dict(exact_policy_checks=total_checks,results=output,
        limitations=['Eight selection blocks are independent; they share an independent audit set.',
            'Audit oracle is empirical; zero audit regret is not population optimality.',
            'Budget curves use recorded exact transition ledgers, not additional online wall-clock trials.',
            'No positive-result filtering; both libraries and layouts included.'])
    (ROOT/'results/ANALYSIS.json').write_text(json.dumps(payload,indent=2)+'\n')
    print('Analysis complete:',total_checks,'exact checks')
    for layout,libs in output.items():
        for lib,r in libs.items(): print(layout,lib,r['total_transitions'],r['audit_oracle'],r['audit_oracle_mean'])

if __name__=='__main__': main()
