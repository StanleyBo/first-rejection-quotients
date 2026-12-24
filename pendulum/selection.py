"""Budget-causal replay and truly budget-stopped live validation."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import core as c
from collect import require_lock

ROOT=Path(__file__).resolve().parent

def pay(budget,cost):
    remaining=budget.limit-budget.spent
    budget.spent+=min(remaining,cost)
    return remaining>=cost

def replay_row(row,active,method,budget,order):
    available={}
    if method=='direct':
        for p in order:
            if p not in active:continue
            if not pay(budget,c.H):return available
            available[p]=row['values'][p]
    else:
        if not pay(budget,c.H):return available
        first=row['first'];cache=set()
        for p in order:
            if p in active and first[p.split('|')[0]] is None:available[p]=row['values'][p]
        for p in order:
            if p not in active or p in available:continue
            g,f=p.split('|');t=first[g];key=(t,f)
            if key not in cache:
                if not pay(budget,c.H-t):return available
                cache.add(key)
            # All policies on a completed cached trajectory have completed values.
            for q in order:
                qg,qf=q.split('|')
                if q in active and first[qg]==t and qf==f:available[q]=row['values'][q]
    return available

def choose(rows,method,allocation,limit,live=False):
    active=set(c.POLICIES);sums={p:0. for p in active};counts={p:0 for p in active}
    idx=0;spent=0;complete=0;phases=[]
    rounds=1 if allocation=='uniform_anytime' else math.ceil(math.log2(len(active)))
    for phase in range(rounds):
        budget=c.Budget(limit//rounds)
        phase_rows=0
        while idx<len(rows) and budget.spent<budget.limit:
            row=rows[idx];order=np.random.default_rng(row['seed']+935).permutation(c.POLICIES).tolist()
            out=c.live_row(row['seed'],active,method,budget,order) if live else replay_row(row,active,method,budget,order)
            for p,value in out.items():sums[p]+=value;counts[p]+=1
            complete+=len(out)==len(active);idx+=1;phase_rows+=1
        spent+=budget.spent
        ranked=sorted(active,key=lambda p:(-sums[p]/counts[p] if counts[p] else float('inf'),p))
        phases.append({'phase':phase,'active':len(active),'spent':budget.spent,'attempted_rows':phase_rows})
        if allocation=='successive_halving':active=set(ranked[:math.ceil(len(active)/2)])
        if idx==len(rows):break
    assert spent<=limit
    selected=min(active,key=lambda p:(-sums[p]/counts[p] if counts[p] else float('inf'),p))
    return {'selected':selected,'spent':spent,'counts':counts,'complete_rows':complete,
            'attempted_rows':idx,'pool_exhausted':idx==len(rows),'phases':phases}

def load_selection():
    rows=sorted([json.loads(x) for x in (ROOT/'results/SELECTION.jsonl').read_text().splitlines()],key=lambda r:r['seed'])
    cfg=c.CFG['seed_blocks']['selection']
    assert [r['seed'] for r in rows]==list(range(cfg['start'],cfg['start']+cfg['n']))
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--live-validate',action='store_true');args=parser.parse_args()
    require_lock();rows=load_selection();cfg=c.CFG['selection'];outputs=[]
    if args.live_validate:
        block=rows[:cfg['instances_per_block']]
        for allocation in cfg['allocations']:
            for method in c.CFG['methods']:
                expected=choose(block,method,allocation,cfg['budgets'][0])
                actual=choose(block,method,allocation,cfg['budgets'][0],live=True)
                assert expected==actual,(allocation,method,expected,actual)
                outputs.append({'allocation':allocation,'method':method,'budget':cfg['budgets'][0],'identical':True,'selected':actual['selected'],'spent':actual['spent']})
                print(json.dumps(outputs[-1]),flush=True)
        (ROOT/'results/LIVE_REPLAY_VALIDATION.json').write_text(json.dumps({'status':'passed','checks':outputs},indent=2)+'\n')
        return
    for b in range(cfg['blocks']):
        n=cfg['instances_per_block'];block=rows[b*n:(b+1)*n]
        for budget in cfg['budgets']:
            for allocation in cfg['allocations']:
                methods={m:choose(block,m,allocation,budget) for m in c.CFG['methods']}
                assert methods['frtc']==methods['snapshot_memo']
                outputs.append({'block':b,'budget':budget,'allocation':allocation,'methods':methods})
    (ROOT/'results/CHOICES.json').write_text(json.dumps(outputs,indent=2)+'\n')
    print(json.dumps({'paired_cells':len(outputs),'selections':3*len(outputs),'memo_frtc_identical':True}))

if __name__=='__main__':main()
