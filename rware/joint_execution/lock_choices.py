"""Commit selections using selection data only, before opening audit outcomes."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import warehouse_core as w
from analyze import load,choose_uniform,choose_halving
from run import require_lock

ROOT=Path(__file__).resolve().parent

def main():
    require_lock(); output={}
    for layout in w.CFG['layouts']:
        records=load('selection',layout); output[layout]={}
        for library in w.CFG['libraries']:
            policies=sorted(records[0]['libraries'][library]['values'])
            values=np.array([[r['libraries'][library]['values'][p] for p in policies] for r in records])
            steps=np.array([[r['libraries'][library]['policy_steps'][p] for p in policies] for r in records])
            first=[r['libraries'][library]['first'] for r in records]
            costs={m:np.array([r['libraries'][library]['counts'][m]['transitions'] for r in records]) for m in w.CFG['methods']}
            size=w.CFG['selection']['instances_per_replicate']; rng=np.random.default_rng(929)
            orders=[rng.permutation(np.arange(j*size,(j+1)*size)).tolist() for j in range(w.CFG['selection']['replicates'])]
            output[layout][library]={}
            for budget in w.CFG['selection']['budgets']:
                entries={}
                for allocation in ('uniform','halving'):
                    for method in w.CFG['methods']:
                        selections=[]
                        for order in orders:
                            i,n,c=choose_halving(values,steps,order,budget,method,policies,first) if allocation=='halving' else choose_uniform(values,costs[method],order,budget)
                            selections.append(dict(policy=None if i is None else policies[i],instances=n,transitions=c))
                        entries[method+'_'+allocation]=selections
                output[layout][library][str(budget)]=entries
    path=ROOT/'results/SELECTION_CHOICES_LOCK.json'
    assert not path.exists(),'Refusing to overwrite frozen choices'
    payload=dict(created_utc=datetime.now(timezone.utc).isoformat(),choices=output,
        note='Produced from selection records only; this script never loads audit outcomes.',
        selection_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'results/selection').glob('*.json'))},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.write_text(json.dumps(payload,indent=2)+'\n')
    print('Selection choices locked without reading audit outcomes.')

if __name__=='__main__': main()
