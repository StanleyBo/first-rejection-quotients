"""Threshold-density and fallback-subset sweep on the original 32 tracks."""
import csv
import itertools
import json
import os
import random
import statistics as st
import sys
import time
import tracemalloc
from pathlib import Path
from unittest.mock import patch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / 'racetrack'))
import benchmark as bench

def run():
    config=bench.c.protocol()
    modes=config['library']['fallbacks']
    rows=[]
    for seed in range(20801001,20801033):
        data=bench.prepare(seed)
        for density in (3,5,9):
            gates=[dict(kind='risk',id=f'risk_{i}',risk=.2+(.65-.2)*i/(density-1)) for i in range(density)]
            reference=bench.evaluate(data,seed,gates,'direct')[0]
            settings=[s for size in range(1,4) for s in itertools.combinations(modes,size)]
            random.Random(seed+density).shuffle(settings)
            for subset in settings:
                with patch.object(bench.c,'protocol',return_value={'library':{'fallbacks':subset}}):
                    methods=['prefix_no_dedup','frtc','direct']
                    random.Random(f'{seed}:{density}:{subset}').shuffle(methods)
                    record=dict(seed=seed,gates=density,fallbacks='+'.join(subset),n=len(subset),policies=density*len(subset))
                    for method in methods:
                        tic=time.perf_counter()
                        values,steps,calls,checkpoints=bench.evaluate(data,seed,gates,method)
                        record[method+'_ms']=(time.perf_counter()-tic)*1000
                        assert values=={k:v for k,v in reference.items() if k[1] in subset}
                        record[method+'_steps']=steps
                        if method=='frtc':record.update(edges=calls,checkpoints=checkpoints)
                        if method=='prefix_no_dedup':record['rejecting']=calls
                    if seed<=20801004:
                        tracemalloc.start()
                        bench.evaluate(data,seed,gates,'frtc')
                        record['frtc_peak_python_bytes']=tracemalloc.get_traced_memory()[1]
                        tracemalloc.stop()
                    rows.append(record)
    with (OUT/'racetrack_rows.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for g,n in itertools.product((3,5,9),(1,2,3)):
        rr=[r for r in rows if r['gates']==g and r['n']==n]
        summary.append(dict(gates=g,n=n,tracks=32,subsets=len(rr)//32,
            ratio=sum(r['rejecting'] for r in rr)/sum(r['edges'] for r in rr),
            median_track_ratio=st.median(r['rejecting']/r['edges'] for r in rr if r['edges']),
            rejects=sum(r['rejecting'] for r in rr)/len(rr),edges=sum(r['edges'] for r in rr)/len(rr),
            checkpoints=sum(r['checkpoints'] for r in rr)/len(rr),mean_steps=st.mean(r['frtc_steps'] for r in rr),
            frtc_ms=st.median(r['frtc_ms'] for r in rr),direct_ms=st.median(r['direct_ms'] for r in rr),
            peak_python_bytes=st.median(r['frtc_peak_python_bytes'] for r in rr if 'frtc_peak_python_bytes' in r)))
    for g in (3,5,9):
        ratios=[r['ratio'] for r in summary if r['gates']==g]
        assert max(ratios)-min(ratios)<1e-12
    (OUT/'racetrack.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':run()
