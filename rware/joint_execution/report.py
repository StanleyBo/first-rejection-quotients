"""Complete-case reports and plots; analysis provenance is explicit."""
import hashlib
import json
import statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warehouse_core as w
from run import require_lock
from analyze import load

ROOT=Path(__file__).resolve().parent

def main():
    require_lock()
    analysis=json.loads((ROOT/'results/ANALYSIS.json').read_text())
    choices=json.loads((ROOT/'results/SELECTION_CHOICES_LOCK.json').read_text())['choices']
    for layout,libs in analysis['results'].items():
        for library,r in libs.items():
            for budget,methods in r['budget_results'].items():
                for method,entry in methods.items():
                    assert [{k:row[k] for k in ('policy','instances','transitions')} for row in entry['replicates']]==choices[layout][library][budget][method]
    intervals={}; timing={}
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,constrained_layout=True)
    for li,layout in enumerate(w.CFG['layouts']):
        audit=load('audit',layout)
        for gi,library in enumerate(w.CFG['libraries']):
            result=analysis['results'][layout][library]; policies=result['policies']
            av=np.array([[r['libraries'][library]['values'][p] for p in policies] for r in audit])
            budgets=sorted(map(int,result['budget_results']))
            ax=axes[li,gi]
            for method,label,style in [('direct_uniform','Direct, uniform','--'),
                    ('frtc_uniform','Shared (memo = FRTC), uniform','-'),
                    ('direct_halving','Direct, halving',':'),
                    ('frtc_halving','Shared (memo = FRTC), halving','-.')]:
                ys=[result['budget_results'][str(b)][method]['mean_audit_regret'] for b in budgets]
                ax.plot(budgets,ys,style,marker='o',markersize=3,label=label)
            ax.set_title(layout+' / '+library); ax.set_xscale('log',base=2)
            ax.set_xlabel('Joint environment-step budget')
            ax.set_ylabel('Mean empirical audit regret (deliveries)'); ax.grid(alpha=.2)
            if li==0 and gi==0: ax.legend(fontsize=7)
            key=layout+'/'+library; intervals[key]={}
            for b in budgets:
                entries=result['budget_results'][str(b)]; intervals[key][str(b)]={}
                for allocation in ('uniform','halving'):
                    rows_a=entries['frtc_'+allocation]['replicates']
                    rows_b=entries['direct_'+allocation]['replicates']
                    assert all(r['policy'] is not None for r in rows_a+rows_b)
                    ia=[policies.index(r['policy']) for r in rows_a]
                    ib=[policies.index(r['policy']) for r in rows_b]
                    delta=(av[:,ia]-av[:,ib]).T
                    rng=np.random.default_rng(931)
                    dist=[]
                    for _ in range(5000):
                        ii=rng.integers(0,len(ia),len(ia))
                        jj=rng.integers(0,len(audit),len(audit))
                        dist.append(float(delta[np.ix_(ii,jj)].mean()))
                    intervals[key][str(b)][allocation]=dict(mean=float(delta.mean()),
                        pointwise_95ci=np.percentile(dist,[2.5,97.5]).tolist(),
                        selection_blocks=len(ia),audit_instances=len(audit))
    fig.savefig(ROOT/'results/budget_curves.pdf'); fig.savefig(ROOT/'results/budget_curves.png',dpi=160)
    plt.close(fig)
    tpaths=list((ROOT/'results/timing').glob('*.json'))
    expected=len(w.CFG['layouts'])*w.CFG['seed_blocks']['timing']['n']*len(w.CFG['libraries'])*len(w.CFG['methods'])*w.CFG['timing']['repeats']
    if len(tpaths)==expected:
        records=[json.loads(p.read_text()) for p in tpaths]
        for layout in w.CFG['layouts']:
            timing[layout]={}
            for library in w.CFG['libraries']:
                rr=[r for r in records if r['layout']==layout and r['library']==library]
                seeds=sorted({r['seed'] for r in rr}); per={}
                for seed in seeds:
                    group=[r for r in rr if r['seed']==seed]
                    assert all(r['values']==group[0]['values'] for r in group)
                for method in w.CFG['methods']:
                    per[method]=np.array([statistics.median(r['seconds'] for r in rr if r['seed']==seed and r['method']==method) for seed in seeds])
                timing[layout][library]={}
                for method in w.CFG['methods']:
                    ratios=per[method]/per['frtc']; rng=np.random.default_rng(931)
                    dist=np.median(ratios[rng.integers(0,len(seeds),(5000,len(seeds)))],axis=1)
                    timing[layout][library][method]=dict(median_seconds=float(np.median(per[method])),
                        median_ratio_to_frtc=float(np.median(ratios)),
                        ratio_95ci=np.percentile(dist,[2.5,97.5]).tolist(),
                        median_peak_rss_kib=float(np.median([r['peak_rss_kib'] for r in rr if r['method']==method])))
    payload=dict(paired_audit_value_contrasts=intervals,timing=timing,
        timing_complete=len(tpaths)==expected,timing_records=len(tpaths),timing_expected=expected,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interpretation='Pointwise descriptive uncertainty; no cherry-picked significant-budget claim.')
    (ROOT/'results/INFERENCE.json').write_text(json.dumps(payload,indent=2)+'\n')
    lines=['# RWARE experiment report','',f"Full semantic equality checks: {analysis['exact_policy_checks']:,}.",'',
           '## All-layout, all-library transition totals','',
           '| Layout | Library | Direct | No-dedup | Memo | FRTC | Direct/FRTC |',
           '|---|---|---:|---:|---:|---:|---:|']
    for layout,libs in analysis['results'].items():
        for library,r in libs.items():
            t=r['total_transitions']; lines.append(f"| {layout} | {library} | {t['direct']} | {t['prefix_no_dedup']} | {t['snapshot_memo_prekey']} | {t['frtc']} | {t['direct']/t['frtc']:.3f} |")
    lines+=['','## Budgeted selection','',
        'Eight disjoint 32-instance selection blocks per layout and 128 independent audit instances. ',
        'Memo and FRTC select the same policies under both allocation methods. ',
        'See budget_curves.pdf and ANALYSIS.json for all budgets; INFERENCE.json has crossed-bootstrap intervals. ',
        'Regret is relative to an empirical audit oracle, not the unknown population optimum.','',
        f"Timing complete: {len(tpaths)==expected} ({len(tpaths)}/{expected} isolated runs).",'',
        '## Scope','',
        'Two small RWARE layouts, centralized heuristic controllers and full-state monitoring. ',
        'No claim of production-scale robotics, decentralized performance, learned-policy diversity, ',
        'a new theorem, or superiority over correct memoization follows from these results. ',
        'The source-lock, protocol amendment and separately dated inference plan preserve provenance.']
    (ROOT/'results/REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Reports written. Timing complete:',len(tpaths)==expected)

if __name__=='__main__': main()
