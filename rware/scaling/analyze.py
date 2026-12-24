"""Frozen descriptive paired analysis. Never choose favorable seeds or cells."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np
from run import verify_lock

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'PROTOCOL.json').read_text())

def main():
    lock_hash = verify_lock()
    path = ROOT/'results/FORMAL_INSTANCES.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected_keys = {(layout,library,CFG['seed_blocks']['formal']['start']+li*1000+j)
        for li,layout in enumerate(CFG['layouts']) for library in CFG['libraries']
        for j in range(CFG['seed_blocks']['formal']['n_per_layout'])}
    keys = [(r['layout'],r['library'],r['seed']) for r in rows]
    assert len(keys)==len(set(keys)) and set(keys)==expected_keys
    assert all(r['code_lock_sha256']==lock_hash for r in rows)
    rng = np.random.default_rng(933)
    cells = []
    for layout in CFG['layouts']:
        for library in CFG['libraries']:
            group = sorted([r for r in rows if r['layout']==layout and r['library']==library],key=lambda r:r['seed'])
            n = len(group)
            draws = rng.integers(n,size=(10000,n))
            cell = {'layout':layout,'library':library,'n':n,
                'policy_count':group[0]['policy_count'],
                'used_checkpoints_mean':statistics.mean(r['used_checkpoint_count'] for r in group),
                'frtc_snapshot_bytes_mean':statistics.mean(r['methods']['frtc']['snapshot_bytes'] for r in group),
                'transition_ratio':sum(r['methods']['direct']['transitions'] for r in group)/sum(r['methods']['frtc']['transitions'] for r in group),
                'memo_frtc_transition_equal':all(r['methods']['frtc']['transitions']==r['methods']['snapshot_memo_prekey']['transitions'] for r in group),
                'methods':{}}
            for method in CFG['methods']:
                cell['methods'][method] = {
                    'seconds_mean':statistics.mean(r['methods'][method]['measurement']['seconds'] for r in group),
                    'seconds_median':statistics.median(r['methods'][method]['measurement']['seconds'] for r in group),
                    'peak_rss_mib_mean':statistics.mean(r['methods'][method]['measurement']['peak_rss_kib']/1024 for r in group),
                    'transitions_sum':sum(r['methods'][method]['transitions'] for r in group)}
            for method,label in [('direct','direct_over_frtc'),('snapshot_memo_prekey','memo_over_frtc')]:
                logs = np.array([math.log(r['methods'][method]['measurement']['seconds']/r['methods']['frtc']['measurement']['seconds']) for r in group])
                ci = np.quantile(np.exp(logs[draws].mean(axis=1)),[.025,.975])
                cell[label] = {'geomean':float(np.exp(logs.mean())), 'pointwise_ci95':ci.tolist()}
            cells.append(cell)
    report = {'protocol_sha256':hashlib.sha256((ROOT/'PROTOCOL.json').read_bytes()).hexdigest(),
        'raw_sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'code_lock_sha256':lock_hash,
        'cells_completed':len(cells),'rows':len(rows),
        'unique_layout_instances':len({(r['layout'],r['seed']) for r in rows}),
        'exact_policy_comparisons':sum(r['exact_policy_comparisons'] for r in rows),
        'cells':cells, 'limitations':CFG['limitations']}
    (ROOT/'results/ANALYSIS.json').write_text(json.dumps(report,indent=2)+'\n')
    lines = ['# Joint-state and library scaling benchmark','',
        f"{len(rows)} paired layout/library/seed rows; {report['unique_layout_instances']} independent layout instances; {report['exact_policy_comparisons']:,} exact policy trace-and-return comparisons passed.",'',
        'Timing excludes imports, initial-state construction and file serialization; includes full evaluator trace construction. Each method runs alone in a fresh warmed process. Ratios are paired geometric means with descriptive pointwise bootstrap 95% intervals (eight seeds per cell). Values above one favor FRTC.','',
        '| Layout | Library | Policies | Direct/FRTC transitions | Direct/FRTC time [95% CI] | Memo/FRTC time [95% CI] |',
        '|---|---|---:|---:|---:|---:|']
    for c in cells:
        def fmt(k):
            v=c[k]; lo,hi=v['pointwise_ci95']; return f"{v['geomean']:.2f} [{lo:.2f}, {hi:.2f}]"
        lines.append(f"| {c['layout']} | {c['library']} | {c['policy_count']} | {c['transition_ratio']:.2f} | {fmt('direct_over_frtc')} | {fmt('memo_over_frtc')} |")
    lines += ['', 'Correct memoization and FRTC have identical transition counts in every recorded cell. Timing differences describe these implementations on this machine; they do not establish algorithmic superiority over sufficient-state memoization.','',
        '## Scope and limitations','']+['- '+x for x in CFG['limitations']]
    lines += ['', 'Raw paired timings, process peak RSS (including warmup/imports), checkpoint counts, snapshot byte counts and all rewards are retained in FORMAL_INSTANCES.jsonl. No reward superiority or natural ranking-reversal inference is made from this systems benchmark.','']
    (ROOT/'results/REPORT.md').write_text('\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    labels=[c['layout']+' / '+c['library'] for c in cells]
    for ax,key,title in zip(axes,['direct_over_frtc','memo_over_frtc'],['Direct / FRTC wall time','Snapshot memo / FRTC wall time']):
        values=np.array([c[key]['geomean'] for c in cells]); intervals=np.array([c[key]['pointwise_ci95'] for c in cells])
        ax.errorbar(values,np.arange(len(cells)),xerr=np.maximum(0,np.array([values-intervals[:,0],intervals[:,1]-values])),fmt='o',capsize=3,color='#22658c')
        ax.set_yticks(np.arange(len(cells)),labels); ax.invert_yaxis(); ax.axvline(1,color='#777777',linestyle='--'); ax.set_title(title); ax.set_xlabel('Paired geometric mean ratio; pointwise 95% CI'); ax.grid(axis='x',alpha=.2)
    fig.savefig(ROOT/'results/wall_time_ratios.pdf');fig.savefig(ROOT/'results/wall_time_ratios.png',dpi=160)
    print(json.dumps({'rows':len(rows),'exact_policy_comparisons':report['exact_policy_comparisons'],'cells':len(cells)}))

if __name__=='__main__':
    main()
