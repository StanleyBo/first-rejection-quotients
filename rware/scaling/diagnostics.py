"""Post-launch descriptive task-activity audit; no inferential or selection use."""
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
cfg=json.loads((ROOT/'PROTOCOL.json').read_text())
rows=[json.loads(line) for line in (ROOT/'results/FORMAL_INSTANCES.jsonl').read_text().splitlines()]
out=[]
for layout in cfg['layouts']:
    for library in cfg['libraries']:
        group=[r for r in rows if r['layout']==layout and r['library']==library]
        if len(group)!=cfg['seed_blocks']['formal']['n_per_layout']:
            raise ValueError('Incomplete cell')
        out.append({'layout':layout,'library':library,'instances':len(group),
            'analytical_no_dedup_transitions':sum(cfg['horizon']+len(cfg['fallbacks'])*sum(
                cfg['horizon']-t for t in r['first_rejection'].values() if t is not None) for r in group),
            'measured_frtc_transitions':sum(r['methods']['frtc']['transitions'] for r in group),
            'instances_with_any_delivery':sum(max(r['returns'].values())>0 for r in group),
            'instances_with_all_zero_reward':sum(max(r['returns'].values())==0 for r in group),
            'mean_reward_over_all_policies_instances':statistics.mean(v for r in group for v in r['returns'].values()),
            'mean_distinct_returns_per_instance':statistics.mean(len(set(r['returns'].values())) for r in group),
            'largest_observed_return':max(v for r in group for v in r['returns'].values())})
report={'label':'Post-launch descriptive task-activity audit, not preregistered inference',
    'purpose':'Reveal degenerate zero-reward workloads; retain all seeds without filtering.', 'cells':out}
(ROOT/'results/TASK_ACTIVITY.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
