"""Generate manuscript table and paired instance-bootstrap timing summaries."""
import json
import statistics
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT/'results_final.json').read_text())
records = data['records']
ratios = {}
for library in data['summary']:
    seeds = sorted({r['seed'] for r in records})
    per = {}
    for method in data['summary'][library]:
        per[method] = np.array([statistics.median(r['seconds'] for r in records
            if r['seed']==seed and r['library']==library and r['method']==method
            and 'seconds' in r) for seed in seeds])
    for seed in seeds:
        rr = {r['method']:r for r in records if r['seed']==seed and
              r['library']==library and r.get('repeat')==0}
        assert rr['snapshot_memo']['transitions']==rr['frtc']['transitions']
        assert rr['snapshot_memo']['calls']==rr['frtc']['calls']
    ratios[library] = {}
    for method in ('direct', 'prefix_no_dedup', 'snapshot_memo'):
        v = per[method]/per['frtc']
        rng = np.random.default_rng(928)
        draws = np.median(v[rng.integers(0,len(v),(20000,len(v)))],axis=1)
        ratios[library][method] = {'median_paired_ratio':float(np.median(v)),
            'instance_bootstrap_95ci':np.percentile(draws,[2.5,97.5]).tolist()}
(ROOT/'analysis.json').write_text(json.dumps(ratios,indent=2)+'\n')
labels = {'direct':'Direct', 'prefix_no_dedup':'Prefix/no-dedup',
          'snapshot_memo':'Snapshot memo', 'frtc':'FRTC'}
lines = []
for method, s in data['summary']['full32'].items():
    calls = '--' if method=='direct' else f"{s['total_calls']:,}"
    lines.append(f"{labels[method]} & {s['total_transitions']:,} & {calls} & "
        f"{1000*s['median_instance_seconds']:.2f} & {s['median_peak_python_bytes']/1024:.1f} \\\\")
ratio = ratios['full32']['snapshot_memo']
atomic = data['summary']['atomic19']
text = r"""We evaluate 32 fresh OOD2 tracks with the original 32-gate library and
a 19-atomic-gate subset, each crossed with three fallbacks. All methods use
the same precomputed planners, simulator, restore function and output format.
The memoizer uses the immutable tuple (physical state, time, accumulated cost,
collision count, full RNG state, fallback identity), with a cache local to one
fixed environment and planner pair. Tuple equality resolves hash collisions.
It does not use FRTC's compact first-rejection-index key. FRTC batches distinct
index--fallback pairs. Prefix discovery and the continuation executor are shared
to isolate the cache policy.

Evaluation timing includes backbone simulation, gate scoring, snapshots, cache
operations, continuation simulation and output construction; planner preparation
is excluded equally. Direct evaluation stops querying the gate after latching.
We use five seeded, shuffled method orders per track in one process. Allocation
peaks are measured separately with \texttt{tracemalloc}; they exclude prepared
planners and are not total process RSS. Table~\ref{tab:fair} reports medians
over tracks after taking each track's median repeat time.

\begin{table}[t]
\centering
\begin{tabular}{@{}lrrrr@{}}
\toprule
Method & Transitions & Suffixes & ms & KiB\\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\caption{New Racetrack comparison, 32 tracks and 96 policies. Transitions
and suffixes are totals; time and peak traced allocations are medians.
Direct runs 3,072 complete policies rather than suffix rollouts.}
\label{tab:fair}
\end{table}

All evaluators agree exactly on utility, raw cost, success, collision count and
the complete action sequence for every tested policy. The 32-track full and
atomic libraries contain 4,896 policy--track cases; four evaluator checks give
19,584 exact comparisons. These new checks do not separately record every state
and reward token. Memoization and FRTC have identical transition and suffix
counts on every track, including the atomic subset, where both use 45,528
transitions and 888 suffixes. The subset removes compositions but still shares
the original threshold grammar; it is not an independent diverse-policy benchmark.

"""
text += (f"For the full library, the median paired memo/FRTC time ratio is "
         f"${ratio['median_paired_ratio']:.3f}$ (track-bootstrap 95\\% CI "
         f"$[{ratio['instance_bootstrap_95ci'][0]:.3f},{ratio['instance_bootstrap_95ci'][1]:.3f}]$; "
         "20,000 resamples of the 32 tracks). This small implementation-specific "
         "difference is not a continuation-query advantage. The new evidence "
         "supports exact deduplication and a compact structural key, not a "
         "large speedup over sufficient-state memoization.\n")
(ROOT.parent/'paper_v3/fair_results.tex').write_text(text)
print(json.dumps(ratios,indent=2))
