# RWARE experiment report

Full semantic equality checks: 221,184.

## All-layout, all-library transition totals

| Layout | Library | Direct | No-dedup | Memo | FRTC | Direct/FRTC |
|---|---|---:|---:|---:|---:|---:|
| tiny2 | diverse12 | 1382400 | 853326 | 733443 | 733443 | 1.885 |
| tiny2 | timing12 | 1382400 | 812544 | 812544 | 812544 | 1.701 |
| small4 | diverse12 | 1382400 | 876888 | 748731 | 748731 | 1.846 |
| small4 | timing12 | 1382400 | 812544 | 812544 | 812544 | 1.701 |

## Budgeted selection

Eight disjoint 32-instance selection blocks per layout and 128 independent audit instances. 
Memo and FRTC select the same policies under both allocation methods. 
See budget_curves.pdf and ANALYSIS.json for all budgets; INFERENCE.json has crossed-bootstrap intervals. 
Regret is relative to an empirical audit oracle, not the unknown population optimum.

Timing complete: True (384/384 isolated runs).

## Scope

Two small RWARE layouts, centralized heuristic controllers and full-state monitoring. 
No claim of production-scale robotics, decentralized performance, learned-policy diversity, 
a new theorem, or superiority over correct memoization follows from these results. 
The source-lock, protocol amendment and separately dated inference plan preserve provenance.
