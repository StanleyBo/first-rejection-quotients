# FRTC library-compression audit

This structural analysis does not read policy outcomes. Random-sublibrary
percentiles describe sensitivity to gate-set composition; they are not
confidence intervals.

## Library composition

| Fine family | Gates |
|---|---:|
| age | 8 |
| radius | 8 |
| gap | 8 |
| no_ascent | 1 |
| radius_or_no_ascent | 8 |
| age_or_no_ascent | 8 |
| age_or_radius | 32 |
| age_and_radius | 32 |
| age_or_gap | 16 |
| radius_or_gap | 16 |
| age_and_no_ascent | 7 |

## Broad-family compression

| Family | Gates | Suffix dedup gain | Direct/quotient executions | Shared/quotient executions |
|---|---:|---:|---:|---:|
| atomic | 25 | 1.981x | 2.310x | 1.951x |
| no-ascent logic | 23 | 1.632x | 2.242x | 1.612x |
| age-radius logic | 64 | 6.722x | 8.405x | 6.472x |
| gap logic | 32 | 19.170x | 16.010x | 16.140x |

## Random-sublibrary sensitivity

| Gates | Draws | Suffix gain p05/median/p95 | Direct compression p05/median/p95 |
|---:|---:|---:|---:|
| 12 | 1000 | 1.38/1.77/2.41 | 1.70/2.06/2.61 |
| 24 | 1000 | 2.05/2.52/3.15 | 2.52/2.97/3.52 |
| 36 | 1000 | 2.74/3.23/3.84 | 3.36/3.82/4.43 |
| 48 | 1000 | 3.48/3.96/4.60 | 4.24/4.67/5.30 |
| 72 | 1000 | 4.97/5.40/6.08 | 6.03/6.38/7.14 |
| 96 | 1000 | 6.59/6.87/7.53 | 7.96/8.12/8.86 |
| 108 | 1000 | 7.40/7.64/8.23 | 8.95/9.04/9.75 |
| 120 | 1000 | 8.26/8.43/8.87 | 9.95/9.95/10.48 |
| 144 | 1 | 10.05/10.05/10.05 | 11.94/11.94/11.94 |

## Integrity

- Contexts checked: 2340
- Context mismatches: 0
- Full backbone-plus-edge executions: 84,690
- Exact match to prior diagnostic: True
- No policy outcomes, values, rankings, regrets, or selection decisions were read.
