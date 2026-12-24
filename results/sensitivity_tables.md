# Sensitivity results

MPE uses the original 32 contexts, 16 planning draws and 64 independent audit draws per context. Estimated margin is the full-checkpoint difference between the two largest planning means. The low and high groups each contain 16 contexts. Trace mismatch compares paired environment trajectories for the three candidates on the 16 planning draws, including observations, actions, rewards, stop flags and physical state. Each value shift is the perturbed minus intact planning estimate. Audit losses have the opposite sign convention, intact selection minus perturbed selection.

| Default probability | Changed | Audit loss [95% paired context interval] | Lower / higher margin changed | Trace mismatch | Planning shifts for bc291 / bc292 / bc293 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0/32 | 0.00 [0.00, 0.00] | 0 / 0 | 0.0% | 0.00 / 0.00 / 0.00 |
| 0.1 | 10/32 | 0.39 [0.09, 0.77] | 7 / 3 | 7.4% | -2.72 / -4.04 / -2.64 |
| 0.25 | 14/32 | 0.89 [0.33, 1.58] | 8 / 6 | 18.5% | -7.15 / -9.11 / -7.46 |
| 0.5 | 17/32 | 1.20 [0.60, 1.88] | 9 / 8 | 37.4% | -13.70 / -17.54 / -14.91 |
| 1 | 18/32 | 1.50 [0.75, 2.39] | 9 / 9 | 67.7% | -25.56 / -31.42 / -26.98 |

Racetrack uses 32 fixed tracks and all seven nonempty fallback subsets. Each row pools subsets of the indicated size. Rejects, checkpoints, edges and steps are means per track and subset. R is pooled rejects divided by pooled edges. Times are median wall times per evaluation, excluding planner preparation. Memory is the median peak traced Python allocation on the first four tracks in a separate run. It excludes native allocations and differs from process RSS.

| Gates | Fallbacks | Policies | Rejects | Checkpoints | Edges | R | FRTC steps | FRTC / direct (ms) | Python peak (KiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1 | 3 | 2.34 | 1.38 | 1.38 | 1.70 | 128.8 | 4.45 / 4.71 | 32.5 |
| 3 | 2 | 6 | 4.69 | 1.38 | 2.75 | 1.70 | 198.2 | 5.43 / 8.58 | 33.6 |
| 3 | 3 | 9 | 7.03 | 1.38 | 4.12 | 1.70 | 267.6 | 6.15 / 13.41 | 34.9 |
| 5 | 1 | 5 | 3.88 | 1.38 | 1.38 | 2.82 | 128.8 | 4.62 / 8.44 | 32.7 |
| 5 | 2 | 10 | 7.75 | 1.38 | 2.75 | 2.82 | 198.2 | 5.72 / 15.18 | 34.0 |
| 5 | 3 | 15 | 11.62 | 1.38 | 4.12 | 2.82 | 267.6 | 6.23 / 23.15 | 36.3 |
| 9 | 1 | 9 | 7.03 | 1.38 | 1.38 | 5.11 | 128.8 | 4.42 / 15.37 | 33.3 |
| 9 | 2 | 18 | 14.06 | 1.38 | 2.75 | 5.11 | 198.2 | 5.66 / 29.05 | 37.0 |
| 9 | 3 | 27 | 21.09 | 1.38 | 4.12 | 5.11 | 267.6 | 6.67 / 42.76 | 41.1 |

Periodic snapshots retain exact replay to the actual rejection step. This separate sweep uses the original full gate library. Entries are medians over tracks except peak traced Python memory, measured on the first four tracks. Each reconstruction was checked against direct evaluation. Runtime is measured locally and can differ between machines.

| Horizon | Stride | Anchors | Replay steps | Transitions | Save / restore and replay (µs) | End-to-end (ms) | Python peak (KiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 1 | 30 | 0 | 636 | 847.9 / 165.4 | 5.28 | 782.4 |
| 30 | 4 | 8 | 5 | 642 | 66.0 / 151.3 | 4.44 | 254.4 |
| 30 | 8 | 4 | 21 | 662 | 26.5 / 163.5 | 4.50 | 158.6 |
| 60 | 1 | 60 | 0 | 1497 | 1311.9 / 177.1 | 10.26 | 1509.4 |
| 60 | 4 | 15 | 5 | 1504.5 | 159.3 / 173.3 | 9.18 | 428.7 |
| 60 | 8 | 8 | 21 | 1522.5 | 68.3 / 180.3 | 8.98 | 261.1 |
| 120 | 1 | 120 | 0 | 3202.5 | 2354.0 / 223.8 | 19.34 | 2965.2 |
| 120 | 4 | 30 | 5.5 | 3209 | 283.8 / 200.9 | 17.90 | 805.6 |
| 120 | 8 | 15 | 21 | 3223 | 139.7 / 231.0 | 18.37 | 443.6 |
