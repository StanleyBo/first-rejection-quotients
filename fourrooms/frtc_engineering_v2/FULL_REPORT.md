# Full FRTC Engineering v2 Report

## Status and evidence unit

The full post-confirmation engineering study completed 270/270 aggregate method
runs: three gate counts, 30 paired timing repetitions, and three evaluators.
Each aggregate run retains separate observations for eight construct-valid map
seeds.  The maps are the environment units; repetitions measure timing noise
within a map and are not treated as additional independent environments.  No
observation was dropped.

Sixteen paired blocks ran concurrently on pinned physical CPU cores chosen from
distinct L3 cache domains.  Inside each block, FRTC, shared-prefix/no-dedup, and
direct evaluation ran sequentially in a pre-hashed order on the same core.  An
evaluator remained single-process and single-threaded.  GPUs were not used.

## Exactness

All 720 map-by-gate-by-repetition paired comparisons produced identical
per-policy normalized-value and trace-token digests for all three methods.
There were zero digest failures.  The largest redundant aggregate-checksum
range was approximately `1.23e-10`, caused by grouping the same floating values
in a different summation order and covered by the documented `1e-9` tolerance.

## Map-level timing results

Values below summarize the eight map-specific median paired speedups.  The
interval is a 20,000-draw map bootstrap interval for the across-map median.

| Gates | Policies | Median edge ratio | Shared/FRTC | 95% interval | Direct/FRTC | 95% interval |
|---:|---:|---:|---:|---:|---:|---:|
| 36 | 108 | 0.311 | 2.83x | [2.66, 3.07] | 3.49x | [3.31, 4.56] |
| 72 | 216 | 0.174 | 5.04x | [4.99, 5.66] | 6.28x | [6.19, 7.86] |
| 144 | 432 | 0.090 | 10.01x | [9.86, 10.86] | 12.30x | [12.07, 14.79] |

All eight individual map speedups favor FRTC.  At 144 gates, shared/FRTC
ranges from 9.41x to 11.07x, and direct/FRTC ranges from 11.54x to 15.38x.
Within each fixed gate count, the map-level association between edge ratio and
shared-prefix speedup is negative (`rho=-.952/-.874/-.814`); with only eight
maps, this is a structural diagnostic rather than a population claim.

## Component accounting

Across-map medians of the within-map median wall times are:

| Gates | FRTC | Shared prefix | Direct |
|---:|---:|---:|---:|
| 36 | 6.38 s | 17.11 s | 21.41 s |
| 72 | 6.82 s | 34.09 s | 42.58 s |
| 144 | 6.96 s | 69.49 s | 85.99 s |

At 144 gates, FRTC's component medians are 0.016 s initialization, 0.191 s
gate scoring, 0.144 s raw-backbone execution, 0.126 s snapshotting, 0.366 s
restoration, 5.986 s continuations, and 0.015 s materialization.  Continuations
therefore occupy about 86% of FRTC wall time.  For shared-prefix evaluation,
continuations occupy 65.246 of 69.488 seconds and restoration 3.568 seconds.
The gain is thus localized to nominal suffix evaluation rather than hidden in
initialization or output costs.

Median aggregate peak RSS at 144 gates is 176/176/175 MiB for
FRTC/shared/direct.  Median CPU-user-time to wall-time ratios are approximately
one for every method, confirming that each evaluator itself remained
single-threaded.

## Claim supported

Under this frozen pinned-process apparatus, FRTC is pathwise exact and reduces
end-to-end evaluation time relative to exact shared-prefix and direct
evaluation.  The gain grows as the nominal library expands while the
distinct-edge ratio contracts, and component accounting attributes it to
certified suffix deduplication.  This is implementation evidence for the
declared FourRooms workload, not a universal hardware or all-system speedup
claim.
