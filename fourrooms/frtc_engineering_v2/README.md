# FRTC engineering benchmark v2

This directory extends the frozen v1 engineering characterization without
editing or overwriting it.  The v2 experiment measures paired runtime
repetitions, component costs, and scaling with the number of nominal gates.

The protocol has two phases.  The three-repetition, one-map pilot checks code
and runtime feasibility.  After that pilot, Amendment 002 added map-level
timers and common exact-value digests before the 30-repetition, eight-map full
phase began.  `FULL_PROTOCOL.json` and `LOCK_FULL.json` freeze the formal
apparatus.

Gate subsets are nested and outcome-free: the full gate identifiers are sorted
by a salted SHA-256 key, and the first 36, 72, or 144 gates are retained.
Every timing is kept.  Method order is permuted within paired blocks.

The full launcher runs 16 paired blocks concurrently on physical CPU cores
from distinct L3 cache domains.  Within a block, all three methods run
sequentially on the same pinned core and each evaluator remains single-process
and single-threaded.  This concurrency reduces turnaround; it is not an FRTC
algorithmic speedup.  The eight maps are the environment units, while the 30
within-map repetitions estimate timing noise.  GPUs are deliberately unused
because the workload contains no CUDA kernels.

Amendment 003 changes only the redundant aggregate-checksum tolerance after
identical per-policy value/trace digests exposed a floating summation-order
difference.  Digest equality remains the primary exactness endpoint; timing
and speedup analysis is unchanged.

This is implementation evidence, not a new policy-selection experiment.
