# Uncertainty and interpretation plan (before opening formal audit results)

The main protocol fixes independent selection blocks and an independent audit.
The primary analyzer reports empirical regret and all outcomes. This additional
script supplies uncertainty without changing the frozen evaluation code.

- For each layout, library and budget, compare FRTC+halving with direct+halving,
  and FRTC+uniform with direct+uniform. Retain every budget and both libraries.
- The policy chosen in each of 8 disjoint selection blocks is fixed before
  looking at audit rewards. For every pair form an 8-by-128 matrix of paired
  audit rewards. Positive means the FRTC-selected policy has higher reward.
- Independently resample selection blocks and audit instances, preserving the
  pairing between methods. Use 5000 bootstrap draws, seed 931, and percentile
  pointwise 95% intervals. Eight blocks is a small replication count; report it.
- Curves and pointwise intervals are descriptive. Do not select a favorable
  budget and declare a confirmatory discovery without multiplicity adjustment.
  The prespecified highest-level result is the full budget curve, not a best point.
- The empirical audit oracle may be optimistic. Pairwise selected-policy
  contrasts eliminate the oracle from the comparison; empirical regret plots
  remain a descriptive benchmark relative to the 128-instance audit oracle.
- Memoization and FRTC have equal transition ledgers; with identical allocation
  and tie rules their selected policies must be identical. Report this equality.
- Timing uses only its 8 independent timing seeds per layout, in new processes,
  without simultaneous formal jobs. Pair the per-seed median repeat times.
- Report measured Python version and package versions. Source-lock mismatches,
  missing rows or exactness failures must stop analysis, not be dropped.

The analysis code is created after the formal run started but before its audit
results are opened, as explicitly documented here. It is supplementary to the
pre-run locked analyzer, not retroactively labeled part of that code lock.
