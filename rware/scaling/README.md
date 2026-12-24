# Joint-state and policy-library scaling

This new systems experiment extends RWARE to 4, 8 and 16 robots. It retains native
dynamics and the earlier centralized heuristic controllers. The question is
whether exact first-rejection reuse remains correct and reduces measured work
as the joint simulator state and monitor family change. It is not a learned
controller experiment or a powered gate-ranking study.

The three libraries are eight heterogeneous monitors, a 4-event by 4-minimum-age
grid, and sixteen distinct time thresholds (a low-deduplication control). Gates
remain passive and latch on their first rejection. Correct full-snapshot
memoization uses the same execution and restoration implementation as FRTC.

Read PROTOCOL.json before interpreting results. Its settings and all executable
sources are hashed in CODE_LOCK.json before pilot or formal outcomes. All
method workers run serially in fresh processes after a disjoint-seed warmup.
Exact tuple comparisons run outside the measured interval. Worker process peak
RSS includes imports and warmup and is not algorithm-only memory use.

Run with the pinned requirements (the local vendor directory is a symlink to
the existing isolated dependencies; the exported artifact includes real files):

```sh
python run.py --stage pilot
python run.py --stage formal
python analyze.py
```

The runner resumes completed rows after checking hashes. An exactness failure
stops the run and writes FAILURE.json. No failing or slow seed may be discarded.
Partial results must not be reported as the full protocol. No external
preregistration is claimed: this is a local pre-run protocol and source lock.
