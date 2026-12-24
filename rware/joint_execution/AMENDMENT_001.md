# Pre-formal amendment: independent selection replication

Applied after four pilot correctness/runtime checks and before any selection,
audit or timing seed was run. Pilot values were visible during debugging; no
gate, threshold, layout, controller or objective is changed by this amendment.

The original draft proposed 30 permutations of one 64-instance selection pool.
Those are not independent scientific replications. Replace them with eight
disjoint blocks of 32 instances (256 selection instances per layout), and use
128 independent audit instances. The initial scenario list, gate libraries,
fallbacks, horizons, budgets and primary outcomes remain unchanged.

Cross uniform allocation and successive halving with all four evaluators.
Successive-halving subsets use the exact recorded horizon/first-rejection cost
ledger; no return information sets the budget. Report this as offline replay
of allocation, not measured online wall-clock policy selection. Since both
correct caches have identical costs, their selection results must agree under
the same allocation and tie-breaking rule.

Pilot protocol hashes differ from the formal code lock for this documented
reason. All formal source files are locked only after this amendment.
