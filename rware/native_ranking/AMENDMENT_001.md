# Pre-formal feasibility amendment

The 32-instance-per-layout pilot was restricted to event prevalence on the
common advice trajectory. No gated-policy reward, return, rank or cache outcome
was calculated or inspected.

The pilot showed that `route_blocked` did not fire in any of 64 advice traces.
It is therefore excluded from the frozen eight-gate formal library; including
it would add a duplicate no-rejection policy rather than a functioning monitor.
This exclusion is based only on trigger feasibility. The remaining library is
`accept`, `age32`, `congestion`, `allocation_change`, `stalled3`,
`no_delivery15`, `radius4`, and `load_stale`, crossed with all three frozen
fallbacks. Both layouts, all 256 formal seeds per layout, and every remaining
gate/fallback outcome are retained.

The formal primary endpoint is now fixed as the fraction of 28 unordered gate
pairs by 3 unordered fallback pairs whose mean delivery-reward differences
reverse sign across fallbacks, with each difference at least 0.25 deliveries in
magnitude. Layouts are weighted equally. The 0.25 margin avoids calling small
or numerical differences a practically meaningful reversal. It is not tuned on
formal outcomes. The analysis uses 10,000 paired instance-cluster bootstrap
draws with seed 932.

The advice-trajectory congestion flag defines an exploratory event stratum.
Other event prevalences and all gate/fallback rankings will be reported. Those
stratified results are observational associations, not causal effects of an
event. This amendment and the code lock precede all formal outcomes.
