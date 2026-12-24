# Native RWARE gate-ranking study

This is a new supplementary experiment addressing whether monitor rankings
change with recovery controllers under unmodified simulator dynamics. It does
not inject obstacles or select episodes based on policy outcomes.

The frozen design evaluates eight gates and three fallbacks on 256 paired seeds
for each of two RWARE layouts. Every direct policy is also evaluated by FRTC on
the same initial instance; complete returns and traces are checked before an
instance is written. The primary endpoint is a prespecified practical reversal
fraction across 28 gate pairs and three fallback pairs. Each direction must
differ by at least 0.25 deliveries. Layouts receive equal weight, and the
interval uses 10,000 paired instance-cluster bootstrap draws.

An independent 32-seed-per-layout pilot inspected only event prevalence along
the common advice trajectory. It showed that the route-blocked trigger never
fires, so amendment 001 excludes it from the formal library. Congestion occurs
in both event-positive and event-negative baseline episodes and defines only
an exploratory stratum. The pilot did not inspect gated-policy rewards or
ranks.

The formal run and analysis are governed by `PROTOCOL.json`,
`AMENDMENT_001.md`, and `CODE_LOCK.json`. Formal output is written
incrementally to `results/FORMAL_INSTANCES.jsonl`; `RUN_STATUS.json` records
progress. Do not interpret or edit the analysis after opening formal outcomes.
Run `analyze_natural_event.py` only after the formal run reports complete.

Scope is limited to fixed centralized heuristic controllers in two small
warehouse layouts. Event-stratified associations are not causal. This study
cannot establish strong acceptance or a production robotics benefit.
