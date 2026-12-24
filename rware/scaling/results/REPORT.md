# Joint-state and library scaling benchmark

72 paired layout/library/seed rows; 24 independent layout instances; 5,760 exact policy trace-and-return comparisons passed.

Timing excludes imports, initial-state construction and file serialization; includes full evaluator trace construction. Each method runs alone in a fresh warmed process. Ratios are paired geometric means with descriptive pointwise bootstrap 95% intervals (eight seeds per cell). Values above one favor FRTC.

| Layout | Library | Policies | Direct/FRTC transitions | Direct/FRTC time [95% CI] | Memo/FRTC time [95% CI] |
|---|---|---:|---:|---:|---:|
| small4 | native8 | 24 | 1.94 | 2.05 [1.88, 2.23] | 1.02 [0.97, 1.05] |
| small4 | event_time16 | 48 | 4.96 | 5.46 [4.34, 6.83] | 0.98 [0.95, 1.02] |
| small4 | time16 | 48 | 1.81 | 1.90 [1.85, 1.94] | 1.00 [0.96, 1.03] |
| medium8 | native8 | 24 | 1.85 | 1.94 [1.87, 2.03] | 1.01 [0.99, 1.02] |
| medium8 | event_time16 | 48 | 4.89 | 5.18 [4.67, 5.80] | 1.02 [1.00, 1.03] |
| medium8 | time16 | 48 | 1.81 | 1.92 [1.88, 1.97] | 1.00 [0.98, 1.01] |
| large16 | native8 | 24 | 1.92 | 2.24 [2.00, 2.53] | 1.01 [0.99, 1.02] |
| large16 | event_time16 | 48 | 4.23 | 5.20 [4.62, 5.91] | 1.01 [1.00, 1.02] |
| large16 | time16 | 48 | 1.81 | 2.12 [2.07, 2.17] | 1.01 [1.01, 1.02] |

Correct memoization and FRTC have identical transition counts in every recorded cell. Timing differences describe these implementations on this machine; they do not establish algorithmic superiority over sufficient-state memoization.

## Scope and limitations

- Eight seeds per layout is a small systems benchmark, not a powered policy-value study
- 64-step horizon isolates joint-state/library scaling and does not establish long-horizon performance
- Robot count and map size change together; no causal attribution to robot count alone
- Same sufficient snapshot semantics and shared execution code across evaluators; validates evaluator orchestration, not correctness of the environment or controller
- Correct memoization is expected to match FRTC transition counts; a small timing difference is not algorithmic superiority
- All outcomes including slowdown, low reward, and low reuse are retained

Raw paired timings, process peak RSS (including warmup/imports), checkpoint counts, snapshot byte counts and all rewards are retained in FORMAL_INSTANCES.jsonl. No reward superiority or natural ranking-reversal inference is made from this systems benchmark.
