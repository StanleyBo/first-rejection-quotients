# Learned stochastic control and budgeted selection

Formal exact trace/return comparisons: 92,160, all passed.
Single primary contrast (FRTC minus direct audit return, averaged across all six budget/allocation cells): 1.929, 95% crossed-bootstrap CI [0.611, 3.695].
Prespecified practical-success criterion: lower bound > 20. Met: False.

Memoization and FRTC have identical costs, selected policies and audit outcomes.

| Budget | Allocation | FRTC - direct return | Pointwise 95% CI |
|---:|---|---:|---|
| 43200 | uniform_anytime | 3.437 | [0.285, 7.667] |
| 43200 | successive_halving | 2.981 | [-0.225, 7.264] |
| 86400 | uniform_anytime | 3.099 | [-0.076, 7.123] |
| 86400 | successive_halving | 0.953 | [-0.475, 3.730] |
| 172800 | uniform_anytime | 0.953 | [-0.742, 4.121] |
| 172800 | successive_halving | 0.150 | [0.000, 0.584] |

All individual cells are descriptive. Six budget/allocation cells share 16 selection blocks and 256 paired audit instances; they are not independent replications.

The selection experiment uses causal transition-budget replay. Six genuinely budget-stopped live cases independently validate choices, costs and counts. This is not a wall-clock-budget selection trial.

Initial weak PPO development was retained; reward-only normalization and a fixed larger training budget were adopted before any pilot, selection or audit evaluation. All three revised training seeds were retained.

- One low-dimensional single-agent continuous-control environment
- Feedforward stochastic policies, not recurrent or decentralized learned control
- Only three training seeds and fixed hyperparameters
- Selection inference is conditional on these trained networks and this gate library
- Transition costs do not capture all neural inference, restore or wall-clock overhead
