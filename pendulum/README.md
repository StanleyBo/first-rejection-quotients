# Learned stochastic control: exact reuse and budgeted selection

Native Gymnasium Pendulum-v1 with three PPO policies trained from scratch on
independent seeds. Advice is an early learned checkpoint; fallbacks are final
learned checkpoints. All policies are feedforward Gaussian actors executed with
explicit restorable per-episode RNG, native observations and native evaluation
rewards. No injected failures, dynamics changes or selection of successful seeds.

Read PROTOCOL.json and AMENDMENT_001.md. The initial weak training attempt and
its source/models/logs are retained in development_attempt_01. Revised training
uses reward-only normalization; it does not normalize evaluation observations
or rewards. Models and evaluator source are locked before formal outcomes.
The 1000-observation NumPy-vs-Torch export check tolerates at most 2e-5 absolute
plus relative error; formal exactness is between evaluators of the same exported
float32 policy, not between different numeric inference backends.

Run train.py with the isolated SB3 dependency and pinned requirements, then
create the evaluator lock as documented in CODE_LOCK.json. Existing locked
models are supplied, so reproducing training is optional. To reproduce formal
evaluation with fresh output paths:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python collect.py --stage pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python collect.py --stage selection
python selection.py
python selection.py --live-validate
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python collect.py --stage audit
python analyze.py
python timing.py
```

The collector resumes completed rows after checking source and model hashes.
Duplicate or missing seeds fail validation. Four processes may generate the
exactness datasets; isolated timing runs only after collection is complete.

Budget replay first charges the backbone, then each newly required suffix.
Returns are exposed only for completed trajectories; all aliases of a completed
trajectory receive their exact return without extra transitions. Incomplete
work consumes budget. No expensive instance is skipped using future cost or
return information. Fixed policy ordering, stages and seed pools are shared by
all methods. A live evaluator validates six smallest-budget/block-0 cases.

The single primary endpoint averages all budgets and both allocations before
crossed resampling of independent selection blocks and independent audit seeds.
Individual budget effects are descriptive. Correct memoization is a negative
control with identical transitions and selections, not an expected inferior
competitor. No wall-clock-budget or population-wide acceptance claim is made.
