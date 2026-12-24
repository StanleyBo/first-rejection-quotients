# Development amendment before any formal outcome generation

2026-09-29. The initial unnormalized-reward PPO development run used 131,072
steps per seed. Its training logs showed weak learning (seed 131 final rolling
mean approximately -1115 episodic return). No pilot, selection or audit
environment seeds had been evaluated, and no monitor-policy values or selection
effects had been inspected.

To obtain better trained control policies, this development amendment adds
VecNormalize **reward-only** normalization during training and fixes the final
training budget at 524,288 steps for all three original training seeds. Inputs
remain the native observations; evaluation uses native, unnormalized rewards.
All three final models will be retained without choosing a favorable seed.
Advice remains seed 131 at step 32,768 of the revised training recipe.

The initial training source, protocol, lock, model weights and full logs remain
in development_attempt_01/. This is explicitly an outcome-informed training
development amendment, not a claim that the revised recipe predates the initial
training outcomes. The formal gate library, seed sets, budgets, analysis and
success rule are unchanged. A new training source lock precedes the revised
training; a final evaluator/model lock precedes all formal outcomes.
