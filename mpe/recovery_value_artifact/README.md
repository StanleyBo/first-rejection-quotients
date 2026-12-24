# Goal-conditioned recovery checkpoint study

This is a prospective local follow-up after the historical PPO contract study.
The controller set, training procedure, protocol, models and evaluation seeds
are distinct. The original negative PPO results remain in the paper supplement.

- `PROTOCOL.json` defines endpoints, samples, omission rules and scope.
- `TRAINING_LOCK.json` and `CODE_LOCK.json` retain source/model SHA256 values.
- `results/FORMAL.jsonl` contains all 32 context records with planning scores,
  fixed-rule choices, independent audit means, paired contrasts and exact checks.
- `results/FORMAL_SUMMARY.json` contains the context-bootstrap summaries.
- `train.py` reproduces the three fixed recurrent imitation controllers; all
  intermediate and final models are retained. No training-seed model was removed.
- The assignment rule is centralized at reset; actor commitments and GRU states
  are private thereafter, local actions are computed from native observations
  and private state, and the team gate synchronizes switching.

Evaluation dependencies use the included native MPE2/PettingZoo sources and
`requirements_evaluation.txt`. Training additionally requires PyTorch; the
training environment version is in `ENVIRONMENT.json`.

`python resampling_condition.py` checks the binary conditional-law witness.
`python formal.py` reruns the original formal pipeline and replaces the local
results files; run it only in a fresh copy if retaining those originals.
The manuscript's `verify_v12.py` recomputes all stored choices and bootstrap
summaries without rerunning simulator experiments.

Raw supervised training trajectories are in the separate
`AAMAS_v12_training_data.zip`; hashes are in `TRAINING_DATA_MANIFEST.json`.
They contain training-only examples. The main review bundle includes their
reproducible generator, training logs, source locks and every frozen model.
