# Decision-Preserving First-Rejection Quotients

Archive for *Decision-Preserving First-Rejection Quotients for Monitor-Recovery Policy Evaluation* (Findings of AAMAS 2027).

Authors: Zhuo Hao, Yucheng Zhang, Zaiwang Lu, Zhenhua Zhu, and Qingyang Li.

This repository contains the technical supplement, experimental protocols, recorded ledgers, and reproducible source used by the paper.

## Supplement

`supplement/supplement.pdf` is the technical appendix. It includes the supplementary proofs, including the shadow-policy derivation of the performance-difference identity, the two-policy counterexample, and the two horizon-2 constructions, together with the experimental protocols and summary ledgers.

## Layout

- `supplement/supplement.pdf` — technical appendix and supplementary proofs
- `racetrack/` — Racetrack simulator, FRTC / memoization / direct evaluators, and the recorded fair-baseline comparison
- `mpe/recovery_value_artifact/` — MPE recovery-value code, models, and formal records
- `data/mpe/FORMAL.jsonl` — archived MPE planning and audit records used by the mixture analysis
- `fourrooms/` — FourRooms protocols, episode/value ledgers, and analysis scripts
- `rware/` — RWARE joint-execution, native-ranking, and scaling artifacts
- `pendulum/` — Pendulum PPO training, evaluation, models, and recorded results
- `experiments/` — restoration, library-transfer, MPE mixture, and confirmation scripts with archived outputs
- `sensitivity/` — threshold-density, snapshot-stride, and MPE overwrite sweeps with CSV/JSON ledgers
- `figures/` — plotting scripts and generated figures
- `protocols/` — hypotheses, seed ranges, and analysis rules
- `results/sensitivity_tables.md` — readable summary tables for the sensitivity sweeps

## Scope notes

FourRooms end-to-end simulation depends on historical simulator sources that were not redistributed with the original artifact. The archived FourRooms ledgers and analysis scripts reproduce the reported aggregates. Racetrack, MPE, RWARE, and Pendulum include the code and recorded outputs needed to inspect or rerun those studies, subject to the environment notes in each subdirectory.

## Environment

Python 3.12 is the default for the Racetrack/MPE restoration scripts. See each subdirectory for pinned packages. The Racetrack baseline originally recorded NumPy 2.4.4; later restoration scripts were run with NumPy 1.26.4. Matplotlib is required for figures. `experiments/signature_palette.py` also needs PyMuPDF.

On Windows, `experiments/race.py` supplies a stub for the unused Unix `resource` module.

## Reproduce

From `racetrack/`:

```text
python benchmark.py --instances 32 --repeats 5 --out results_final.json
python analyze.py
```

From `experiments/`:

```text
python -s race.py
python -s rejection_gate.py
python -s exact_gate.py
python -s controls.py
python -s confirmation.py
python -s confirmation_figures.py
python -s figures.py
python -s signature_palette.py
```

From `sensitivity/`:

```text
python racetrack.py
python stride.py
python mpe.py
```

From `figures/`:

```text
python quotient_figure.py
```

RWARE and Pendulum reproduction commands are in `rware/*/README.md` and `pendulum/README.md`. FourRooms aggregate analyses are in `fourrooms/README.md`.

Archived outputs are included, so the reported numbers can be inspected without rerunning every script.

## Citation

```bibtex
@inproceedings{hao2027frtc,
  title     = {Decision-Preserving First-Rejection Quotients for Monitor-Recovery Policy Evaluation},
  author    = {Hao, Zhuo and Zhang, Yucheng and Lu, Zaiwang and Zhu, Zhenhua and Li, Qingyang},
  booktitle = {Findings of the 26th International Conference on Autonomous Agents and Multiagent Systems},
  year      = {2027}
}

@misc{frtc_experiments,
  title        = {Decision-Preserving First-Rejection Quotients for Monitor-Recovery Policy Evaluation: experiment archive},
  author       = {Hao, Zhuo and Zhang, Yucheng and Lu, Zaiwang and Zhu, Zhenhua and Li, Qingyang},
  year         = {2026},
  howpublished = {\url{https://github.com/StanleyBo/first-rejection-quotients}}
}
```
