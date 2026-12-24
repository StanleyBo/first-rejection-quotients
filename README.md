# First-rejection quotient experiments

This archive contains the code, frozen inputs, protocols, and recorded outputs needed to reproduce the experiments for *Decision-Preserving First-Rejection Quotients for Monitor-Recovery Policy Evaluation*.

The repository holds experimental artifacts only.

## Layout

- `racetrack/` — Racetrack simulator, FRTC / memoization / direct evaluators, and the recorded fair-baseline comparison
- `experiments/` — restoration, library-transfer, MPE mixture, and confirmation scripts with archived JSON/NPZ outputs
- `data/mpe/FORMAL.jsonl` — archived MPE planning and audit records
- `figures/` — plotting scripts and generated experimental figures
- `protocols/` — hypotheses, seed ranges, and analysis rules fixed before each run
- `results/sensitivity_tables.md` — MPE overwrite sweep, Racetrack reuse, and snapshot-stride tables

## Environment

Python 3.12 with the packages in `requirements.txt`. The Racetrack baseline originally recorded NumPy 2.4.4; the later restoration scripts were run with NumPy 1.26.4. Matplotlib is required for figures. `signature_palette.py` also needs PyMuPDF.

On Windows, `race.py` supplies a stub for the unused Unix `resource` module.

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

From `figures/`:

```text
python quotient_figure.py
```

Archived outputs are included, so the reported numbers can be inspected without rerunning every script. `protocols/` records the seed ranges and endpoints.

## Citation

Please cite the paper together with this archive:

```bibtex
@misc{frtc_experiments,
  title        = {Decision-Preserving First-Rejection Quotients for Monitor-Recovery Policy Evaluation: experiment archive},
  year         = {2026},
  howpublished = {\url{https://github.com/StanleyBo/first-rejection-quotients}}
}
```
