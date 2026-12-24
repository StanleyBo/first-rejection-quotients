#!/usr/bin/env python3
"""Complete the predeclared shared/FRTC call-ratio criterion."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "frtc_large_library"
sys.path.insert(0, str(PARENT))
import run_frtc as frtc  # noqa: E402
import replay_structural_baselines as structural  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seeds(block: str) -> list[int]:
    with gzip.open(HERE / f"selection_{block}_shared" / "values.csv.gz", "rt", newline="") as handle:
        return sorted({int(row["seed"]) for row in csv.DictReader(handle)})


protocol, base = frtc.load_protocol(), frtc.load_base()
out = {"analysis_script_sha256": sha256(Path(__file__)), "blocks": {}}
for block in ("confirm_a", "confirm_b", "confirm_c"):
    kept = seeds(block)
    with ProcessPoolExecutor(max_workers=32) as pool:
        rows = list(pool.map(structural.structural_seed,
                             [(seed, protocol, base) for seed in kept], chunksize=1))
    frtc_calls = sum(int(row["frtc_raw_calls"]) + int(row["frtc_continuation_calls"])
                     for row in rows)
    shared_calls = sum(int(row["shared_prefix_raw_calls"]) + int(row["shared_prefix_continuation_calls"])
                       for row in rows)
    out["blocks"][block] = {"n_maps": len(kept), "frtc_calls": frtc_calls,
                            "shared_calls": shared_calls,
                            "shared_to_frtc_call_ratio": shared_calls / frtc_calls}
out["minimum_ratio"] = min(row["shared_to_frtc_call_ratio"] for row in out["blocks"].values())
out["declared_threshold"] = 5.0
out["passes"] = out["minimum_ratio"] >= out["declared_threshold"]
(HERE / "CALL_RATIO_CHECK.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
