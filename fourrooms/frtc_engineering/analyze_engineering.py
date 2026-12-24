#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("FRTC", "SHARED_PREFIX_NO_DEDUP", "DIRECT_FULL_LIBRARY")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


rows = {method: json.loads((HERE / f"METRICS_{method}.json").read_text()) for method in METHODS}
base = rows["FRTC"]
summary = {
    "protocol_sha256": sha256(HERE / "PROTOCOL.json"),
    "runner_sha256": sha256(HERE / "benchmark_engineering.py"),
    "metrics": rows,
    "ratios_to_frtc": {
        method.lower(): {
            "transitions": row["transitions"] / base["transitions"],
            "wall_seconds": row["wall_seconds"] / base["wall_seconds"],
            "peak_python_heap": row["peak_python_heap_bytes"] / base["peak_python_heap_bytes"],
            "peak_rss": row["peak_rss_kib"] / base["peak_rss_kib"],
        } for method, row in rows.items() if method != "FRTC"
    }
}
(HERE / "ANALYSIS.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
