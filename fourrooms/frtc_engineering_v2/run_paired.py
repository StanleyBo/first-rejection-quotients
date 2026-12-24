#!/usr/bin/env python3
"""Launch paired timing blocks in locked outcome-free method order."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "PROTOCOL.json").read_text())
METHODS = list(PROTOCOL["methods"])


def order_for(gate_count: int, repetition: int) -> list[str]:
    salt = PROTOCOL["protocol_name"]
    return sorted(METHODS, key=lambda method: hashlib.sha256(
        f"{salt}|{gate_count}|{repetition}|{method}".encode()).hexdigest())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    parser.add_argument("--gate-count", type=int, choices=tuple(PROTOCOL["gate_counts"]), action="append")
    args = parser.parse_args()
    phase_cfg = PROTOCOL[args.phase]
    gate_counts = args.gate_count or list(PROTOCOL["gate_counts"])
    env = dict(os.environ)
    env.update({key: str(value) for key, value in PROTOCOL["execution"]["thread_environment"].items()})
    for gate_count in gate_counts:
        for repetition in range(1, int(phase_cfg["paired_repetitions"]) + 1):
            for method in order_for(gate_count, repetition):
                cmd = [
                    "taskset", "-c", str(PROTOCOL["execution"]["cpu_affinity"]),
                    sys.executable, str(HERE / "benchmark_v2.py"),
                    "--phase", args.phase,
                    "--method", method,
                    "--gate-count", str(gate_count),
                    "--maps", str(phase_cfg["construct_valid_maps"]),
                    "--repetition", str(repetition),
                ]
                subprocess.run(cmd, check=True, cwd=HERE.parent.parent, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
