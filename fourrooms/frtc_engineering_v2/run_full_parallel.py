#!/usr/bin/env python3
"""Run the frozen full engineering study as pinned paired blocks."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG_PATH = HERE / "FULL_PROTOCOL.json"
CFG = json.loads(CFG_PATH.read_text())
METHODS = list(CFG["methods"])
RUNNER = HERE / "benchmark_v2.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def method_order(gate_count: int, repetition: int) -> list[str]:
    salt = CFG["protocol_name"]
    return sorted(METHODS, key=lambda method: hashlib.sha256(
        f"{salt}|{gate_count}|{repetition}|{method}".encode()).hexdigest())


def result_path(gate_count: int, repetition: int, method: str) -> Path:
    return HERE / "runs" / "full" / f"g{gate_count:03d}_r{repetition:02d}_{method}.json"


def existing_is_valid(path: Path, gate_count: int, repetition: int, method: str) -> bool:
    if not path.exists():
        return False
    row = json.loads(path.read_text())
    expected = {
        "phase": "full",
        "gate_count": gate_count,
        "repetition": repetition,
        "method": method,
        "protocol_sha256": sha256(HERE / "PROTOCOL.json"),
        "runner_sha256": sha256(RUNNER),
    }
    observed = {key: row.get(key) for key in expected}
    if observed != expected:
        raise RuntimeError(f"existing result does not match the locked apparatus: {path}")
    return True


def run_queue(core: int, blocks: list[tuple[int, int]]) -> dict[str, int]:
    env = dict(os.environ)
    env.update({key: str(value) for key, value in CFG["execution"]["thread_environment"].items()})
    completed = skipped = 0
    for gate_count, repetition in blocks:
        for method in method_order(gate_count, repetition):
            out = result_path(gate_count, repetition, method)
            if existing_is_valid(out, gate_count, repetition, method):
                skipped += 1
                continue
            cmd = [
                "taskset", "-c", str(core), sys.executable, str(RUNNER),
                "--phase", "full", "--method", method,
                "--gate-count", str(gate_count),
                "--maps", str(CFG["construct_valid_maps"]),
                "--repetition", str(repetition),
            ]
            subprocess.run(
                cmd, check=True, cwd=HERE.parent.parent, env=env,
                stdout=subprocess.DEVNULL,
            )
            completed += 1
        print(
            json.dumps({"core": core, "gate_count": gate_count,
                        "repetition": repetition, "block_complete": True}),
            flush=True,
        )
    return {"completed": completed, "skipped": skipped}


def main() -> int:
    blocks = [(gate, rep) for gate in CFG["gate_counts"]
              for rep in range(1, int(CFG["paired_repetitions"]) + 1)]
    blocks.sort(key=lambda item: hashlib.sha256(
        f"{CFG['protocol_name']}|{item[0]}|{item[1]}".encode()).hexdigest())
    cores = list(CFG["execution"]["physical_cpu_cores"])
    queues = [[] for _ in cores]
    for index, block in enumerate(blocks):
        queues[index % len(cores)].append(block)
    totals = {"completed": 0, "skipped": 0}
    with ThreadPoolExecutor(max_workers=len(cores)) as pool:
        futures = [pool.submit(run_queue, core, queue)
                   for core, queue in zip(cores, queues)]
        for future in as_completed(futures):
            result = future.result()
            for key in totals:
                totals[key] += result[key]
    print(json.dumps({**totals, "full_execution_complete": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
