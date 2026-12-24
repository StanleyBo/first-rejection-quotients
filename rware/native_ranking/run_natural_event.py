"""Run frozen native-event gate-by-recovery experiments and exactness checks."""
import hashlib
import json
from pathlib import Path

import warehouse_core as w

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "FORMAL_INSTANCES.jsonl"
STATUS = ROOT / "results" / "RUN_STATUS.json"
TAGS = w.CFG["natural_event_labels"]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def advice_events(layout, seed):
    ctx = w.make_context(layout, seed)
    any_seen = {tag: False for tag in TAGS}
    first_seen = {tag: None for tag in TAGS}
    while ctx.env._cur_steps < w.CFG["horizon"]:
        feat = w.features(ctx)
        for tag in TAGS:
            if feat[tag]:
                any_seen[tag] = True
                if first_seen[tag] is None:
                    first_seen[tag] = ctx.env._cur_steps
        _, done = w.advance(ctx, "advice")
        if done:
            break
    return any_seen, first_seen

def run_one(layout, seed, gates):
    events, event_first = advice_events(layout, seed)
    initial = w.make_context(layout, seed)
    direct = w.evaluate(initial, gates, "direct")
    frtc = w.evaluate(initial, gates, "frtc")
    keys = sorted(direct["values"])
    for key in keys:
        if direct["values"][key] != frtc["values"][key]:
            raise AssertionError(f"return mismatch {layout} {seed} {key}")
        if direct["traces"][key] != frtc["traces"][key]:
            raise AssertionError(f"trace mismatch {layout} {seed} {key}")
    outcomes = {}
    for gate in gates:
        outcomes[gate] = {
            fallback: direct["values"][gate + "|" + fallback]
            for fallback in w.CFG["fallbacks"]
        }
    return {
        "layout": layout,
        "seed": seed,
        "events_on_advice": events,
        "first_event_step": event_first,
        "gate_first_rejection": direct["first"],
        "deliveries": outcomes,
        "direct_transitions": direct["transitions"],
        "frtc_transitions": frtc["transitions"],
        "frtc_continuation_calls": frtc["calls"],
        "exact_returns": len(keys),
        "exact_traces": len(keys),
    }

def main():
    blocks = w.CFG["seed_blocks"]
    start = blocks["formal"]["start"]
    n = blocks["formal"]["n_per_layout"]
    gate_map = w.CFG["libraries"]
    gates = next(iter(gate_map.values()))
    STATUS.write_text(json.dumps({"stage": "running", "completed": 0,
        "expected": n * len(w.CFG["layouts"]), "source_sha256": {
            "PROTOCOL.json": sha(ROOT / "PROTOCOL.json"),
            "warehouse_core.py": sha(ROOT / "warehouse_core.py"),
            "run_natural_event.py": sha(Path(__file__)),
        }}, indent=2) + "\n")
    completed = 0
    with OUT.open("w") as sink:
        for li, layout in enumerate(w.CFG["layouts"]):
            for j in range(n):
                seed = start + li * 1000 + j
                row = run_one(layout, seed, gates)
                sink.write(json.dumps(row, sort_keys=True) + "\n")
                sink.flush()
                completed += 1
                if completed % 16 == 0:
                    STATUS.write_text(json.dumps({"stage": "running",
                        "completed": completed, "expected": n * len(w.CFG["layouts"])},
                        indent=2) + "\n")
    STATUS.write_text(json.dumps({"stage": "complete", "completed": completed,
        "expected": n * len(w.CFG["layouts"]), "source_sha256": {
            "PROTOCOL.json": sha(ROOT / "PROTOCOL.json"),
            "warehouse_core.py": sha(ROOT / "warehouse_core.py"),
            "run_natural_event.py": sha(Path(__file__)),
        }}, indent=2) + "\n")
    print(json.dumps({"stage": "complete", "instances": completed,
        "exact_policy_traces": completed * len(gates) * len(w.CFG["fallbacks"]),
        "output": str(OUT)}))

if __name__ == "__main__":
    main()
