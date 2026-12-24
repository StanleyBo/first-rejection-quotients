"""Independent event-prevalence pilot; these seeds never enter formal analysis."""
import json
from pathlib import Path

import warehouse_core as w

ROOT = Path(__file__).resolve().parent
TAGS = w.CFG["natural_event_labels"]

def observe(layout, seed):
    ctx = w.make_context(layout, seed)
    first = {tag: None for tag in TAGS}
    counts = {tag: 0 for tag in TAGS}
    while ctx.env._cur_steps < w.CFG["horizon"]:
        feat = w.features(ctx)
        for tag in TAGS:
            if feat[tag]:
                counts[tag] += 1
                if first[tag] is None:
                    first[tag] = ctx.env._cur_steps
        _, done = w.advance(ctx, "advice")
        if done:
            break
    return {"layout": layout, "seed": seed,
            "steps": ctx.env._cur_steps, "first": first, "counts": counts}

def main():
    n = w.CFG["seed_blocks"]["pilot"]["n_per_layout"]
    start = w.CFG["seed_blocks"]["pilot"]["start"]
    rows = []
    for li, layout in enumerate(w.CFG["layouts"]):
        for j in range(n):
            rows.append(observe(layout, start + li * 1000 + j))
    summary = {}
    for layout in w.CFG["layouts"]:
        subset = [r for r in rows if r["layout"] == layout]
        summary[layout] = {
            "n": len(subset),
            "event_prevalence": {
                tag: sum(r["first"][tag] is not None for r in subset) / len(subset)
                for tag in TAGS
            },
            "event_step_medians": {
                tag: sorted(r["first"][tag] for r in subset if r["first"][tag] is not None)
                     [max(0, (sum(r["first"][tag] is not None for r in subset) - 1) // 2)]
                if any(r["first"][tag] is not None for r in subset) else None
                for tag in TAGS
            },
        }
    out = {"pilot_only": True, "rows": rows, "summary": summary,
           "interpretation": "Event rates guide stratum feasibility only; no policy outcomes or formal inference are inspected."}
    (ROOT / "results" / "PILOT_EVENT_PREVALENCE.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
