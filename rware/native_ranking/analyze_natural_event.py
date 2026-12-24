"""Prespecified paired rank-reversal analysis for the frozen native study."""
import itertools
import json
from pathlib import Path

import numpy as np

import warehouse_core as w

ROOT = Path(__file__).resolve().parent
ROWS = [json.loads(line) for line in (ROOT / "results" / "FORMAL_INSTANCES.jsonl").open() if line.strip()]
RNG = np.random.default_rng(w.CFG["analysis"]["bootstrap_seed"])
GATES = next(iter(w.CFG["libraries"].values()))
FALLBACKS = w.CFG["fallbacks"]
EPSILON = float(w.CFG["analysis"]["practical_reversal_margin_deliveries"])
DRAWS = int(w.CFG["analysis"]["bootstrap_draws"])

def tau_b(x, y):
    concordant = discordant = ties_x = ties_y = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        a, b = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
        if a == 0 and b == 0:
            continue
        if a == 0:
            ties_x += 1
        elif b == 0:
            ties_y += 1
        elif a == b:
            concordant += 1
        else:
            discordant += 1
    denom = ((concordant + discordant + ties_x) *
             (concordant + discordant + ties_y)) ** 0.5
    return (concordant - discordant) / denom if denom else 0.0

def pack(layout):
    rows = [r for r in ROWS if r["layout"] == layout]
    arr = np.array([[[r["deliveries"][g][f] for f in FALLBACKS] for g in GATES]
                    for r in rows], dtype=float)
    if not rows or len(rows) != w.CFG["seed_blocks"]["formal"]["n_per_layout"]:
        raise ValueError(f"Unexpected row count for {layout}: {len(rows)}")
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate seeds in {layout}")
    return rows, arr

def reversal_fraction(means):
    reversed_count = 0
    denominator = 0
    details = []
    for gi, gj in itertools.combinations(range(len(GATES)), 2):
        for fi, fj in itertools.combinations(range(len(FALLBACKS)), 2):
            a = means[gi, fi] - means[gj, fi]
            b = means[gi, fj] - means[gj, fj]
            reversed_pair = abs(a) >= EPSILON and abs(b) >= EPSILON and a * b < 0
            if reversed_pair:
                reversed_count += 1
            denominator += 1
            details.append({"gate_pair": [GATES[gi],GATES[gj]],
                "fallback_pair": [FALLBACKS[fi],FALLBACKS[fj]],
                "mean_difference_first_fallback": float(a),
                "mean_difference_second_fallback": float(b),
                "practical_reversal": bool(reversed_pair)})
    return reversed_count / denominator, reversed_count, denominator, details

def primary(layout_data):
    observed = {}
    draws_by_layout = {}
    for layout, (rows, arr) in layout_data.items():
        frac, count, den, details = reversal_fraction(arr.mean(axis=0))
        observed[layout] = {"fraction": frac, "reversed_comparisons": count,
                            "eligible_comparisons": den,"details":details}
        n = len(rows)
        boot = np.empty(DRAWS)
        for b in range(DRAWS):
            idx = RNG.integers(0, n, size=n)
            boot[b] = reversal_fraction(arr[idx].mean(axis=0))[0]
        draws_by_layout[layout] = boot
    pooled = np.mean(np.stack(list(draws_by_layout.values())), axis=0)
    point = float(np.mean([v["fraction"] for v in observed.values()]))
    return {"layout_results": observed, "equal_layout_mean_fraction": point,
            "paired_cluster_bootstrap_95ci": [float(x) for x in np.quantile(pooled, [.025,.975])],
            "bootstrap_draws": DRAWS, "practical_margin_deliveries": EPSILON,
            "comparison_definition": "28 unordered gate pairs x 3 unordered fallback pairs per layout"}

def rank_results(layout_data):
    out = {}
    for layout, (_, arr) in layout_data.items():
        means = arr.mean(axis=0)
        out[layout] = {
            "mean_deliveries_by_gate_fallback": {
                g: {f: float(means[i,j]) for j,f in enumerate(FALLBACKS)}
                for i,g in enumerate(GATES)},
            "gate_rankings_best_to_worst": {
                f: [GATES[i] for i in np.argsort(-means[:,j])]
                for j,f in enumerate(FALLBACKS)},
            "kendall_tau_b_between_fallback_rankings": {
                f"{fa}_vs_{fb}": tau_b(means[:,i], means[:,j])
                for (i,fa),(j,fb) in itertools.combinations(list(enumerate(FALLBACKS)),2)},
            "natural_event_prevalence_on_advice": {
                tag: float(np.mean([r["events_on_advice"][tag] for r in layout_data[layout][0]]))
                for tag in w.CFG["natural_event_labels"]},
            "mean_frtc_direct_transition_ratio": float(np.mean([
                r["direct_transitions"] / max(1,r["frtc_transitions"])
                for r in layout_data[layout][0]])),
            "all_exact_trace_checks_passed": all(
                r["exact_returns"] == len(GATES)*len(FALLBACKS) and
                r["exact_traces"] == len(GATES)*len(FALLBACKS)
                for r in layout_data[layout][0])
        }
    return out

def congestion_strata(layout_data):
    out = {}
    for layout, (rows, arr) in layout_data.items():
        out[layout] = {}
        for label in (False, True):
            ids = np.array([i for i,r in enumerate(rows)
                            if r["events_on_advice"]["congestion"] is label], dtype=int)
            if not len(ids):
                out[layout][str(label)] = {"n": 0}
                continue
            sub = arr[ids]
            contrasts = {}
            for gi,g in enumerate(GATES):
                if g == "accept":
                    continue
                d = np.mean(sub[:,gi,:] - sub[:,GATES.index("accept"),:], axis=1)
                boot = np.array([np.mean(d[RNG.integers(0,len(d),len(d))])
                                 for _ in range(DRAWS)])
                contrasts[g] = {"mean_difference_vs_accept": float(np.mean(d)),
                    "pointwise_95ci": [float(x) for x in np.quantile(boot,[.025,.975])]}
            out[layout][str(label)] = {"n": int(len(ids)), "gate_minus_accept": contrasts}
    return out

def main():
    expected = len(w.CFG["layouts"]) * w.CFG["seed_blocks"]["formal"]["n_per_layout"]
    if len(ROWS) != expected:
        raise ValueError(f"Expected {expected} formal rows; found {len(ROWS)}")
    layout_data = {layout: pack(layout) for layout in w.CFG["layouts"]}
    result = {"primary_native_ranking_reversals": primary(layout_data),
        "layout_and_fallback_rankings": rank_results(layout_data),
        "exploratory_advice_baseline_congestion_strata": congestion_strata(layout_data),
        "n_instances": len(ROWS), "gates": GATES, "fallbacks": FALLBACKS,
        "scope": "Native RWARE dynamics, fixed heuristic controllers, two small layouts; event strata are descriptive, not causal."}
    (ROOT / "results" / "ANALYSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    p = result["primary_native_ranking_reversals"]
    report = ["# Native RWARE gate-by-recovery ranking study", "",
        f"Formal paired instances: {len(ROWS)} ({w.CFG['seed_blocks']['formal']['n_per_layout']} per layout).",
        f"Exact direct/FRTC trace comparisons passed: {sum(r['exact_traces'] for r in ROWS):,}.",
        "", "## Prespecified primary endpoint", "",
        f"Across the two layouts, {p['equal_layout_mean_fraction']:.3f} of gate-pair by fallback-pair comparisons met the prespecified practical reversal rule (both directional differences at least {EPSILON:g} deliveries and opposite signs). Equal-layout paired instance-bootstrap 95% CI: [{p['paired_cluster_bootstrap_95ci'][0]:.3f}, {p['paired_cluster_bootstrap_95ci'][1]:.3f}].",
        "", "A positive reversal fraction describes rank changes across recovery controllers under native simulator trajectories. It does not imply the event caused a reversal or that one monitor is generally superior.",
        "", "## Exactness and scope", "",
        "The direct online evaluator and FRTC were run from the same seeded initial contexts. Complete traces and returns were compared for every policy. All formal seeds and both layouts are retained. The exploratory congestion strata use a pre-intervention advice trajectory and are descriptive associations.",
        "", "The study uses fixed centralized heuristic controllers in two small RWARE layouts. It does not establish performance for learned or decentralized control, larger warehouses, or physical deployments.", ""]
    (ROOT / "results" / "REPORT.md").write_text("\n".join(report))
    print("\n".join(report[:8]))

if __name__ == "__main__":
    main()
