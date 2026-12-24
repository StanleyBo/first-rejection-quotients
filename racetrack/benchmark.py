"""Matched Racetrack evaluators; runtime and memory measured in separate passes."""
import argparse
import hashlib
import json
import platform
import random
import statistics
import time
import tracemalloc
from pathlib import Path
import racetrack_core as c

HERE = Path(__file__).resolve().parent
METHODS = ['direct', 'prefix_no_dedup', 'snapshot_memo', 'frtc']

def prepare(seed):
    cfg = c.protocol()
    track = c.make_track(seed)
    stale = c.stale_track(track, cfg['environment']['stale_planner_p_fail_offset'])
    effort = cfg['environment']['planner_effort']
    planner = c.bounded_rtdp(stale, effort, c.seed_of(seed, 'stale_planner'))
    fresh = c.bounded_rtdp(track, effort, c.seed_of(seed, 'fresh_planner'))
    return track, stale, planner, fresh, cfg['environment']['horizon']

def evaluate(data, seed, specs, method):
    track, stale, planner, fresh, horizon = data
    fallbacks = c.protocol()['library']['fallbacks']
    rows = {}; calls = transitions = 0
    if method == 'direct':
        for g in specs:
            for b in fallbacks:
                out = c.run_direct(track, stale, planner, fresh, g, b, seed, horizon)
                rows[(g['id'], b)] = (out['utility'], out['cost'], out['success'],
                                      out['collisions'], tuple(out['actions']))
                transitions += out['transitions']
        return rows, transitions, len(rows), 0
    state = track.start; t = 0; cost = 0.; collisions = 0; actions = []
    rng = random.Random(c.seed_of(seed, 'execution'))
    first = {}; snapshots = {}
    while t < horizon and not track.goal(state):
        action = c.raw_action(stale, planner, state)
        missing, gap, risk = c.features(track, stale, planner, state, action)
        for g in specs:
            if g['id'] not in first and c.gate_fires(g, t, missing, gap, risk):
                first[g['id']] = t
                if t not in snapshots:
                    snapshots[t] = c.Snapshot(state, t, cost, collisions, rng.getstate())
        actions.append(action)
        state, step_cost = track.sample(state, action, rng)
        cost += step_cost; collisions += int(step_cost > 1); t += 1
    transitions = t
    final_cost = c.finish(track, state, cost)
    raw = (c.normalized_utility(final_cost, track, horizon), final_cost,
           int(track.goal(state)), collisions, tuple(actions))
    cache = {}
    if method == 'frtc':
        for checkpoint, snapshot in snapshots.items():
            for b in fallbacks:
                out = c.continue_fallback(track, fresh, snapshot, b, horizon)
                cache[(checkpoint, b)] = out
                calls += 1; transitions += out['transitions']
    for g in specs:
        checkpoint = first.get(g['id'])
        for b in fallbacks:
            if checkpoint is None:
                rows[(g['id'], b)] = raw
                continue
            snapshot = snapshots[checkpoint]
            if method == 'frtc':
                out = cache[(checkpoint, b)]
            elif method == 'snapshot_memo':
                # Cache is scoped to this environment/planner/horizon. Full immutable
                # snapshot key uses Python hash AND equality, so collisions are safe.
                key = (snapshot.state, snapshot.t, snapshot.cost,
                       snapshot.collisions, snapshot.rng_state, b)
                if key not in cache:
                    cache[key] = c.continue_fallback(track, fresh, snapshot, b, horizon)
                    calls += 1; transitions += cache[key]['transitions']
                out = cache[key]
            else:
                out = c.continue_fallback(track, fresh, snapshot, b, horizon)
                calls += 1; transitions += out['transitions']
            rows[(g['id'], b)] = (out['utility'], out['cost'], out['success'],
                out['collisions'], tuple(actions[:checkpoint] + out['actions']))
    return rows, transitions, calls, len(snapshots)

def main():
    p = argparse.ArgumentParser(); p.add_argument('--instances', type=int, default=32)
    p.add_argument('--repeats', type=int, default=5); p.add_argument('--out', default='results.json')
    args = p.parse_args()
    specs = c.gate_specs(c.protocol())
    libraries = {'full32': specs, 'atomic19': [s for s in specs if '_or_' not in s['kind']]}
    records = []; checks = 0
    for seed in range(20801001, 20801001 + args.instances):
        data = prepare(seed)
        for library, gates in libraries.items():
            reference = evaluate(data, seed, gates, 'direct')[0]
            for method in METHODS:
                result = evaluate(data, seed, gates, method)
                assert result[0] == reference, (seed, library, method)
                checks += len(reference)
            for repeat in range(args.repeats):
                order = METHODS.copy(); random.Random(c.seed_of(seed, library, repeat)).shuffle(order)
                for method in order:
                    start = time.perf_counter()
                    result = evaluate(data, seed, gates, method)
                    wall = time.perf_counter() - start
                    assert result[0] == reference
                    records.append(dict(seed=seed, library=library, repeat=repeat,
                        method=method, seconds=wall, transitions=result[1], calls=result[2]))
            for method in METHODS:
                tracemalloc.start()
                result = evaluate(data, seed, gates, method)
                _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
                records.append(dict(seed=seed, library=library, method=method,
                                    peak_python_bytes=peak))
        print(f'completed {seed}', flush=True)
    summary = {}
    for library in libraries:
        summary[library] = {}
        for method in METHODS:
            rr = [r for r in records if r['library']==library and r['method']==method]
            timed = [r for r in rr if 'seconds' in r]
            per_seed = [statistics.median(r['seconds'] for r in timed if r['seed']==seed)
                        for seed in range(20801001, 20801001+args.instances)]
            summary[library][method] = dict(median_instance_seconds=statistics.median(per_seed),
                total_transitions=sum(r['transitions'] for r in timed if r['repeat']==0),
                total_calls=sum(r['calls'] for r in timed if r['repeat']==0),
                median_peak_python_bytes=statistics.median(r['peak_python_bytes'] for r in rr if 'peak_python_bytes' in r))
    files = [Path(__file__), HERE/'racetrack_core.py', HERE/'PROTOCOL.json', *sorted((HERE/'vendor/ramp').glob('*.py'))]
    payload = dict(instances=args.instances, repeats=args.repeats, seed_start=20801001,
        exact_policy_checks=checks, max_abs_error=0, python=platform.python_version(),
        platform=platform.platform(), source_sha256={str(f.relative_to(HERE)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        summary=summary, records=records)
    (HERE/args.out).write_text(json.dumps(payload, indent=2)+'\n')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__': main()
