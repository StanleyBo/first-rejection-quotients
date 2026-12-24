"""One isolated method measurement; exact outputs are checked by run.py."""
import gc
import json
import pickle
import resource
import sys
import time
from pathlib import Path
import warehouse_core as w

layout, library, seed, method, output = sys.argv[1:]
seed = int(seed)
gates = w.CFG['libraries'][library]
# Same disjoint warmup for all methods. Warmup outputs are discarded, not analyzed.
warm = w.make_context(layout, 20979001 + list(w.CFG['layouts']).index(layout))
w.evaluate(warm, gates, method)
del warm
initial = w.make_context(layout, seed)
gc.collect()
start = time.perf_counter_ns()
result = w.evaluate(initial, gates, method)
elapsed = (time.perf_counter_ns() - start) / 1e9
result['measurement'] = {
    'seconds': elapsed,
    'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
}
with Path(output).open('wb') as sink:
    pickle.dump(result, sink, protocol=5)
print(json.dumps({'method': method, **result['measurement']}), flush=True)
