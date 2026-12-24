# Fair snapshot-memoization comparison

Run `python3 benchmark.py --instances 32 --repeats 5 --out results_final.json`
then `python3 analyze.py` in this directory. The second command generates the
main-paper table and paired-bootstrap timing analysis.
Fresh seeds 20801001–20801032 are fixed before execution. No instance filtering.
Full library: original 32 gates × 3 fallbacks; sensitivity: 19 atomic gates × 3.
The atomic subset removes compositions; it is not a structurally independent library.

All four evaluators use the same simulator, precomputed planners, gates, fallback
function, RNG-state restore and output representation. Preparation of the fixed
planners is excluded equally; backbone generation, feature/gate evaluation,
snapshot creation, cache operations, fallback simulation and output construction
are included. Timing uses five repeats in seeded shuffled order in one process.
Python allocation peaks are measured in separate untimed passes with tracemalloc;
they exclude already-prepared planners and are not total-process RSS.

The memoizer uses full immutable snapshot tuples and fallback identity, with a
cache local to one fixed environment/planner/horizon. It does not use the FRTC
time-index key. Tuple equality protects against hash collisions. FRTC batches
distinct first-rejection-index/fallback pairs. Both share prefix-discovery code
and the continuation executor to isolate the cache policy rather than simulator
implementation differences. No-dedup executes every nominal rejecting pair.
Direct executes every policy from the start. Equality checks compare utility,
total cost, success, collisions and complete executed action sequences.
These checks do not separately record all state/reward tokens.

`results.json` is the preliminary run using the historical direct runner's
unnecessary post-latch feature computations. It is retained for provenance
only; manuscript numbers use `results_final.json`, in which direct stops
querying after the latch. Returns and transition counts were unchanged.

This is a new engineering comparison, not a rerun of historical FourRooms
timings or evidence of improved policy selection. Source hashes accompany results.
