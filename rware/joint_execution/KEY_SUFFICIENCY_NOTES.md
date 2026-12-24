# What the new key tests do and do not establish

The full-snapshot baseline is intentionally a strong correct comparator. It
includes simulator RNG, all robot/shelf/request states and controller memory.
Its key bytes are built once per checkpoint. The FRTC index key is local to a
single fixed backbone, not a globally valid time-only cache key.

`test_snapshot.py` executes counterexamples on disjoint test seeds:

1. Same visible physical checkpoint but different simulator RNG can generate
   different replacement requests on the next native delivery. A key omitting
   RNG is insufficient for **pathwise equality under the declared restored-RNG
   coupling**. This does not mean physical state fails to define the correct
   marginal stochastic transition law.
2. Same physical state and RNG but different sticky task-assignment memory can
   select different joint actions. A controller that reads that memory needs
   it represented in its continuation key or otherwise determined by the key.

The full restore test resumes 24 stochastic/controller-memory cases exactly.
Gate enumeration checks and the formal independent-direct comparison test the
implementation. Neither finite tests nor an unqueried-coordinate argument
establish a new automatic minimal-key inference theorem.

A further theoretical advance would need a constructive state projection rule
with explicit read dependencies and a proof that omitted state cannot alter
the continuation payload. For full-state trace reconstruction, untouched omitted
fields also need a frame reconstruction rule; equal returns alone are weaker.
This remains a research task and is not silently promoted to a proved result.
