# Highest-standard follow-up: RWARE joint execution

This is a new experiment, separate from the existing AAAI and AAMAS v3 evidence.
RWARE 2.0.0 is an external robotic-warehouse simulator; our centralized rule-based
controllers are experimental baselines, not established production controllers.
Native request replacement and congestion supply distribution changes. There
are no injected obstacles, curated failure outcomes, or discarded low-reuse seeds.

Protocol is written before pilot outcomes. Pilot verifies legality, restoration,
trace equality and estimates runtime; it cannot justify thresholds selected for
positive results. Formal code and protocol hashes are locked before formal runs.
Selection/audit/timing/pilot blocks are disjoint and both layouts are reported.
The low-reuse timing library is retained even if FRTC offers no benefit.

The complete snapshot memoizer serializes a snapshot only once per checkpoint,
then caches by bytes plus fallback identity. It uses equality-safe bytes keys,
not a lossy digest or nominal gate identifier. FRTC uses the time index only
within a common backbone. Both share simulator and recovery implementations.
An independent direct execution loop verifies full semantic traces.

Scope: shared policy means a centralized joint controller for all robots. This
tests joint-state sufficiency, not decentralized communication or learned agents.
Gate observation is privileged full simulator state, equally for all evaluators.
An absence of selection benefit or positive compression is retained.

Environment packages are isolated under `vendor/`; no global installation changed.
The historical FourRooms external environment source was not found; its old
results must not be described as rerun by this follow-up.
