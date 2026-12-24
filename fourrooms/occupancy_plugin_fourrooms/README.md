# FourRooms occupancy plug-in diagnostic

This analysis was defined after the unified confirmation and is therefore a
diagnostic, not a frozen primary endpoint.  It replays the retained confirmation
seeds in an exact finite-state simulator, validates every replayed policy outcome
against the frozen episode log, and instantiates the occupancy-reversal bound for
the no-ascent versus radius contrast under local fallback.

The reference law is the paired always-accept/local trajectory distribution.
Histories include the map seed, severity, physical state, event-modified obstacle
set, terminal status, and the counterfactual latch state of the gate being
evaluated.  This makes the empirical finite-state total variation exact for the
declared reference law rather than an estimate from unpaired trajectory samples.

Both the theorem's coarse `K * (Omega_1 + Omega_2)` correction and a timewise
`sum K_{j,t} TV_{j,t}` refinement are reported.  A one-step construction shows
that the coarse inequality can be tight in the worst case.
