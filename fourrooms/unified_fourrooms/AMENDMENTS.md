# Protocol amendments

## v1 to v1.1 — apparatus-only correction before discovery

- Trigger: the two-map smoke run made every medium-severity cell invalid.
- Cause: `displacement_steps` and `path_lookahead` were both 4, so the
  deterministic displacement endpoint equaled the proposed wall cell.
- Change: medium `path_lookahead` changed from 4 to 5.
- Unchanged: hypotheses, factors, gates, fallbacks, outcomes, inference,
  discovery seeds, and confirmation seeds.
- Outcome access: no formal discovery or confirmation run existed.  The failed
  smoke output remains in `discovery/` until replaced and is not evidence.

## v1.1 to v2 — construct-validity redesign after negative discovery

- Trigger: on the 160-map v1.1 discovery block, the prespecified local-fallback
  no-ascent-minus-radius contrast stayed nonnegative under both support and
  content interventions.  The desired same-environment reversal was absent.
- Diagnosis: blocking a fixed-lookahead path cell did not guarantee that the
  frozen value field would lead into a locally misleading state.
- Change: content failure now selects, without policy outcomes, a future path
  cell that is the unique strict-ascent successor of its predecessor and whose
  removal preserves start-to-goal reachability.  Severity indexes early,
  middle, and late thirds of this admissible-pair set.  Patch half-width changes
  from 8 to 18 to keep content events inside common message support.
- Discovery: v2 uses new seeds beginning at 20321001.  The v1.1 results are
  retained in `discovery_v1_1/` as a negative exploration.
- Confirmation: the originally reserved seeds beginning at 20311001 remain
  untouched.  Hypotheses, gates, fallbacks, outcomes, and inference are
  unchanged.
