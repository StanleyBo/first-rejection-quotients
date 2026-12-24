# Native RWARE gate-by-recovery ranking study

Formal paired instances: 512 (256 per layout).
Exact direct/FRTC trace comparisons passed: 12,288.

## Prespecified primary endpoint

Across the two layouts, 0.000 of gate-pair by fallback-pair comparisons met the prespecified practical reversal rule (both directional differences at least 0.25 deliveries and opposite signs). Equal-layout paired instance-bootstrap 95% CI: [0.000, 0.006].

A positive reversal fraction describes rank changes across recovery controllers under native simulator trajectories. It does not imply the event caused a reversal or that one monitor is generally superior.

## Exactness and scope

The direct online evaluator and FRTC were run from the same seeded initial contexts. Complete traces and returns were compared for every policy. All formal seeds and both layouts are retained. The exploratory congestion strata use a pre-intervention advice trajectory and are descriptive associations.

The study uses fixed centralized heuristic controllers in two small RWARE layouts. It does not establish performance for learned or decentralized control, larger warehouses, or physical deployments.
