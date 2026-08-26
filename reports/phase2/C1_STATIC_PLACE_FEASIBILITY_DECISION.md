# P2-SO-C1 static physical placement feasibility decision

Date: 2026-08-19

Decision: real rigid-body static placement is physically feasible on a local
curriculum target, but the deterministic teacher does not pass the C1 placement
screening gate. Freeze the atomic-release teacher as the nominal action and move
to one bounded learned-residual cycle. Stop manual timing/physics tuning.

## Scope correction

The mainline target is at `(0.65, 0.45, 0.82)` while the fixed curriculum base
is near `(-0.044, -0.034)`, a horizontal separation of about 0.84 m. Static-arm
reach to that target was not established. Runbook P2.1b requires geometric
feasibility before training, so C1 uses a clearly labeled local target at
`(-0.40, 0.24, 0.70)`. The mainline target remains unchanged in source and is
reserved for later base/carry integration.

Every valid probe begins with the natural C0 grasp and moves the same dynamic
rigid object through carry, descend, physical gripper opening, target contact,
and settle. There are no object pose writes after reset, no adhesion/fixed
joint, and no physics-parameter sweep.

## Candidate evidence

| Candidate | Episodes | Target support | Release | Settled | Placement | Main issue |
|---|---:|---:|---:|---:|---:|---|
| contact-level slow release | 4 | 4/4 | 3/4 | 2/4 | 2/4 | 66/107-step finger-platform collisions in two envs |
| 18 mm hover, 55-step slow release | 8 | 8/8 | 1/8 | 1/8 | 1/8 | object detached before release request armed |
| 18 mm hover, atomic release | 8 | 8/8 | 7/8 | 7/8 | 5/8 | two settled objects outside 0.05 m XY tolerance |
| pose/speed readiness gate | 16 | 16/16 | 1/16 | 1/16 | 1/16 | only 3/16 triggered; waiting induced oscillation/drop |

The atomic-release candidate is retained. Release and settle are 87.5%, above
the runbook C1 screening thresholds of 85% and 80%. Placement is 62.5%, below
the 75% threshold, so C1 is not passed. The two non-placement outcomes had final
XY errors 0.07175 m and 0.05696 m; the 0.05 m tolerance is not widened.

## Causal decision

- Reachability is not the current blocker: the atomic candidate reached target
  support in 8/8 episodes.
- Slow aperture interpolation is rejected because it violates event ordering:
  physical detachment occurs before release is armed.
- State-waiting readiness is rejected because the nominal hold controller is
  not stable enough to satisfy the gate across environments.
- Further millimeter/timing tweaks would be blind parameter search. The next
  causal layer is a learned bounded residual for target alignment and release
  robustness around the atomic nominal.

## Evidence

- `reports/phase2/static_place_feasibility_seed71_try3/summary.json`
- `reports/phase2/static_place_feasibility_hover_release_seed72_try1/summary.json`
- `reports/phase2/static_place_feasibility_atomic_release_seed73_try1/summary.json`
- `reports/phase2/static_place_feasibility_readiness_seed74_try1/summary.json`
- `scripts/phase2_static_place_physical_feasibility.py`

The scripted stage and privileged release schedule are teacher/curriculum
assistance. They cannot be actor inputs in the final HRL chain; learned Skill
termination and upper Task/Skill transitions must replace them during C4
assistance removal.

