# Phase 0 Decision

## Decision: PASS_WITH_ENVELOPE

The new-server migration and Phase 0 evidence gates pass within the following envelope:

- The stable anchor completed 4 env x 300 steps with the documented low-speed grid and zero actions.
- Current max tilt was 0.03259 rad versus approximately 0.03430 rad in the retained historical 4-env long trace. `bad_contact`, `tilt`, and `low_height` were zero; the only observed done was normal timeout.
- Summary, per-env, and trace CSVs had zero non-finite numeric values. Wheel target, actual velocity, torque, contact, and termination fields were present.
- HRL event spotcheck passed reset/step, required event/reward-field registration, and finite output checks.

## Envelope and boundary

- Runtime is validated with `--headless --experience /workspace/isaaclab/apps/isaaclab.python.kit`; a bare `isaaclab.python.headless.kit` does not expose the replicator dependency needed by the environment seed path.
- The yaw channel remains weak: the P0 trace used `wz=-0.1` rad/s and body yaw-rate response stayed near zero on average. This is the known handover limitation, not a migration failure.
- This decision does not claim grasp/placement success, ATEC equivalence, visual performance, or HRL generalization. The HRL check was a contract/field spotcheck only.

## Next stage

Proceed to Phase 1 yaw-authority classification (Y0-Y5) with the current safe actuator path. Do not train, tune PPO, increase differential authority, or modify the frozen HRL hierarchy as part of this decision.
