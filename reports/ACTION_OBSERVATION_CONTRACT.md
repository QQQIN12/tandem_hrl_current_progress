# Action / Observation Contract Evidence

## PhysicalSafeLower anchor

- Task: `ZYB-PhysicalSafeLower-v0`.
- Policy observation shape: 876.
- Action shape: 16 = 12 leg position + 4 wheel velocity; `arm_ik` is dimension 0 in this lower-body task.
- Physics dt: 0.0083333333 s; decimation: 4; environment step: 0.0333333333 s.
- USD loaded in the P0 log: `source/quadruped_arm/quadruped_arm/robots/assets/quadruped_arm_V3_tandem_inertia.usd`.
- Wheel radius: 0.11 m; track width: 0.4693 m; wheel signs: `(1, 1, 1, 1)`.
- P0 trace contains wheel target, actual velocity, effort target, applied torque, contact, body velocity, command, and termination fields.

## HRL event spotcheck

- Task: `TACTIC-HRL-Unified-v0`.
- Policy observation shape: 1003; hierarchy context shape: 529.
- Action shape: 63 = 12 leg position + 4 wheel velocity + 0 arm IK + 1 gripper + 46 hierarchy.
- Registered event/reward field evidence includes `tactic_object_contact`, `tactic_object_lift`, `tactic_object_transport`, `tactic_object_place`, `tactic_object_completion`, `tactic_release_readiness`, `tactic_intended_release`, and `tactic_release_quality`.
- Reset events include all six historical single-object reset paths; 2 env x 30 zero-action steps remained finite.

This file records interface presence only. It is not a success-rate or grasp-quality result.
