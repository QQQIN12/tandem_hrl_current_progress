# Phase 1: command teacher, joint PPO student, and action-path shields

This report records the lower-body policy-path experiments. It deliberately
separates Kit startup status from control status. No USD, actuator, damping,
wheel radius, track width, or PPO hyperparameter sweep was performed in this
set of tests.

## Common test contract

- Project: `tandem_hrl_current_progress`
- Environment: `ZYB-PhysicalSafeCommandJointStudentLower-v0` unless stated
- Platform: current four-wheel-leg asset; arm and upper HRL layers frozen
- Checkpoint for evaluation: `logs/rsl_rl/maniploco/2026-08-19_01-17-28_command_joint_student_teacher200/model_199.pt`
- Evaluation: 4 environments, 300 steps, `step_dt=0.03333333333333333 s`
- Command grid, in environment order:
  - env0: `(vx,wz)=(-0.25,-0.10)`
  - env1: `(vx,wz)=(-0.25,+0.10)`
  - env2: `(vx,wz)=(+0.25,-0.10)`
  - env3: `(vx,wz)=(+0.25,+0.10)`
- Kit invocation: full headless experience, `omni.replicator.core` enabled,
  hang detector disabled.
- Acceptance remains: all four commanded yaw signs correct, authority ratio
  `abs(mean body_wz)/abs(command_wz) >= 0.25` in every nonzero-yaw case,
  bounded oscillation, and no bad-contact/tilt/low-height termination.

## Test outcomes

| ID | Test | Runtime status | Control result | Decision |
|---|---|---:|---|---|
| CT-01 | `PhysicalSafeCommandTeacherLower`, zero actions, 4x300 | 0 | Differential wheel target exists, residual is zero, but body yaw authority is only `0.0067--0.0279` of command | Safety pass; authority fail |
| JS-TR-01 | Joint student training, 32 env, 200 iterations, seed 42, multi-teacher, 153600 env steps | 0 | Checkpoints 0/50/100/150/199 produced; no NaN/Inf; no failure terminations during train; final `error_vel_xy=0.1821`, `error_vel_yaw=0.2910`, `teacher_ensemble_match=0.0083` | Candidate only; no success claim |
| JS-EV-01 | `model_199`, original joint student, 4x300 | 0 | Authority appears, but only 2/4 mean yaw signs are correct for the tested grid; ranges reach about `[-0.83,+0.99]` rad/s | Fail |
| JS-GATE-01 | Same `model_199`, command-rate gates enabled | 124 | Stopped at Kit scene initialization; no environment-complete line and no rollout CSV | Invalid control test; startup failure |
| JS-GATE-02 | Same as JS-GATE-01, one bounded retry with independent outputs | 0 | 3/4 yaw signs correct; error reduced in env0/env1/env3, but env2 remains below authority gate and oscillation/torque saturation remain | Partial improvement; fail acceptance |
| JS-LEG-01 | Leg-only residual ablation, same checkpoint | 124 | Config parsed, then stopped at the same Kit initialization region; no rollout CSV | No algorithm conclusion |
| JS-PROJ-01 | Side-average wheel-residual projection, same checkpoint | 124 | Config parsed, then stopped at the same Kit initialization region; no rollout CSV | No algorithm conclusion |

## Joint student A/B data

The following values are from the raw per-environment CSV files. `wz` is
body yaw rate in rad/s; `wz_err` is the evaluator's mean yaw tracking error.

| Env | Command `(vx,wz)` | Original mean `wz` | Original range | Original `wz_err` | Gated mean `wz` | Gated range | Gated `wz_err` | Wheel gate mean | Leg gate mean |
|---:|---|---:|---|---:|---:|---|---:|---:|---:|
| 0 | `(-0.25,-0.10)` | -0.041743 | [-0.728494, 0.776544] | 0.120148 | -0.087263 | [-1.305043, 0.252009] | 0.072631 | 0.868258 | 0.829467 |
| 1 | `(-0.25,+0.10)` | -0.026017 | [-0.831163, 0.988290] | 0.167993 | +0.070912 | [-0.262336, 0.461181] | 0.043724 | 0.910099 | 0.852944 |
| 2 | `(+0.25,-0.10)` | -0.016790 | [-0.836112, 0.928338] | 0.142557 | +0.021950 | [-0.578361, 0.939761] | 0.263998 | 0.522120 | 0.519121 |
| 3 | `(+0.25,+0.10)` | -0.031552 | [-0.750088, 0.850646] | 0.192145 | +0.091093 | [-0.595739, 1.118730] | 0.149489 | 0.728259 | 0.686684 |

Gated test safety fields were clean for all four environments: bad contact,
tilt, and low-height termination means were zero; only the normal timeout
appeared (`0.003333` per environment). Wheel applied-torque maxima reached
the configured simulation effort limit `8.0` in every environment. That is an
observed saturation signal, not evidence that the limit should be changed.

The gated retry used one fixed shield (`command_rate_error_limit=0.25`,
`command_rate_gate_width=0.08`). The gate was active for residual safety, but
it did not guarantee a stable/following chassis: env2 had the wrong sign and
the yaw range in env0/env3 became larger than the original range.

## Interpretation and next algorithmic gate

The evidence supports the narrower conclusion that the previous lower-level
policy/action contract was inadequate: a deterministic wheel command alone
did not produce yaw authority with frozen legs, while unrestricted joint PPO
produced authority but oscillated. It does **not** prove that the PPO optimizer
implementation itself is broken. The current failure can still be caused by
an over-capable/poorly structured action residual, teacher schedule, reward
credit assignment, or missing command-conditioned coordination.

The next approved strategy is staged and structural:

1. Train the leg-coordination student with the analytic wheel teacher fixed
   (`PhysicalSafeCommandLegOnlyStudentLowerEnvCfg`).
2. After a four-quadrant gate, enable a symmetry-preserving wheel residual
   projection (`[left,right,left,right]`) and train the joint student.
3. Keep the upper HRL/arm layers frozen until the lower policy passes the
   four-quadrant standing-and-following gate.

The leg-only and projected environments are implemented and statically
validated, but their runtime evaluations are currently blocked by Kit startup
timeouts. No long PPO run is authorized until one of those fixed policy-path
evaluations produces usable rollout data.

The staged training entry points are now present but intentionally not started:
`reports/phase1_command_leg_student_train.sh` fixes the wheel teacher and
trains leg coordination; `reports/phase1_command_projected_joint_train.sh`
requires an explicit accepted `LEG_STUDENT_CHECKPOINT` before enabling the
projected joint residual. Both reuse the JS-TR-01 teacher-blend schedule so
they do not silently introduce a second hyperparameter experiment.

## Raw artifacts and logs

- Command teacher: `reports/phase1/command_teacher_gain8_summary.csv`,
  `command_teacher_gain8_per_env.csv`, `command_teacher_gain8_trace.csv`,
  and `COMMAND_TEACHER_EVAL.md`.
- Joint student original: `reports/phase1/command_joint_student_summary.csv`,
  `command_joint_student_per_env.csv`, `command_joint_student_trace.csv`.
- Joint student gated retry: `reports/phase1/command_joint_student_gate_eval_retry.log`,
  `command_joint_student_gate_summary_retry.csv`,
  `command_joint_student_gate_per_env_retry.csv`,
  `command_joint_student_gate_trace_retry.csv`.
- First gate startup failure: `reports/phase1/command_joint_student_gate_eval.log`,
  status `124`; it stopped before rollout and is not a control result.
- Leg-only startup failure: `reports/phase1/command_leg_only_eval.log`,
  status `124`.
- Projected startup failure: `reports/phase1/command_projected_joint_eval.log`,
  status `124`.
- Staged training entry points: `reports/phase1_command_leg_student_train.sh`
  and `reports/phase1_command_projected_joint_train.sh`; both pass remote
  `bash -n` syntax validation and were not launched after the unusable runtime
  evaluations.
- Static validation after all current registrations and action-path changes:
  `STATIC_COMMAND_TEACHER_PASS files=7 registrations=6 gates=2 projection=side_average`.
