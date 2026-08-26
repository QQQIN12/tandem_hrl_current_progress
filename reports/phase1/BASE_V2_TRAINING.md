# BASE_V2 bounded PPO adaptation

Date: 2026-08-19 (Asia/Shanghai)

This is the only training attempt allowed after the BASE_V2 replay.  The
replay showed that the signed-pair executor substantially reduced action
oscillation but the old checkpoint remained wrong in the forward/negative-yaw
quadrant.  The old checkpoint was trained with a free 12-D leg executor, so a
short adaptation is needed before judging the new action gradient.

Fixed contract:

- task: `ZYB-PhysicalSafeCommandBaseV2StudentLower-v0`
- initialization: existing leg-only student `.../command_joint_student_teacher200/model_199.pt`
- `--resume_model_only`, iteration reset to zero
- 32 environments, seed 42, 100 PPO iterations, checkpoint every 25
- wheel residual, upper HRL, and arm actions remain frozen
- no multi-teacher blend: the deterministic wheel teacher is not a valid yaw
  teacher, so adding it would confound this action-contract test
- USD, contact material, actuator, wheel limits, damping, and track width are
  unchanged

Promotion still requires all four signs, `G >= 0.25` per environment, zero
bad-contact/tilt/low-height failures, finite telemetry, and bounded body-rate
range.  If this bounded adaptation fails, stop the `base_v2` branch rather
than increasing iterations or tuning physical parameters.

## Recorded result

The run completed with status 0 and no safety terminations.  The frozen
checkpoint is:

`logs/rsl_rl/maniploco/2026-08-19_04-03-28_command_base_v2_resume100/model_99.pt`

The 4-env, 300-step motion replay produced correct mean yaw signs in all four
quadrants, `G_psi=0.473--0.612`, and no bad-contact, tilt, or low-height
termination.  In the last 100 samples, sign correctness was
`100%,100%,91.9%,100%` and body-rate standard deviation was
`0.0128--0.0304 rad/s`.  Maximum tilt was `0.1174 rad`.

The final replay after adding the zero-command freeze stopped during Kit
initialization with remote `status=124` and produced no CSV.  That run is
runtime-invalid, not a control failure.  The zero-command standing gate did
pass after the guard: final-window drift was `-0.0010--+0.0016 rad/s`,
standard deviation at most `0.00046 rad/s`, maximum tilt `0.0352 rad`, and
all safety-failure counts were zero.  Since the guard is inactive for the
nonzero command bank, the earlier valid motion replay remains a compatible
regression reference, but not a replacement for a fresh current-source run.

No further BASE_V2 PPO iterations or physical-parameter changes are allowed
without a new valid acceptance trace that contradicts this result.
