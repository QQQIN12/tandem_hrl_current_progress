# Phase 1 authority-zero candidate report

Date: 2026-08-19 (Asia/Shanghai)

Status: `AUTHORITY_ZERO_CANDIDATE`

Primary route: `AUTH-CONTACT` / wheel-leg force-transmission and action-contract
diagnosis.  No `SAFE_AUTHORITY_PROVIDER` has been accepted.

## Decision

The assumption that a bounded differential-wheel speed scale alone will make
the current articulated platform turn is not supported.  The completed
BASE/MID evidence and the valid high command-teacher evidence all remain far
below the runbook authority gate.  A fourth gain-family candidate is not
allowed.

The evidence does not show that the PPO implementation is intrinsically
broken.  A fixed-wheel-teacher, leg-only PPO checkpoint creates substantial
yaw authority in three of four quadrants.  It does show that the current
student action contract and training target are not yet a stable four-quadrant
lower controller.

Do not start unrestricted wheel residual RL, multi-teacher PPO, or upper HRL
to mask this missing lower-level provider.  The upper HRL and arm remain
frozen.  The next implementation boundary is a versioned lower `base_v2`
executor/policy contract, not another physical-parameter sweep.

## Fixed evidence contract

- Task for deterministic evidence: `ZYB-PhysicalSafeCommandTeacherLower-v0`.
- Checkpoint: `logs/rsl_rl/maniploco/2026-08-18_09-08-24_wheel_only_signfix_gain8_damp6_teacher_model100/model_25.pt`.
- Mode: `--zero_actions`; the command teacher is the only wheel authority and
  the support/arm residuals are frozen.
- Bank: 4 environments x 300 steps, `step_dt=0.03333333333333333 s`.
- Commands in environment order: `(-0.25,-0.10)`, `(-0.25,+0.10)`,
  `(+0.25,-0.10)`, `(+0.25,+0.10)` for `(vx,wz)`.
- Runtime: full headless Isaac Lab experience, replicator enabled, hang
  detector disabled.
- No USD, actuator effort/velocity limit, damping, stiffness, friction, or
  wheel inertia change was made for this evidence.

The evaluator was corrected to exclude the first post-reset state sample from
`State/*` and `Safety/*` per-environment statistics.  A `done` value in this
environment was not a strict boolean, so the mask is explicitly converted to
boolean.  The valid state count is therefore 299 rather than 300; the
termination metric still records the normal timeout at 300/300 samples.  The
first uncorrected run is a measurement-tool error, not a control result.

## P1 authority evidence

The earlier bounded authority screen was:

| Route | Valid result | Authority result | Decision |
|---|---:|---|---|
| BASE / PhysicalSafe | 0 | signs were nominally correct, but `G_psi` was only about `0.005--0.012` | fail |
| MID / gain-3 | 0 | signs were nominally correct, but `G_psi` was only about `0.012--0.033` | fail |
| HIGH / gain-5 attempt | 124 | Kit stopped before environment completion | invalid control result |
| HIGH command teacher / gain-8 | 0 | valid rollout, but `G_psi` remained about `0.0067--0.0279` | fail |

No fourth differential-scale candidate was started.

## Deterministic command-teacher data

The following are from the corrected `command_teacher_heading_diag_per_env.csv`.
`target_last` is the final command target; `actual_last` is the effective
wheel velocity captured in the same action-term processing path.  The target
and actual means are not substituted for these values because the target slew
starts at zero and would hide the steady-state clamp in a mean.

| Env | `(vx,wz)` | `target_last` FL,FR,RL,RR | `actual_last` FL,FR,RL,RR | mean body `wz` | `G_psi` |
|---:|---|---|---|---:|---:|
| 0 | `(-.25,-.10)` | `(-.564,-3.000,-.564,-3.000)` | `(-.717,-1.333,-1.452,-1.976)` | `+0.001237` | `0.01237` |
| 1 | `(-.25,+.10)` | `(-3.000,-.564,-3.000,-.564)` | `(-1.978,-1.118,-1.854,-.742)` | `-0.000668` | `0.00668` |
| 2 | `(+.25,-.10)` | `(+3.000,+.564,+3.000,+.564)` | `(+1.974,+.567,+1.756,+.869)` | `-0.002798` | `0.02798` |
| 3 | `(+.25,+.10)` | `(+.564,+3.000,+.564,+3.000)` | `(+.917,+2.103,+1.351,+1.912)` | `+0.002078` | `0.02078` |

The nominal sign count is 3/4, but the response is so small that this is not
reliable yaw authority.  The target differential exists, actual left/right
differentials exist, and several channels reach the configured `8.0` applied
torque ceiling.  The high-side target is also clamped at `+/-3.0`.  This is a
saturation/authority observation, not a reason to raise a limit.

Safety stayed clean: foot normal-contact duty was approximately
`0.9933--0.9967`, normal forces were roughly `145--267 N` per foot depending
on load transfer, and bad-contact, tilt, and low-height termination means were
zero.  Only the normal timeout appeared.

## Contact and geometry audit

The initial normal-force telemetry was not sufficient to diagnose friction:
Isaac Lab documents `ContactSensorData.net_forces_w` as normal contact force
only.  A separate diagnostic task,
`ZYB-PhysicalSafeCommandTeacherContactDiagLower-v0`, enabled
`friction_forces_w` without changing the controller.

The mean horizontal friction-force sums for left and right wheels were:

| Env | left `Fx` sum | right `Fx` sum |
|---:|---:|---:|
| 0 | `-166.21 N` | `+165.78 N` |
| 1 | `-155.01 N` | `+155.54 N` |
| 2 | `+159.50 N` | `-159.48 N` |
| 3 | `-105.04 N` | `+104.71 N` |

Therefore “the ground has no friction” is rejected as the primary
explanation.  Contact friction exists, but its transfer into body yaw is not
reliably reflected by the deterministic wheel teacher.

Read-only USD inspection found:

- all four joints are `PhysicsRevoluteJoint` with `axis=Y`;
- each joint connects the expected `*_calf` body to `*_foot` body;
- nominal joint anchors are at `y=+/-0.19172999 m`, giving a nominal anchor
  separation of `0.38346 m`;
- the active mixer uses `track_width=0.4693 m`;
- the foot collider meshes exist, have approximately `0.113 m` radial extent,
  and their local wheel thickness axis is consistent with the Y revolute
  axis.

The track-width mismatch was tested once as a fixed action-geometry A/B, not
as a sweep.  With the mixer set to `0.38346 m`, the four mean body yaw rates
were `+0.001224, -0.000666, -0.002632, +0.002553 rad/s`, effectively the
same low-authority result.  Candidate C1 is dropped.

The raw quaternion-yaw trace also exposed a remaining measurement-contract
gap: in the env-0 trace, the integrated body yaw-rate proxy was about
`+0.0123 rad` while the unwrapped quaternion-yaw difference was about
`-0.0222 rad`.  Body and world yaw-rate fields agree closely with each other,
but this disagreement means the custom heading-change field must not be used
for promotion until its sign/timing convention is resolved.  It does not
change the conclusion that measured body yaw rate is near zero.

## Policy-path candidates

### C2: fixed wheel teacher, leg-only PPO

Task: `ZYB-PhysicalSafeCommandLegOnlyStudentLower-v0`; checkpoint:
`logs/rsl_rl/maniploco/2026-08-19_01-17-28_command_joint_student_teacher200/model_199.pt`.
This is the same trained checkpoint used for the earlier joint-student A/B;
the wheel residual is ignored and only the leg coordination path is active.

| Env | mean body `wz` | `G_psi` | `wz` range (rad/s) | `wz` error |
|---:|---:|---:|---|---:|
| 0 | `-0.08576` | `0.85765` | `[-1.262,0.268]` | `0.0772` |
| 1 | `+0.07338` | `0.73382` | `[-0.262,0.471]` | `0.0432` |
| 2 | `+0.01762` | `0.17616` | `[-0.593,0.936]` | `0.2777` |
| 3 | `+0.09202` | `0.92021` | `[-0.554,1.193]` | `0.2296` |

This is a material algorithmic improvement over the deterministic teacher,
but it is not a provider: sign correctness is 3/4 (below 90%), env 2 is below
the `0.25` authority gate, and the yaw ranges show oscillation.  It is also
not evidence that PPO itself is broken; it proves the action path can learn
useful leg-wheel coordination.

### C2 safety sub-test: leg-target trust region

The same old checkpoint with a fixed action-space target delta of `0.03 rad`
per policy update reduced the yaw ranges to about `[-0.38,0.55] rad/s` and
kept all safety terminations at zero, but authority fell to
`0.119--0.252`.  This is a useful safety mechanism, not a final controller.

A new 200-iteration, seed-42 leg-only student trained with that trust region
completed with status 0 and no safety terminations, but its evaluation
checkpoint had `G_psi` only `0.027--0.052` and inconsistent signs.  The
trust-region training branch is dropped; no additional iterations are
authorized.

### C3: fixed command-conditioned hip coordinator

The existing action-space coordinator was registered with a bounded
`vx*wz` sign mapping and evaluated against the same old C2 checkpoint.  The
run stopped at the recurring Kit initialization stall with status 124 before
environment completion and produced no rollout CSV.  It is an invalid
control test, not a failure of the coordinator.  One bounded retry is not
authorized until the startup issue is separately addressed.

## Selected implementation route

The selected versioned lower `base_v2` design is:

1. an explicit command-conditioned leg-coordination output rather than a
   free 12-joint residual;
2. enforced left/right symmetry and a bounded target-rate/trust-region safety
   adapter at the action boundary;
3. a deterministic privileged teacher that uses contact/foot-Jacobian state,
   while the student is restricted to command + proprioception + contact
   history;
4. a short four-quadrant screening gate before any long PPO run;
5. promotion only after sign correctness, `G_psi`, oscillation, contact,
   torque, and stop/hold metrics all pass together.

This is the direct answer to the PPO/teacher-student question: the current PPO
path is useful but under-structured.  We should redesign the lower action and
teacher contract, not blind-tune physical parameters or continue training the
same free residual.  Upper HRL remains frozen until the new lower provider is
accepted.

## BASE_V2 resolution update

The one authorized structural follow-up was implemented as
`ZYB-PhysicalSafeCommandBaseV2StudentLower-v0`.  It keeps the physical asset
and actuator envelope unchanged and projects each front/rear left-right leg
pair into common mode plus differential magnitude.  The differential sign is
provided by the commanded `wz`; at zero command the deployment contract now
freezes the learned leg residual to the default stance.  This is an action
contract and safety-boundary change, not a physical-parameter adjustment.

### BASE_V2-01: old-checkpoint replay

Using the old joint-student checkpoint, 4 environments, the fixed bank
`vx={-0.25,+0.25}`, `wz={-0.10,+0.10}`, and 300 steps, the signed projection
produced 3/4 correct mean yaw signs with `G_psi=0.065--0.759`.  Oscillation
was materially smaller than the free leg residual, but the forward/negative-
yaw quadrant remained wrong.  This was not promoted and did not justify a
projection-scale sweep.

### BASE_V2-02: curvature A/B

The only command-observability A/B changed the sign basis from `wz` to
`vx*wz`; all physical settings, checkpoint, command bank, and horizon stayed
fixed.  Mean body `wz` was `+0.0361,+0.0302,+0.0062,+0.0759` for envs 0--3,
so the two backward quadrants changed sign and the forward/negative-yaw case
was not repaired.  The curvature branch is rejected; no additional basis or
projection sweep is allowed.

### BASE_V2-03: bounded PPO adaptation

One bounded 100-iteration, seed-42 PPO adaptation was run from
`logs/rsl_rl/maniploco/2026-08-19_01-17-28_command_joint_student_teacher200/model_199.pt`
with 32 environments and no multi-teacher blend.  The resulting frozen
checkpoint is:

`logs/rsl_rl/maniploco/2026-08-19_04-03-28_command_base_v2_resume100/model_99.pt`

Its valid 4-env motion replay had mean yaw signs correct in all four
quadrants, with `G_psi=0.473--0.612` and zero bad-contact, tilt, or low-height
terminations.  In the last 100 samples of the all-environment trace, sign
correctness was `100%, 100%, 91.9%, 100%`; the per-env `wz` standard deviation
was `0.0128--0.0304 rad/s`.  The full trace had transient sign errors, so the
last-window result is reported as a stability diagnostic rather than hidden.
Maximum tilt was `0.1174 rad`; the current safety gate recorded no failure.

The same trace shows a monitoring caveat: across the four wheel channels,
configured torque saturation was observed in about `14.1%--21.7%` of the
last-100 channel samples, while wheel speed above `3 rad/s` was
`0%--1.3%` of channel samples.  No effort-limit or other physical parameter
was changed; this remains an integration-monitoring item.

### Zero-command standing gate

Before the zero-command guard, the trained checkpoint drifted at about
`0.022--0.025 rad/s` in the final 100 samples.  With the guard enabled, the
same standing test produced final-window mean `wz` of
`+0.00135,+0.00161,-0.00096,+0.00085 rad/s`, standard deviation at most
`0.00046 rad/s`, maximum tilt `0.0352 rad`, and zero bad-contact, tilt, or
low-height failures.  The learned asymmetry projection was zero under the
zero command.  This is evidence that the previous stand drift was partly an
uncommanded action-contract path, not a reason to continue damping/stiffness
tuning.

### Acceptance boundary and status

The fresh final motion replay after uploading the zero-command guard stopped
at repeated Kit initialization with remote `status=124` and no CSV.  It is
therefore runtime-invalid and is not counted as a control failure.  The valid
nonzero BASE_V2 trace above predates the guard, but the guard is inactive for
all four nonzero command-bank entries; this makes it a logically compatible
regression reference, not a substitute for a fresh successful replay.

Current classification before the startup repair was
`SAFE_AUTHORITY_PROVIDER_CANDIDATE` with a runtime acceptance caveat.  That
caveat is now closed for this task by the local-asset repair recorded in
`KIT_STARTUP_DIAGNOSTIC.md`.

## Current-contract closure after startup repair

The same frozen `model_99`, command bank, seed, and 300-step horizon were
replayed after removing Nucleus visual assets.  The run returned status 0,
reported evaluator elapsed `40.832 s`, and produced all control CSVs.  The
four mean body-yaw responses were `-0.05513,+0.06121,-0.05223,+0.04725
rad/s`, giving `G_psi=0.551,0.612,0.522,0.473`; all four command signs are
correct and all bad-contact, tilt, and low-height termination counts are zero.

The last-100 valid samples had sign correctness `100%,100%,92%,100%` and
`wz` standard deviations `0.0199,0.0168,0.0303,0.0128 rad/s`.  Maximum tilt
per environment was `0.1130,0.0897,0.1174,0.1003 rad`.

The P1.4 speed record is bounded: last-100 actual wheel-speed maxima were
`2.829,3.616,2.598,2.728 rad/s`; across the full valid trace, the largest run above the configured
`3 rad/s` limit was 2 control steps (`0.0667 s`), below the provisional
`0.10 s` sustained-overlimit definition.  Torque saturation remains an
explicit caveat rather than being hidden: wheel-channel cap fractions were
`14.0%,16.25%,20.75%,21.5%` in the last-100 window, with longest per-env
continuous runs of `6,9,15,6` steps.  No effort, damping, stiffness, friction,
or wheel-gain parameter was changed; this item must be monitored in P1.4.

The current zero-command standing replay also returned status 0.  In its last
100 valid samples, mean `wz` was `+0.001345,+0.001612,-0.000958,+0.000849
rad/s`, standard deviation was at most `0.000455 rad/s`, maximum tilt was
`0.0352 rad`, projected asymmetry was zero, and all safety failure counts were
zero.

Decision: `P1.2-A=PASS_WITH_ENVELOPE` for the lower authority provider;
`P1.4=MONITOR_TORQUE_CAVEAT`.  The lower checkpoint is frozen at `model_99`
and is now allowed into P1.3 screening.  No same-family authority sweep or
additional PPO iterations are authorized.  Upper HRL/arm actions remain
frozen until P1.3 screening and the P1.4 torque/stop checks are recorded.

## Raw artifacts

- `reports/phase1/command_teacher_heading_diag_{summary,per_env,trace}.csv`
- `reports/phase1/command_teacher_contact_diag_{summary,per_env,trace}.csv`
- `reports/phase1/command_teacher_asset_geometry_{summary,per_env,trace}.csv`
- `reports/phase1/command_leg_only_{summary,per_env,trace}.csv`
- `reports/phase1/command_leg_only_rate_limited_{summary,per_env,trace}.csv`
- `reports/phase1/command_leg_rate_limited_student_{summary,per_env,trace}.csv`
- `reports/phase1/command_leg_only_coord_eval.log` (status 124; no rollout)
- `reports/phase1/command_leg_rate_limited_student_train.log`
- `reports/phase1/command_leg_rate_limited_student_eval.log`
- `reports/phase1/command_base_v2_{summary,per_env,trace}.csv` and `.log`
- `reports/phase1/command_base_v2_curvature_{summary,per_env,trace}.csv` and `.log`
- `reports/phase1/command_base_v2_trained_{summary,per_env,trace}.csv` and `.log`
- `reports/phase1/command_base_v2_trained_trace_all_{summary,per_env,trace}.csv` and `.log`
- `reports/phase1/command_base_v2_stand_{summary,per_env,trace}.csv` and `.log`
- `reports/phase1/command_base_v2_final_eval.log` and
  `command_base_v2_final_eval_status.txt` (status 124; no control CSV)
- `reports/phase1/command_base_v2_local_asset_smoke_{summary,per_env,trace}.csv`
  and `.log`
- `reports/phase1/command_base_v2_final_local_asset_{summary,per_env,trace}.csv`
  and `.log` plus status record
- `reports/phase1/command_base_v2_stand_local_asset_{summary,per_env,trace}.csv`
  and `.log` plus status record
- `reports/phase1/KIT_STARTUP_DIAGNOSTIC.md`
- `reports/EXECUTION_PRINCIPLES.md`
- `reports/EVIDENCE_LEDGER.md`
- `reports/GAP_MATRIX.md`
