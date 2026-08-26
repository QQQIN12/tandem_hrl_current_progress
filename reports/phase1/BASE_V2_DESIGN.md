# BASE_V2 lower-policy design and gate

Date: 2026-08-19 (Asia/Shanghai)

## Hypothesis

The existing leg-only PPO checkpoint has usable yaw authority but can encode
different left/right action signs in different command quadrants.  That makes
the lower action contract underdetermined, even though the command is present
and the policy is not intrinsically inert.

`base_v2` removes that sign degree of freedom at the executor boundary:

1. PPO keeps the pair common-mode and differential magnitude.
2. The executor pairs FL/FR and RL/RR joint targets.
3. Pair common-mode is preserved.
4. Pair differential sign is supplied by the commanded `wz` direction; its
   magnitude is the absolute learned differential, scaled by normalized
   command magnitude.
5. With zero yaw command, the differential component is zero, so the standing
   policy cannot create an uncommanded left/right asymmetry.

This is an HRL/action-contract change.  It does not alter USD, contact
materials, damping, stiffness, effort, wheel limits, or track width.

## Fixed A/B contract

| Item | Control | BASE_V2 |
|---|---|---|
| Task | `ZYB-PhysicalSafeCommandLegOnlyStudentLower-v0` | `ZYB-PhysicalSafeCommandBaseV2StudentLower-v0` |
| Checkpoint | `.../command_joint_student_teacher200/model_199.pt` | same |
| Policy training | none | none |
| Command bank | `vx in {-0.25,0.25}`, `wz in {-0.10,0.10}`, 4 env | same |
| Horizon | 300 steps at `0.03333333333333333 s` | same |
| Physical/asset config | unchanged | unchanged |
| Changed path | free 12-D leg residual | signed pair projection in executor |

The first BASE_V2 replay reduced oscillation but still failed only the
forward/negative-yaw quadrant.  Because that quadrant differs from the
backward/negative-yaw quadrant only in `vx`, BASE_V2-02 changes only the
command basis from `wz` to the walking curvature `vx*wz`.  This is a single
structural command-observability A/B, not a projection-amplitude sweep.

| Item | BASE_V2-02 curvature A/B |
|---|---|
| Task | `ZYB-PhysicalSafeCommandBaseV2CurvatureStudentLower-v0` |
| Checkpoint/training/bank/horizon | same as BASE_V2-01 |
| Changed path | command basis `vx*wz`; signed pair projection and all physical settings unchanged |

## Promotion gate

The replay is diagnostic first.  Promotion requires all four command signs,
`G >= 0.25` per environment, no bad contact/tilt/low-height termination, no
persistent target oscillation, and no new non-finite values.  If the A/B fails,
do not tune the projection scale; inspect sign convention and the teacher
target/observation contract once, then either revise the structural contract
or stop this branch.

BASE_V2-02 curvature A/B was rejected: it changed the signs of the two
backward command quadrants and did not repair the forward/negative-yaw
quadrant.  No further command-basis or projection-scale sweep is allowed.
The only remaining BASE_V2 test is the bounded PPO adaptation recorded in
`BASE_V2_TRAINING.md`.

The trained checkpoint's zero-command standing trace then exposed a separate
uncommanded yaw drift of about `0.022--0.024 rad/s` in the final 100 steps.
The deployment contract therefore adds one explicit zero-command safety rule:
when `vx=vy=wz=0`, learned leg residuals are frozen to the default stance;
nonzero command execution is unchanged.  This rule is evaluated by the
standing gate and is not a physical-parameter change.
