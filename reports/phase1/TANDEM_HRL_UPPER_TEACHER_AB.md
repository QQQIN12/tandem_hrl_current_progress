# TANDEM-HRL upper teacher-target A/B

Date: 2026-08-19  
Seed: 42  
Runtime: Isaac Sim 5.1 Kit/AppLauncher, local-asset scene

## Question and causal boundary

The upper command PPO replay preserved the chassis safety and ownership gates,
but its short distance change was weak. The next bounded hypothesis was that
the upper policy had a credit-assignment problem, so a geometric command target
was added as a reward term. The target is in the same normalized two-dimensional
`(vx,wz)` action space as the deployable student. It never writes a command or
joint target and does not change the lower executor or any physical parameter.

The target uses `navigation_error`: distance gates forward command and the
body-frame bearing plus yaw error produces the turn command. The tested reward
parameters were fixed at `weight=2.0`, `sigma=0.35`, `distance_scale=0.35`,
`heading_gain=2.5`, and `yaw_gain=1.0`. This is a reward-shaping candidate,
not yet a full privileged teacher-student implementation: the current upper
observation already contains the same geometric goal error, so there is no
strict information asymmetry between this target and the student.

## Runtime evidence

The first two teacher smoke attempts stalled before `ManagerBasedRLEnv`
finished construction: one 2-env run had no first scenario marker after about
four minutes, and a bounded 1-env/1-step retry returned `status=124` at the
same `sim.reset()`/scene contact-API boundary. The ordinary upper control
smoke passed in the same period. The Kit log for the failed retry contained no
remote URL and no `zenity` string; `RewardManager` had not yet been created.
The process was terminated by its exact PID. A bounded third attempt completed
with `status=0`. This is retained as intermittent Kit startup evidence, not a
teacher-code failure.

Task registration after adding the teacher task resolved six task IDs with
status 0. The successful 1-env/1-step teacher contract had:

`action_dim=2`, `lower_policy_dims=0`, `lower_ignored_min=1.0`,
`wheel_ignored_min=1.0`, `command_error=0`, `max_actual_wheel=0.752560`,
`max_tilt=0.000672`, and zero safety rows. Kit reported the active
`teacher_command` reward term with weight `2.0`.

## Bounded reward-shaping A/B

Teacher PPO used exactly the ordinary upper gate budget: 32 environments,
8 iterations, seed 42, and 6144 timesteps. It returned status 0 in 28.75 s;
the final log included `Episode_Reward/teacher_command=0.0266`. The resulting
checkpoint was evaluated independently as a student for 4 environments and
180 steps.

| Metric | Ordinary upper student | Teacher-target student | Interpretation |
|---|---:|---:|---|
| action dimensions | 2 | 2 | contract preserved |
| lower/wheel ignored flags | 1.0 / 1.0 | 1.0 / 1.0 | lower ownership stayed frozen |
| command error max | 0 | 0 | adapter wiring pass |
| safety rows | 0 | 0 | safety pass |
| max actual wheel | 2.543787 | 2.635245 rad/s | no safety regression in this replay |
| max tilt | 0.016603 | 0.016603 rad | unchanged at this resolution |
| distance mean | 0.817281 -> 0.812512 m | 0.817281 -> 0.809123 m | weak short-horizon improvement only |
| max raw actor action | 0.964704 | 1.522045 | teacher run saturated beyond deployable range |
| teacher error max | not applicable | 4.516390 | large action/target mismatch remains |

The distance difference is only `0.003389 m` in the final mean and the yaw
error mean is effectively unchanged (`1.235433` versus `1.235618 rad`). The
teacher result is therefore not promoted as navigation success. The raw actor
peak above one is a useful action-contract symptom, not a reason to tune
physical limits.

## Direct analytic-teacher rollout

To separate PPO credit from command/goal logic, the same geometric teacher was
also run directly through the same 2D deployable action interface, with the
lower executor frozen. At 4 environments and 180 steps it returned status 0,
teacher-action error 0, zero safety rows, max actual wheel `3.314204 rad/s`,
and max tilt `0.075045 rad`. The aggregate distance changed
`0.902456 -> 0.772385 m`, but this aggregate is dominated by one environment;
per-environment deltas were:

| Env | Distance start | Distance final | Start - final |
|---:|---:|---:|---:|
| 0 | 0.862879 | 0.876566 | -0.013688 m |
| 1 | 1.067886 | 1.070046 | -0.002160 m |
| 2 | 0.953296 | 0.986727 | -0.033430 m |
| 3 | 0.725763 | 0.156202 | +0.569561 m |

The direct teacher proves that the command path can produce meaningful goal
progress in at least one sampled case while keeping the lower ownership gate,
but it does not pass a uniform four-environment navigation gate. Its starts
are not claimed to be a paired replay with the PPO table because network
construction and direct rollout consume random state differently.

## Decision

1. The frozen lower executor and two-dimensional upper action contract remain
   accepted as the stable chassis/HRL integration baseline.
2. The reward-only teacher target is structurally valid and reproducible, but
   the 8-iteration student result is **not promoted**. Do not repeat it by
   sweeping `weight`, `sigma`, or teacher gains.
3. The evidence supports an upper PPO credit/action-boundary problem as a
   contributor, but not the claim that PPO's optimizer is intrinsically broken.
   The teacher target is not strictly privileged because its goal geometry is
   already in the student state.
4. The next algorithmic gate should be a new structural teacher-student design
   (for example, privileged critic/teacher state or explicit supervised action
   distillation) with the same 2D student action, paired starts, and
   student-only replay. Lower leg residuals, wheel residuals, arm actions, and
   physical-parameter sweeps remain frozen.

Evidence artifacts:

- `tandem_hrl_regression/upper_teacher_contract_smoke_retry/teacher_contract_smoke_retry.log`
- `tandem_hrl_regression/policy_gate/upper_teacher_gate_8/`
- `tandem_hrl_regression/upper_teacher_rollout/`
- `reports/phase1/TANDEM_HRL_UPPER_COMMAND_PPO.md`

## Asymmetric actor-critic follow-up

The next structural hypothesis exposed the analytic teacher target only to the
value critic. The actor retained the original 58-dimensional deployable state
and 2D action; the critic received a 60-dimensional state with the extra 2D
target. No teacher reward or lower action authority was used in this task.

The task registered as a seventh TANDEM task. Its 2-env/20-step contract smoke
returned status 0 with action dim 2, command error 0, lower/wheel ownership
flags 1.0, max actual wheel `2.686084 rad/s`, max tilt `0.014536 rad`, and
zero safety rows. The bounded PPO run completed 8 iterations, 32 envs, 6144
timesteps, status 0, in 29.92 s. The log explicitly showed actor input 58 and
critic input 60.

Student-only replay returned status 0 with action dim 2, command error 0,
ownership flags 1.0, safety rows 0, max actual wheel `2.543787 rad/s`, and
max tilt `0.016622 rad`. The raw actor action peak was `0.854374`, but mean
distance changed only `0.817281 -> 0.814181 m`, weaker than the ordinary
upper replay (`0.812512 m`). Therefore the asymmetric critic wiring is a
valid no-leak architecture, but it is not a short-budget navigation
improvement and is not promoted. Revisit only with a new credit hypothesis and
paired-start evidence; do not extend this exact run by budget or parameters.
