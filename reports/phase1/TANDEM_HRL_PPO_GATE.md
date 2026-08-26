# TANDEM-HRL PPO gate and frozen-support fallback

Date: 2026-08-19  
Seed: 42  
Checkpoint: `logs/rsl_rl/tandem_locomotion_skill_gate/2026-08-19_07-47-38_frozen_base_leg_gate_8/model_7.pt`

## Bounded PPO gate

The registered `TANDEM-HRL-LocomotionSkill-v0` task was trained for exactly 8
iterations with 32 environments and 24 steps per environment (`6144` total
environment timesteps). The wheel channels were already bypassed by the
frozen BASE_V2 adapter; only the leg/support policy path was trainable. The
run returned status 0 in about `19.1 s` and wrote `model_0.pt` and `model_7.pt`.

Training was not promoted as deployment evidence. In the final training log,
bad-contact and low-height termination rates were zero, but the reported tilt
termination rate was about `0.0312` and the yaw tracking error increased in
later iterations (`0.8347` at iteration 6 and `0.8668` at iteration 7). The
training wrapper is not a fixed-command student-only gate.

## Student-only A/B on the same checkpoint

| Action path | Scenario | Max actual wheel | Max tilt | Longest >3 run | Displacement | Safety rows | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| raw `model_7` leg/support | stand, 120 steps | `4.082228` | `0.037058` | `1` | `0.043513--0.061821 m` | `0` | reject checkpoint |
| same checkpoint, leg/support zeroed | stand, 120 steps | `2.095300` | `0.044545` | `0` | `0.022197--0.037915 m` | `0` | stable fallback |
| same checkpoint, registered `frozen_default` executor | stand, 120 steps | `2.095300` | `0.044545` | `0` | `0.022197--0.037915 m` | `0` | contract pass |

This is a causal action-path result: the learned leg/support output, not the
wheel command target or a physical-parameter change, introduced the stand
degradation. `model_7` is frozen and must not receive more iterations without
a new action-contract hypothesis.

## Frozen-support engineering baseline

The explicit `leg_executor_mode="frozen_default"` gate removes learned
leg/support action ownership while retaining the command-conditioned frozen
BASE_V2 wheel executor. Independent Kit processes were used for each motion
scenario. Results for the same `model_7` are:

| Scenario | Displacement | Max actual wheel | Max tilt | Heading integral | Longest >3 run | Safety rows |
|---|---:|---:|---:|---:|---:|---:|
| stand | `0.021954--0.037187 m` | `2.095300` | `0.044545` | `-0.008504..0.004479` | `0` | `0` |
| forward | `1.328874--1.337225 m` | `3.631966` | `0.043292` | `-0.003682..0.006062` | `2` | `0` |
| turn `+0.10` | `0.966240--0.984171 m` | `3.575637` | `0.043403` | `+0.036654..+0.043639` | `1` | `0` |
| turn `-0.10` | `0.958140--0.968330 m` | `3.550952` | `0.047239` | `-0.048439..-0.040135` | `1` | `0` |
| stop release | `1.407623--1.417420 m` | `3.631966` | `0.043292` | `-0.006511..-0.000579` | `2` | `0` |

Stop post-release drift was `0.076970--0.082840 m`. The engineering baseline
therefore stands, follows, turns in both directions, and stops, while still
carrying the actual-speed caveat above `3 rad/s`. It is the current stable
chassis path for continued HRL integration; it is not a learned locomotion
policy and not the final runbook freeze.

## Harness note

## Upper command PPO gate

The new `TANDEM-HRL-UpperNavigationSkill-v0` task separates action ownership:
the PPO policy emits only two normalized command dimensions, while the
validated lower BASE_V2 adapter and frozen leg/support executor contribute
zero policy dimensions. The Kit task-registration smoke resolved five task
IDs, including this upper task. A fixed command bank (4 envs, seed 42) passed
with exact command mapping and zero safety rows; the maximum actual wheel
speed in that bank was `4.056992 rad/s` and maximum tilt was `0.068145 rad`.

The bounded upper PPO run used 8 iterations, 32 environments, seed 42, and
6144 environment timesteps. Student-only replay of `model_7` used 4 envs and
180 steps. It preserved action dimension 2, lower/wheel ownership flags at
1.0, command error 0, safety rows 0, max actual wheel speed `2.543787 rad/s`,
and max tilt `0.016603 rad`. Mean navigation distance changed from
`0.817281 m` to `0.812512 m`, which is only a short-horizon signal and does
not close the navigation/generalization gate.

Decision: accept the upper command interface and frozen chassis provider for
continued HRL design; do not promote the 8-iteration upper checkpoint as a
navigation solution. No leg/wheel residual or physical-parameter sweep is
authorized. Evidence is in
`TANDEM_HRL_UPPER_COMMAND_PPO.md` and the `upper_command_gate_8` artifacts.

## Harness note

One multi-scenario process stopped after printing `scenario_begin=forward` and
returned zero without writing artifacts. It is recorded as harness-inconclusive.
The four result-bearing motion scenarios were rerun in independent Kit
processes, with per-environment and trace CSVs stored under
`tandem_hrl_regression/policy_gate/`.

## Upper teacher-target follow-up

The reward-only upper teacher target was a structural credit-assignment A/B,
not a physical-parameter experiment. It preserved the 2D command student and
zero lower policy dimensions. The teacher PPO run used 32 envs, 8 iterations,
seed 42, and 6144 timesteps; status was 0 and the reward log included
`Episode_Reward/teacher_command=0.0266`.

Independent student replay returned status 0 with command error 0, ownership
flags 1.0, safety rows 0, max actual wheel `2.635245 rad/s`, max tilt
`0.016603 rad`, and mean distance `0.817281 -> 0.809123 m`. The ordinary
upper replay was `0.817281 -> 0.812512 m`; the difference is too small and
short-horizon to promote. The teacher replay also produced raw actor action
`1.522045` and teacher error `4.516390`, so the action/target match is not yet
credible.

A direct analytic-teacher rollout confirmed zero command-interface error and
zero safety rows, but only one of four fixed-seed environments made substantial
distance progress. This separates command authority from robust goal-following.
The teacher target is derived from goal geometry already visible to the upper
student and is not a strict privileged-information teacher. Keep the frozen
support baseline and require a new structural distillation/privileged-critic
hypothesis before another bounded run; do not sweep the existing teacher
weights or physical parameters.
