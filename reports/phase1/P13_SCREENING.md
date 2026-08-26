# P1.3 chassis screening and teacher-student decision

Date: 2026-08-19

This report records the fixed-seed P1.3 screening after the local-asset Kit
repair.  Upper HRL, arm outputs, USD, contact configuration, friction,
actuator limits, damping, stiffness, effort and wheel geometry were not
changed in the teacher-student experiment.  No manual SHA256/MD5 check was
run.

## Decision first

`PhysicalSafeCommandBaseV2StudentLowerEnvCfg` remains the current lower-body
integration candidate (`PASS_WITH_ENVELOPE`).  It is the only branch to keep
for the next HRL step.

The new teacher-student branch is rejected for promotion and frozen for
traceability.  It completed training with `status=0` and no training safety
terminations, but student-only replay worsened the wheel-speed and negative-
yaw envelope.  No more iterations, residual-scale changes, or physical
parameter tuning are authorized for this branch.

The evidence does not support the statement “PPO itself is broken.”  It does
support a narrower conclusion: an unrestricted learned wheel residual is an
unsafe action contract, and a nonzero yaw teacher alone did not produce a
better deployment student under this checkpoint and budget.

## Baseline: frozen BASE_V2

Checkpoint: `logs/rsl_rl/maniploco/2026-08-19_04-03-28_command_base_v2_resume100/model_99.pt`

All runs used seed 42, 4 environments, local scene assets, and status 0.  The
raw trace is authoritative; `first` is the first latched reach/completion
step.  `over3` counts wheel-channel samples above 3 rad/s and `run3` is the
longest consecutive row run where any wheel exceeded 3 rad/s.

| Scenario | Env first | Final heading / error (rad) | Max tilt (rad) | Max wheel speed | over3 / run3 | Safety |
|---|---:|---:|---:|---:|---:|---:|
| +30 deg | 276,243,290,299 | +0.509,+0.529,+0.519,+0.478 / +0.015,-0.005,+0.005,+0.045 | 0.087,0.090,0.090,0.093 | 3.20,3.04,3.45,3.48 | 3/1,2/1,7/1,5/1 | 0 |
| -30 deg | 283,277,267,276 | -0.477,-0.485,-0.491,-0.483 / -0.047,-0.038,-0.032,-0.040 | 0.116,0.114,0.116,0.113 | 3.10,2.86,5.33,3.71 | 2/1,0/0,4/1,4/2 | 0 |
| +60 deg | 271,206,271,281 | +1.021,+1.019,+1.030,+1.009 / +0.026,+0.028,+0.017,+0.038 | 0.087,0.090,0.090,0.093 | 3.20,3.49,3.45,3.48 | 5/1,5/2,9/1,6/1 | 0 |
| -60 deg | 47,41,37,293 | -1.043,-1.078,-1.006,-1.014 / -0.004,+0.031,-0.041,-0.033 | 0.119,0.119,0.129,0.114 | 4.64,3.65,4.09,4.45 | 16/5,21/3,10/1,6/2 | 0 |

The BASE_V2 `lpath` state machine reached phase 3 in all four environments;
first-segment transition distance was 0.507--0.512 m.  The stop test released
the command at step 120 and had post-release position drift 0.073--0.089 m,
heading drift 0.027--0.049 rad, maximum wheel speed 2.39--2.69 rad/s, and
zero safety failures.  These results make BASE_V2 usable as an engineering
lower-body anchor, but not yet a claim of a fully closed wheel-speed envelope:
the negative 60-degree case is still a documented caveat.

Source traces:

- `.tmp/remote_patch_20260819/p13_turn_plus30/`
- `.tmp/remote_patch_20260819/p13_turn_minus30/`
- `.tmp/remote_patch_20260819/p13_turn_plus60/`
- `.tmp/remote_patch_20260819/p13_turn_minus60/`
- `.tmp/remote_patch_20260819/p13_lpath_signfix/`
- `.tmp/remote_patch_20260819/p13_stop/`

## Teacher-student branch

Hypothesis: the failed side-average residual branch allowed PPO to add a
common-mode wheel command, while the existing teacher target was incorrectly
zero in all wheel channels.  The structural test therefore added:

1. `yaw_only` projection: the four PPO wheel outputs are reduced to one signed
   differential residual, with no common-mode forward/braking component.
2. A privileged yaw-rate teacher: `command_wz - measured_body_wz`, normalized
   by the existing 0.25 action-rate error boundary, gated by support stability,
   and mapped to `[-,+,-,+]` wheel residual signs.
3. Multi-teacher imitation candidates with this nonzero wheel target.

Training contract: seed 42, 32 environments, 100 iterations, 76,800 total
timesteps, resume from BASE_V2 `model_99.pt`, one 900 s wrapper budget,
`status=0`.  The final training record had
`bad_contact=0`, `tilt=0`, `low_height=0`, and nonzero teacher imitation
signal.  This is not deployment evidence.

Student-only `+30 deg` replay, status 0, safety failures 0:

| Env | First | Final heading / error | Max tilt | Max speed | over3 / run3 | Mean/max abs wheel residual |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 275 | +0.516 / +0.007 | 0.088 | 4.37 | 2/1 | 0.0108 / 0.0203 |
| 1 | 247 | +0.466 / +0.057 | 0.094 | 4.24 | 3/1 | 0.0156 / 0.0261 |
| 2 | 239 | +0.486 / +0.037 | 0.091 | 5.03 | 4/2 | 0.0138 / 0.0236 |
| 3 | 268 | +0.479 / +0.045 | 0.087 | 3.17 | 3/1 | 0.0147 / 0.0210 |

Student-only `-30 deg` replay, status 0, safety failures 0:

| Env | First | Final heading / error | Max tilt | Max speed | over3 / run3 | Mean/max abs wheel residual |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 310 | -0.481 / -0.042 | 0.114 | 4.36 | 9/5 | 0.0161 / 0.0347 |
| 1 | 456 | -0.402 / -0.121 | 0.128 | 3.95 | 13/1 | 0.0117 / 0.0235 |
| 2 | 473 | -0.453 / -0.071 | 0.117 | 4.12 | 9/2 | 0.0133 / 0.0340 |
| 3 | 339 | -0.431 / -0.093 | 0.127 | 6.08 | 17/4 | 0.0168 / 0.0314 |

The residual itself was small, but the resulting student support/drive
coupling was worse, especially for negative yaw.  Therefore “the teacher
target is nonzero” is necessary but not sufficient.  The branch is rejected;
the correct next move is to keep the known BASE_V2 envelope and proceed with
the upper HRL only after explicitly carrying the `-60 deg` speed caveat.

## P1.4 measured-speed guard A/B

One execution-layer candidate was tested against the BASE_V2 `-60 deg` case:
enable the already implemented measured-speed brake with
`actual_speed_limit=3.0` and `actual_speed_brake_margin=0.5`.  This was an
action-boundary hypothesis, not a physical-parameter change and did not use a
new checkpoint.

The guard did not close the runbook provisional envelope.  It produced zero
safety failures and 10--14 wheel-channel samples above 3 rad/s per
environment, with longest `>3` runs of 2--4 steps, but completion moved to
592--647 steps from the BASE_V2 37--293 range and maximum speed remained
3.60--4.65 rad/s.  It is rejected rather than retuned.  The safety guard
source and trace remain recorded as a negative action-contract result.

Evidence: `.tmp/remote_patch_20260819/p13_speed_guard_turn_minus60/`.

Evidence:

- Training log: `reports/phase1/command_base_v2_teacher_wheel_train.log`
- `+30` trace: `.tmp/remote_patch_20260819/p13_teacher_wheel_student_turn_plus30/`
- `-30` trace: `.tmp/remote_patch_20260819/p13_teacher_wheel_student_turn_minus30/`
- Structural code: `source/quadruped_arm/quadruped_arm/tasks/manager_based/maniploco/mdp/safe_wheel_action.py`, `mdp/multi_teacher.py`, and `physical_safe_lower_env_cfg.py`

## Evaluator/runtime corrections recorded

Earlier straight/L-path output before the evaluator sign correction is
invalid as policy evidence.  The forward heading correction sign was fixed,
completion was latched instead of being cleared during braking, and the stop
boolean mask was corrected.  The local-asset scene repair remains active;
the BASE_V2 smoke and current replays completed with no Nucleus/S3 scene URL
hit.  The previous Kit stall was a scene-resource startup problem, not a
reason to alter PPO or physical parameters.

## Upper HRL frozen-base action-contract regression

The TANDEM-HRL `SupportWBCAction` path now supports
`wheel_executor_mode="frozen_base_v2"`. The upper action width remains 20 for
checkpoint compatibility, but channels 12:16 no longer write independent
wheel velocities. The `FrozenBaseCommandAdapter` reads the `locomotion`
command, applies the recorded BASE_V2 command envelope and slew rule, and
passes the resulting target to the existing WBC. No USD, actuator, damping,
friction, or checkpoint change was made for this integration test.

The first zero-action smoke completed with return code 0 but did not flush its
summary before Kit shutdown; it is recorded as a harness-inconclusive run, not
as a pass. After adding flushed markers and a pre-slew diagnostic, the fixed
contract smoke passed:

| Test | Env/steps | Requested peak | Clipped peak | Max wheel target | Wheel-channel invariance | Nonfinite/termination | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| fixed command/action contract (seed 42) | 4 / 60 | `|vx|=0.181154`, `|wz|=0.303752` | `0.181154`, `0.10` | `2.514867` | `0.000000000` | `0 / 0` | PASS |

The invariance probe held the simulator state fixed, first processed zero
actions, then changed only the legacy wheel channels to
`(+100,-100,+100,-100)`. The pre-slew frozen-base target was unchanged, and
`policy_wheel_ignored_min=1.0`. This proves wiring/bypass and envelope
clipping only; it does not yet prove full upper-policy navigation success or
close the lower `-60 deg` speed caveat.

Evidence: `scripts/phase1_tandem_frozen_base_contract_smoke.py`,
`controllers/frozen_base_adapter.py`, the updated TANDEM-HRL action/config
files, and the remote smoke log
`/tmp/tandem_frozen_base_contract_invariance_fixed_20260819.log`.

## P1.5 TANDEM-HRL upper-path integration A/B

The first TANDEM upper configuration did not reuse the validated lower actuator
envelope. With zero upper action, stand reached `7.827851 rad/s` actual wheel
speed, `0.319993 rad` tilt, and `0.315--0.366 m` displacement; the full bank
also reached about `7.5--8.4 rad/s`. This is evidence of a configuration
contract mismatch, not evidence that PPO is the root cause.

The temporary rear-sign A/B and three control-only A/Bs (settling delay,
reference re-anchoring, and disabled body feedback) were rejected because they
did not remove the high actual speed/tilt or conflicted with the validated
all-positive lower mapping. They are frozen and are not parameter-tuning
branches.

After copying the validated lower actuator envelope into the TANDEM skill
configs and keeping the all-positive mapping, the production command bank
returned status 0 with zero safety termination rows:

| Scenario | Displacement | Max actual wheel | Max tilt | Direction / stop result |
|---|---:|---:|---:|---|
| stand | `0.021954--0.037187 m` | `2.095300` | `0.044544` | stable |
| forward | `1.329609--1.333533 m` | `3.932688` | `0.035396` | follows |
| turn `+0.10` | `0.973224--0.983331 m` | `4.043001` | `0.040714` | positive heading |
| turn `-0.10` | `0.961105--0.970542 m` | `3.276021` | `0.046805` | negative heading |
| stop release | `1.409299--1.424333 m` | `3.626187` | `0.040487` | drift `0.080802--0.084061 m` |

This is an engineering integration candidate, not the runbook final freeze:
motion still has actual-speed samples above the `3 rad/s` working limit
(longest runs `3`, `4`, and `11` in the motion cases). The next permitted
work is upper HRL/PPO command-to-skill credit integration with this lower
executor frozen; no effort/damping/friction/stiffness/gain sweep is justified.

Evidence: `reports/phase1/TANDEM_HRL_COMMAND_REGRESSION.md` and the raw logs in
`reports/phase1/tandem_hrl_regression/`.

## P1.6 bounded PPO gate and frozen-support fallback

The newly registered TANDEM locomotion Skill PPO ran for 8 iterations, 32
environments, seed 42, and 6144 environment timesteps. It returned status 0,
but training metrics are not deployment evidence: final training tilt
termination was about `0.0312` and late yaw error reached `0.8668`.

Student-only stand replay of `model_7` with raw leg/support actions reached
`4.082228 rad/s` actual wheel speed and displacement `0.043513--0.061821 m`.
The same checkpoint with leg/support channels zeroed returned to
`2.095300 rad/s`, tilt `0.044545`, no `>3 rad/s` run, and displacement
`0.022197--0.037915 m`. This is direct evidence against promoting that PPO
checkpoint, not evidence for changing physical parameters.

The explicit `leg_executor_mode="frozen_default"` action-ownership gate now
encodes the stable fallback. Independent Kit runs for forward, positive yaw,
negative yaw, and stop release all returned status 0 with zero safety rows:

| Scenario | Max actual wheel | Max tilt | Heading | Longest >3 run | Stop drift |
|---|---:|---:|---:|---:|---:|
| forward | `3.631966` | `0.043292` | `-0.003682..0.006062` | `2` | -- |
| turn `+0.10` | `3.575637` | `0.043403` | `+0.036654..+0.043639` | `1` | -- |
| turn `-0.10` | `3.550952` | `0.047239` | `-0.048439..-0.040135` | `1` | -- |
| stop release | `3.631966` | `0.043292` | `-0.006511..-0.000579` | `2` | `0.076970--0.082840 m` |

The fallback is accepted as the current stable engineering chassis path, with
the 3 rad/s motion caveat carried forward. The PPO checkpoint is frozen; no
more iterations are authorized until a new leg action projection/teacher
contract is specified and tested student-only.

Evidence: `reports/phase1/TANDEM_HRL_PPO_GATE.md`,
`reports/phase1/tandem_hrl_regression/policy_gate/`, and the registered
`TANDEM-HRL-FrozenBaseLocomotion-v0` task.

## P1.7 upper command PPO interface

The upper HRL action graph is now explicit: `base_command` owns two
normalized `(vx,wz)` actions and `base_executor` owns zero policy dimensions.
The lower BASE_V2 adapter and frozen leg/support executor retain the validated
lower contract. A fixed-seed 4-env command bank completed with exact command
packet mapping, `lower_policy_ignored_min=1.0`,
`wheel_policy_ignored_min=1.0`, and zero safety rows. Maximum actual wheel
speed was `4.056992 rad/s` and maximum tilt was `0.068145 rad` in the turn
bank, so the existing motion speed caveat remains open.

A bounded upper PPO run (8 iterations, 32 envs, seed 42, 6144 timesteps)
produced `model_7`. Student-only replay (4 envs, 180 steps) kept the same
two-dimensional action contract, zero command packet error, zero safety rows,
maximum actual wheel speed `2.543787 rad/s`, and maximum tilt `0.016603 rad`.
Mean navigation distance changed only from `0.817281 m` to `0.812512 m` in
this short run; this is not enough to claim navigation success or promote the
checkpoint. The upper interface passes structurally, while upper PPO
performance remains pending.

Evidence: `reports/phase1/TANDEM_HRL_UPPER_COMMAND_PPO.md` and
`reports/phase1/tandem_hrl_regression/upper_command_contract/`.

## P1.8 teacher-target and direct-teacher separation

The reward-only upper teacher target was registered as a sixth TANDEM task and
passed a bounded one-step contract. A same-budget 8-iteration PPO run
(32 envs, seed 42, 6144 timesteps) activated the teacher reward with
`Episode_Reward/teacher_command=0.0266`. Student-only replay preserved the 2D
action contract, zero lower/wheel policy dimensions, zero command error, zero
safety rows, max actual wheel `2.635245 rad/s`, and max tilt `0.016603 rad`.
The mean distance change `0.817281 -> 0.809123 m` versus the ordinary upper
`0.817281 -> 0.812512 m` is too small to promote; raw actor action reached
`1.522045` and teacher error reached `4.516390`.

A direct rollout of the analytic target through the same 2D action path had
zero teacher/action error and zero safety rows, but only one of four
environments made substantial distance progress (`0.725763 -> 0.156202 m`);
the other three slightly regressed. This proves the command path can respond
to a teacher but does not prove a robust teacher policy. Since the target uses
goal geometry already present in the student observation, this is reward
shaping rather than strict privileged teacher-student training. The next
teacher gate must use a new structural distillation or privileged-critic
hypothesis with paired starts and student-only replay; no same-parameter sweep
is authorized.

Evidence: `reports/phase1/TANDEM_HRL_UPPER_TEACHER_AB.md`,
`reports/phase1/tandem_hrl_regression/policy_gate/upper_teacher_gate_8/`, and
`reports/phase1/tandem_hrl_regression/upper_teacher_rollout/`.

## P1.9 asymmetric actor-critic credit gate

The analytic command target was next exposed only to the value critic. The
actor remained the original 58-dimensional deployable state and 2D command
action; the critic input was 60 dimensions. Registration (7 tasks), contract
smoke (2 env x 20), and bounded PPO (32 env x 8 iterations, 6144 timesteps)
all returned status 0. Student-only replay preserved ownership flags 1.0,
command error 0, safety rows 0, max actual wheel `2.543787 rad/s`, max tilt
`0.016622 rad`, and action peak `0.854374`.

The distance mean was `0.817281 -> 0.814181 m`, weaker than the ordinary upper
student's `0.812512 m`. The architecture is a valid no-leak teacher/critic
contract, but it is not a navigation-performance promotion under the bounded
budget. Do not extend it or tune its parameters without a new credit
hypothesis and paired-start evidence.

## Operating rule from this point

不要盲调参数：遇到底盘问题先检查 HRL stage wiring、action mapping、命令可观测性、teacher target、residual projection、reward/credit path、PPO 更新路径和部署时的动作契约。任何新的策略分支必须先写出因果假设，固定 seed/环境/预算，保存原始 log、per-env CSV 和 trace，并以 student-only 回放判定；没有新因果证据，不重复训练或扫物理参数。
