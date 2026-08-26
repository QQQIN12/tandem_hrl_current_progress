# TANDEM-HRL upper command policy gate

Date: 2026-08-19  
Seed: 42  
Runtime: Isaac Sim 5.1 Kit/AppLauncher, local-asset scene

## Hypothesis and action ownership

The previous TANDEM Skill task exposed a 20-dimensional lower action vector
while the locomotion command was external. That is a lower Skill interface,
not an upper HRL command policy. The new registered task
`TANDEM-HRL-UpperNavigationSkill-v0` separates ownership:

| Term | Policy dimensions | Responsibility |
|---|---:|---|
| `base_command` | 2 | normalized `vx`, `wz` command output |
| `base_executor` | 0 | validated BASE_V2 wheel adapter and frozen leg/support executor |

The command map is fixed at `vx=0.25 m/s` and `wz=0.10 rad/s` per normalized
unit. The lower WBC keeps its internal 20-channel leg+wheel contract, but that
tensor is no longer the PPO action width. This is an action/HRL contract
change; no effort, damping, friction, stiffness, track width, or wheel-sign
scan was performed.

During implementation two wiring defects were found and fixed from first-step
diagnostics:

1. `PayloadAwareSupportWBC` still looked up the legacy action-term name
   `leg_pos`; the upper graph passes its explicit `base_executor` name.
2. The WBC allocated its internal result using the global policy action width;
   it now always allocates the internal 12-leg+4-wheel lower contract.

The first attempts returned code 0 without a summary at the first lower-process
or WBC point. They are harness/contract-invalid and are not algorithm results.
The fixes were followed by server-side Isaac Python compilation and normal
step regression.

## Deterministic upper command contract smoke

Fixed seed 42, 4 environments, scenarios of 180 steps (stop release 300
steps). The command action was supplied directly as normalized upper input.

| Scenario | Max actual wheel | Max target | Max tilt | Displacement | Stop drift | Safety rows |
|---|---:|---:|---:|---:|---:|---:|
| stand | 1.067405 | 0.772535 | 0.015395 | 0.028075--0.044451 m | -- | 0 |
| forward | 3.821670 | 2.517784 | 0.019483 | 1.305429--1.329665 m | -- | 0 |
| turn `+0.10` | 4.056992 | 3.000000 | 0.068145 | 0.941568--0.959799 m | -- | 0 |
| turn `-0.10` | 3.386658 | 3.000000 | 0.059819 | 0.940807--0.952089 m | -- | 0 |
| stop release | 3.964367 | 2.560880 | 0.018121 | 1.376987--1.394105 m | 0.066859--0.083142 m | 0 |

Across all 20 per-environment rows: command packet error was exactly 0,
`lower_policy_ignored_min=1.0`, `wheel_policy_ignored_min=1.0`, and no safety
termination row occurred. This passes the upper/lower ownership and command
mapping gate. Motion still carries the existing actual-wheel-speed caveat;
this is not the final speed freeze.

Evidence:

- `tandem_hrl_regression/upper_command_contract/upper_command_contract_per_env.csv`
- `tandem_hrl_regression/upper_command_contract/upper_command_contract_trace.csv`
- `tandem_hrl_regression/upper_command_contract/upper_command_contract_smoke.log`

## Registration and lower regression

Kit registration resolved five task IDs, including the new upper task, to the
expected environment and runner classes. The existing frozen BASE_V2 contract
also passed again with 4 environments and 60 steps:

`wheel_invariance_error=0.000000000`, `max_wheel_target=2.267679`,
`nonfinite=0`, `termination_rows=0`.

These tests establish that adding the upper action term did not restore the
old wheel-channel authority or break the previously accepted lower adapter.

## Bounded upper PPO gate

The upper task was trained for exactly 8 iterations with 32 environments,
24 steps per environment, seed 42, and 6144 total environment timesteps.
Training returned status 0 and wrote `model_0.pt` and `model_7.pt`.
Training metrics are not treated as deployment evidence.

Student-only replay of `model_7` used 4 environments and 180 steps. The
checkpoint emitted only 2 policy dimensions. The lower and wheel policy
ownership flags stayed at 1.0, command packet error was 0, safety rows were 0,
maximum actual wheel speed was `2.543787 rad/s`, and maximum tilt was
`0.016603 rad`. Mean navigation distance changed from `0.817281 m` at reset to
`0.812512 m` at the end of this short gate.

The last distance change is a weak, short-horizon signal; it does not establish
general navigation success, grasp success, or full HRL credit assignment. The
correct conclusion is narrower: the upper PPO path can be evaluated without
releasing lower chassis ownership, and its current short run remains within
the fixed chassis safety gate.

Evidence:

- `tandem_hrl_regression/policy_gate/upper_command_gate_8/upper_policy_regression_per_env.csv`
- `tandem_hrl_regression/policy_gate/upper_command_gate_8/upper_policy_regression_trace.csv`
- `tandem_hrl_regression/policy_gate/upper_command_gate_8/upper_policy_regression.log`
- `tandem_hrl_regression/policy_gate/upper_command_gate_8/upper_command_ppo_gate_train.log`

The evaluator uses the bare `ManagerBasedRLEnv.step()` after RSL-RL policy
inference. A wrapper-specific step path exited at code 0 before flushing
metrics, while the same action passed the decomposed process/physics/reward/
observation path and the bare environment step. This is recorded as a harness
boundary, not as a PPO failure.

## Decision

`Upper command action contract: PASS.`  
`Frozen lower chassis provider: ACCEPTED RESTRICTED BASELINE.`  
`Upper PPO navigation performance: NOT YET PROMOTED.`

Continue with the upper HRL/credit design using the two-dimensional command
interface and frozen lower executor. Do not unlock leg residuals, wheel
residuals, or arm/task actions in the next experiment. Any teacher-student
extension must preserve the same two-dimensional deployable student interface
and pass an independent student-only replay.

## Teacher-target A/B follow-up

The reward-only teacher-target variant was tested under the same bounded PPO
budget. Its registration and contract passed, and the active reward log showed
`Episode_Reward/teacher_command=0.0266`. Student-only replay preserved action
dimension 2, lower/wheel ownership flags 1.0, command error 0, zero safety
rows, max actual wheel `2.635245 rad/s`, and max tilt `0.016603 rad`.
Mean distance changed `0.817281 -> 0.809123 m` versus
`0.817281 -> 0.812512 m` for the ordinary upper checkpoint, but this is only a
`0.003389 m` short-horizon difference; yaw error did not improve and raw actor
actions reached `1.522045`. The candidate is not promoted and the same teacher
weight/gain sweep is prohibited.

A direct analytic-teacher rollout achieved zero action-interface error and
zero safety rows, but its aggregate distance was dominated by one of four
environments (`0.725763 -> 0.156202 m`); the other three did not improve. It
proves command authority exists, not uniform navigation. Also, the teacher
uses goal geometry already present in the upper observation, so this result is
reward shaping rather than strict privileged teacher-student evidence.

See `TANDEM_HRL_UPPER_TEACHER_AB.md` for the attempt-by-attempt startup record,
per-environment data, and the next structural teacher-student gate.

## Asymmetric critic gate

An asymmetric actor-critic variant was then implemented: the deployable actor
kept the 58-dimensional upper state and 2D command action, while only the
critic received a 60-dimensional state containing the analytic 2D target.
Registration, 2-env/20-step contract smoke, and 8-iteration/6144-timestep PPO
training all returned status 0. Student-only replay kept lower/wheel ownership
at 1.0, command error 0, safety rows 0, max wheel `2.543787 rad/s`, max tilt
`0.016622 rad`, and actor action peak `0.854374`.

Its distance mean was `0.817281 -> 0.814181 m`, below the ordinary upper
replay's `0.812512 m`. The architecture passes the no-hidden-authority gate,
but the short performance gate remains open; do not promote or extend this
exact variant without a new credit hypothesis.
