# Learned-HRL implementation status — 2026-08-19

## Verified architecture

- One 16-D PPO action owns 4 Task logits, 6 Skill logits, Task/Skill
  continuous parameters, and independent learned semi-Markov terminations.
- Simulator state never selects or advances the final Task/Skill option.
- The frozen lower boundary consumes bounded body intent; command slew and
  actuator envelopes are deterministic safety mechanisms only.
- Registered curriculum environments:
  `TANDEM-HRL-ATEC-TaskA-Learned-v0` and
  `TANDEM-HRL-ATEC-TaskD-Learned-v0`.
- `mission_contract.py` also fixes the common contract for single- and
  multi-object transport adapters.

## Evidence and rejected assumptions

The earlier 16-D learned wheel-leg checkpoint is not a stable locomotion
policy: forward was 4/4, stand was 1/4, and a 0.35 rad/s turn was 0/4 with
only about 0.005–0.009 rad/s measured yaw.

BASE_V2 is stable against falls in the tested flat turn sweep, but it is not a
well-calibrated yaw servo. Across three seeds and four environments per command:

| yaw command | pass | measured mean yaw range |
|---|---:|---:|
| -0.10 | 5/12 | -0.071 to -0.039 |
| -0.05 | 11/12 | -0.059 to +0.004 |
| +0.05 | 7/12 | +0.004 to +0.040 |
| +0.10 | 9/12 | +0.044 to +0.054 |

There were no termination rows, but wheel-speed maxima reached 5.19 rad/s.
Therefore “stable posture” must not be reported as “reliable turning.”

Task A model 198, before option masking / stronger command shaping / command
slew, achieved 6/64 (9.375%) deterministic Stage-0 success, 98.44% no-failure,
maximum tilt 0.633, and maximum wheel speed 4.66. It selected recovery Skill
39.1% of steps, indicating an option-collapse shortcut rather than a successful
route policy. This checkpoint does not pass the Task A gate.

An analytic upper-controller check exposed two independent blockers. With the
original geometry it achieved 0/16: the configured grasp stance was on the
far side of the object/platform even though every robot started on the near
side. Dead-zone compensation alone raised this only to 1/16. Moving the stance
to the physically reachable near side raised the wider-start result to 3/16;
the remaining misses required unreliable yaw correction. On the straight-first
Stage-0 curriculum (small lateral/yaw perturbations), the same unchanged
success predicate reached 14/16 (87.5%) with no failure termination. This is a
diagnostic upper bound, not a deployable or final scripted controller.

The first Task D smoke result contained false initial successes because its
threshold used world-x in a replicated scene. Robot and box progress/success
now subtract each environment origin. The pre-fix number is invalid and must
not be cited as performance.

The corrected Task-D smoke has zero initial successes. A second feasibility
error was then found: the easy-stage gate required robot x > 1.8 m but box x >
1.45 m even though the robot must stay behind the box during a forward push.
The flat Stage-0 gate now requires box x > 1.45 m and robot x > 0.55 m; later
platform/final-passage curricula must use their own stricter gates.

After 100 PPO iterations, the best deterministic checkpoint was
`2026-08-19_19-53-08/model_80.pt`: 44/64 (68.75%) success, no failure
termination, maximum tilt 0.306 rad, and maximum wheel speed 6.53 rad/s. The
final model 99 regressed to 38/64 (59.375%). Both collapsed to Task 0 + cruise,
so neither passes the 70% Task-D Stage-0 gate or the learned-decomposition
quality requirement.

## Current experiment

Task A is being fine-tuned from model 240 on the corrected straight-first
Stage 0, with invalid/recovery options masked, command-only teacher weight 10,
and per-step body-command slew. Masking is a curriculum validity constraint;
PPO still learns Task and Skill selections and both terminations among the
enabled options. This stage is not full Task A: lateral/yaw ranges and then
rough terrain must be widened only after deterministic gates pass.

The first corrected learned-HRL run produced a valid early-stop checkpoint.
`2026-08-19_19-36-22/model_304.pt` achieved 62/64 (96.875%) deterministic
Stage-0 success with no physical failure; Task occupancy was 91.5%/8.5% for
the two enabled Tasks and cruise/left/right Skill occupancy was
67.6%/13.8%/17.7%. The final `model_339.pt` regressed to 56/64 (87.5%) while
training reward continued to rise, so model 304 is the selected Stage-0
baseline. This reward/success divergence requires early stopping and a stronger
completion-time objective before widening the curriculum.

Logic-TARS supplies relevant PPO architecture, observation and curriculum
code, but deliberately excludes trained checkpoints. Direct checkpoint
transplant is therefore not currently available; its locomotion curriculum is
the fallback training reference if the revised BASE_V2 boundary remains below
the yaw and Task A gates.
