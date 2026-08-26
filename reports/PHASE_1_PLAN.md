# Phase 1 plan — lower chassis contract and HRL integration

Date: 2026-08-19

This plan follows the uploaded runbook and handover. The working rule is
explicit: do not blind-tune physical parameters. A new training or physical
change requires a causal hypothesis, a fixed A/B contract, a bounded budget,
and a recorded raw result.

## Current scope

1. Keep the validated `BASE_V2` lower action contract as the engineering
   anchor: signed left/right leg-pair projection, bounded command mapping,
   zero-command residual freeze, and explicit safety diagnostics.
2. Do not promote the lower candidate to a final `base_v1` freeze until the
   runbook P1.7 bank is complete. The current fixed-seed P1.3 evidence has an
   open negative-60-degree speed-envelope caveat, has no payload bank, and is
   not a five-seed final test.
3. Continue HRL work through an explicit upper action adapter. Upper task and
   arm outputs stay frozen while the command-to-skill interface is validated;
   historical upper wheel channels cannot directly write wheel velocities.
4. Treat teacher-student and unrestricted wheel-residual branches as rejected
   experiments unless a new causal observation is documented. Do not extend
   their iteration budgets or sweep physical parameters.

## Gate status

| Gate | State | Evidence / next condition |
|---|---|---|
| P1.1/P1.2 authority classification | complete | `AUTH-CONTACT`; contact/friction and wheel differential exist, so “no friction” is not the supported primary explanation |
| BASE_V2 lower candidate | engineering anchor | 4/4 mean yaw signs, standing gate passes, current traces are safe; model 99 remains frozen |
| P1.3 fixed-seed screen | partial pass with caveat | turn cases, L-path and stop complete with zero safety failures; negative-60 has sustained `>3 rad/s` runs of 1–5 steps |
| P1.4/P1.7 final freeze | open | torque margin, five seeds, payload and final bank are not closed; no final `PASS_WITH_ENVELOPE` claim is made |
| TANDEM-HRL action contract | wiring pass | seed-42 4×60 smoke: wheel invariance error 0, command clipping active, no terminations |
| Full upper skill regression | next | compare direct BASE_V2 command execution with frozen-base adapter under fixed command scenarios; upper task/arm outputs remain frozen |

## Immediate execution order

1. Preserve the current lower candidate and its negative-60 envelope in every
   upper-layer report.
2. Run the command-to-skill regression through
   `wheel_executor_mode="frozen_base_v2"`; measure command clipping, target
   rate limiting, stop/hold, and safety fields. This is an HRL/action-contract
   test, not a physical-parameter search.
3. If the adapter regression is sound, re-enable only the upper command/skill
   pathway with the arm policy frozen. Do not simultaneously change the lower
   executor, support WBC, reward weights, and task termination.
4. After the interface is stable, test upper PPO/HRL credit assignment with a
   fixed lower executor and explicit command observation. A teacher may be
   used only with a deployable student-only replay and the same safety gate.
5. Return to the lower final freeze only when a new causal observation closes
   the speed/torque gap; otherwise carry the restricted envelope forward as an
   explicitly named engineering variant.

## Explicit non-goals for this cycle

- No damping, friction, stiffness, effort, track-width, or actuator sweep.
- No repeat of the rejected side-average residual or yaw-teacher training.
- No promotion of training-wrapper safety terms as deployment evidence.
- No claim that the current upper smoke proves navigation or grasp success.
- No deletion or arbitrary hash/SHA256 verification of supplied assets.

## Update after TANDEM-HRL production regression

The frozen-base command-to-skill regression is complete. The TANDEM upper
configs now reuse the validated BASE_V2 actuator/action contract, and the
production command bank passes stand, forward, positive-yaw, negative-yaw,
and stop-release functional checks with zero safety rows. The lower executor
remains frozen as an engineering integration candidate because actual wheel
speed still exceeds the `3 rad/s` working limit in motion.

The next mainline step is therefore the upper HRL/PPO interface: expose the
locomotion command and skill phase to the upper policy, keep the lower adapter
and arm/task outputs frozen, and test credit assignment with a bounded run.
The first upper run must be compared against the fixed-command baseline and
must include a student-only/frozen-executor replay. It must not alter effort,
damping, friction, stiffness, track width, wheel signs, or lower checkpoint.

The proper Kit/AppLauncher navigation configuration smoke is also complete
(2 env x 20 steps, action dim 20, termination/nonfinite rows 0). The runtime
entry is therefore no longer a blocker for the next upper-interface test.

The first bounded TANDEM locomotion PPO gate is now evaluated and rejected for
promotion: its raw leg/support action path worsened the student-only stand
speed. A structural `frozen_default` leg/support ownership gate has been
implemented and independently replayed across the full command bank. This is
the immediate stable-chassis engineering baseline. No lower PPO iteration,
teacher blend, or residual scale change is allowed until a new action-contract
hypothesis addresses the raw leg path.

## Update after upper command interface gate

The upper HRL interface is now explicit rather than an external-command
placeholder. `TANDEM-HRL-UpperNavigationSkill-v0` gives PPO two normalized
command dimensions; the validated lower adapter and frozen support executor
give PPO zero lower dimensions. This graph passed Kit registration, fixed
command mapping, lower-contract regression, and a five-scenario command bank.

A bounded upper PPO run (8 iterations, 32 envs, seed 42) and student-only
replay also passed the structural ownership/safety gate. Its short navigation
distance improvement is weak and is not promoted as task success. The next
algorithmic step is upper HRL credit/goal design under this exact interface,
with the lower executor and arm/task outputs frozen. Teacher-student is allowed
only if its deployable student remains two-dimensional and passes the same
student-only gate.

The lower actual-speed caveat remains open, but it does not block this
structural upper experiment. No physical parameter sweep, residual release, or
repeat of rejected lower PPO/teacher branches is authorized.

## Update after teacher-target and direct-teacher separation

The upper teacher task was registered as a sixth task and passed a one-step
contract after two bounded Kit-startup stalls. The same-budget reward-only
teacher PPO run completed and its student-only replay preserved the 2D action,
frozen lower ownership, and zero safety rows, but the distance advantage over
ordinary upper PPO was only `0.003389 m` in the short replay. Raw actor action
also exceeded the deployable normalized range (`1.522045`) and the teacher
match error reached `4.516390`. This candidate is not promoted and the same
teacher-weight/gain sweep is not allowed.

A direct analytic-teacher rollout separated command authority from PPO credit:
the command interface error was zero and the lower chassis remained safe, but
per-environment goal progress was inconsistent. The aggregate was dominated
by one environment, so it is not a navigation pass. The current target is
derived from geometry already visible to the upper policy and is not a strict
privileged teacher.

The next mainline algorithmic gate is therefore a new structural
teacher-student/credit path (privileged critic or explicit supervised action
distillation) with paired starts and a student-only replay. Keep the accepted
`frozen_default` lower executor, upper 2D action width, arm/task outputs, and
all physical parameters frozen. The intermittent Kit constructor stall is
recorded and handled with bounded retries; it does not authorize parameter
tuning or invalidate the successful algorithmic runs.

## Update after asymmetric actor-critic gate

The structural critic-only teacher variant is implemented and verified: actor
input 58, critic input 60, actor output 2, lower executor dimensions 0. It
passed registration, contract, bounded training, and student-only safety/
ownership checks, but its short distance result (`0.817281 -> 0.814181 m`)
did not beat the ordinary upper replay (`0.812512 m`). It is therefore a
valid architecture candidate but not a promoted navigation solution.

Do not extend this exact run or sweep its parameters. The lower chassis remains
the frozen restricted baseline. The next mainline step is upper command
persistence/goal curriculum or a genuinely paired supervised distillation
design, with the same deployable 2D actor and a student-only gate. Arm/grasp
outputs remain frozen until the upper command credit gate has a repeatable
per-environment result.

## Update after Phase 2 grasp-interface and physical-contact probes

The current upper navigation result is not an upper grasp result. Its actor
owns only normalized `vx/wz`; the physical-scene arm IK is disabled and no
gripper action term is registered. A separate grasp-skill variant has now been
added with `base_command=2`, an internal arm IK executor, and a one-dimensional
normalized gripper action (`-1=open`, `+1=close`). Its first Kit wiring smoke
constructed action dim 3 and preserved lower ownership flags. The first smoke
script had an open-value test bug and was corrected; the corrected run hit the
known constructor-stall boundary before environment construction.

Fixed-base physical probes are now recorded as contact diagnostics, not a
success-rate estimate. The reverse `joint3` direction reached the object
region, but tested wrist poses produced either single-finger contact or wrist
pushing. No bilateral-contact, secure-hold, lift, carry, release, or settle
event has passed. The next permitted work is an event-gated grasp smoke with
stage-by-stage logs and explicit negative cases. Do not retrain upper PPO or
change physical parameters until that primitive contract is valid.
