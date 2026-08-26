# Phase 1 decision

Date: 2026-08-19

## Decision

**Final Phase 1 freeze decision: `ESCALATE`.**

The current `BASE_V2` is approved as a **restricted engineering integration
candidate**, not as the runbook's final frozen `base_v1`.

## Why this is not a final PASS

The fixed-seed P1.3 screen completed the tested turn, L-path and stop events
with zero bad-contact/tilt/low-height failures. However, the `-60 deg` case
still produced actual wheel speeds of about `3.65–4.64 rad/s`, with longest
continuous `>3 rad/s` runs of `1–5` steps. The runbook requires sustained
wheel-speed overlimit to be zero even for `PASS_WITH_ENVELOPE`. In addition,
the required five-seed final bank and nominal/upper-percentile payload bank
have not been run. Therefore declaring Phase 1 `PASS_WITH_ENVELOPE` now would
violate the stated gate rather than accelerate the project.

This is an evidence boundary, not a reason to stop HRL development. The lower
interface is frozen for the next integration experiment with the caveat
explicitly carried.

## Accepted lower integration envelope

```yaml
executor: BASE_V2_model_99
valid_vx_range_mps: [-0.25, 0.25]
valid_wz_range_radps: [-0.10, 0.10]
wheel_target_limit_radps: 3.0
wheel_command_shape: signed_left_right_pairs
zero_command_residual: frozen
known_failure: fixed-seed negative-60-degree actual-speed overlimit
payload_status: unmeasured
seed_status: seed-42 evidence only
```

The envelope is an integration restriction, not a claim that all commands
inside it have passed the final bank.

## Algorithm decisions

- The unrestricted wheel-residual PPO branch is rejected: it introduced
  common-mode wheel authority and failed the student-only +30 replay.
- The nonzero yaw-teacher/yaw-only student branch is rejected: training safety
  terms were clean, but student-only ±30 replay retained high wheel speeds and
  degraded negative-yaw completion.
- The measured-speed guard is rejected: it delayed `-60 deg` completion and
  did not close the speed envelope. Its limit and margin will not be swept.
- The frozen TANDEM-HRL adapter smoke passes the wiring gate. Upper wheel
  channels are bypassed; command clipping and target limits are enforced;
  fixed-state wheel-channel invariance is exact. Full command-to-skill
  navigation regression remains pending.

## Next allowed work

Proceed with the HRL framework using the frozen lower adapter and frozen upper
task/arm outputs. The next test must compare the direct lower path and the
adapter path under the same seeded command bank, and must record stop/hold,
rate-limit, termination, and per-environment outcomes. Only after that may an
upper PPO update be considered.

No physical-parameter sweep, unrestricted residual training, or repeat
teacher training is authorized without a new causal observation.

## TANDEM-HRL integration addendum

The production TANDEM regression changes the immediate decision from
"adapter pending" to "adapter integration candidate":

- stand max actual wheel speed: `2.095300 rad/s`, max tilt `0.044544 rad`;
- forward displacement: `1.329609--1.333533 m`;
- positive/negative heading integrals: `+0.033822..+0.038028` and
  `-0.050298..-0.040173 rad`;
- stop-release drift: `0.080802--0.084061 m`;
- safety termination rows: `0` in every scenario.

The final Phase 1 decision remains `ESCALATE`, because motion actual wheel
speed reached `3.276021--4.043001 rad/s` and the five-seed/payload bank is not
closed. This is a restricted lower integration envelope, not a final chassis
claim. The upper HRL/PPO path may proceed with this executor frozen because
the fixed command contract is now functional; the speed caveat must remain in
every upper result.

The generic TANDEM actuator divergence, temporary rear-sign A/B, settling,
re-anchoring, and feedback-disable tests are recorded as rejected branches.
None provides evidence that PPO is the primary cause, and none authorizes
physical-parameter tuning.

## PPO gate and stable fallback addendum

The bounded 8-iteration TANDEM locomotion PPO run is rejected for promotion.
The student-only raw `model_7` stand replay reached `4.082228 rad/s`, whereas
zeroing only its learned leg/support channels reached `2.095300 rad/s` under
the same command and seed. This is a policy action-ownership failure signal;
it is not a reason to sweep damping, friction, stiffness, effort, or gains.

The explicit `leg_executor_mode="frozen_default"` fallback is accepted as the
current stable engineering chassis path. Independent frozen-support runs
passed stand/forward/positive-yaw/negative-yaw/stop with zero safety rows and
correct turn direction; motion max speed remains `3.550952--3.631966 rad/s`,
so the final Phase 1 decision stays `ESCALATE` and the speed caveat is open.

The next algorithmic task is to design a certified leg-support action
projection or zero-posture teacher around this fallback, with a student-only
gate. Until then, the frozen-support executor is the allowed lower provider
for HRL integration; `model_7` is not a lower-policy checkpoint to continue.

## Upper command PPO decision

The upper command action contract is accepted for continued HRL work:

- policy action width is exactly 2 (`vx`, `wz`);
- the lower executor contributes zero policy dimensions;
- fixed command mapping and the existing lower BASE_V2 invariance probe pass;
- the five-scenario upper command bank has zero safety termination rows;
- student-only upper `model_7` replay preserves lower/wheel ownership and has
  zero safety rows.

This does not promote the 8-iteration upper checkpoint as a navigation policy.
Its mean target distance changed only from `0.817281` to `0.812512 m` in the
short replay. The decision is therefore `UPPER_INTERFACE_PASS,
UPPER_PERFORMANCE_PENDING`, while the overall Phase 1 decision remains
`ESCALATE` because the motion speed envelope and full navigation/payload bank
are not closed.

Next work must stay at the HRL algorithm/credit path: goal-to-command
observation, command persistence/braking, and bounded upper curriculum. Keep
the lower adapter, frozen support ownership, arm outputs, effort/damping/
friction/stiffness, and wheel signs unchanged. Any teacher-student branch must
be evaluated student-only before promotion.

## Upper teacher-target decision

The reward-only teacher target is a valid structural experiment but is not a
promoted policy. It preserved action dimension 2, lower/wheel ownership flags,
command error 0, and safety rows 0; however, the 8-iteration student replay
changed mean distance only from `0.817281` to `0.809123 m` versus
`0.812512 m` for the ordinary upper run, while raw actor output reached
`1.522045` and teacher error `4.516390`. This is evidence of a credit/action
boundary issue, not a basis for changing physical parameters or asserting that
PPO optimization itself is broken.

The direct analytic teacher had exact action-interface tracking and zero safety
rows, but only one of four sampled environments made substantial distance
progress. It establishes that the frozen chassis can execute a command teacher
in at least one case, not that the teacher policy is robust. Because its target
uses goal geometry already exposed to the student, it is not strict privileged
teacher-student training.

Decision: keep the frozen lower chassis as the stable restricted baseline and
do not repeat the same teacher reward with parameter sweeps. The next allowed
algorithmic branch is a new privileged-critic or explicit supervised
distillation design with paired starts and a student-only gate. Overall Phase 1
remains `ESCALATE` because the motion speed envelope and full navigation/payload
bank are not closed.

## Asymmetric critic result

The critic-only teacher target is accepted as a wiring experiment, not as a
performance promotion. Actor input stayed 58 and output 2; critic input was
60. Registration, contract, training, and student-only safety/ownership gates
passed. The short student distance result `0.817281 -> 0.814181 m` was weaker
than the ordinary upper result `0.817281 -> 0.812512 m`, so no claim of PPO
credit recovery is allowed.

The next allowed change must be a new upper credit/goal structure with paired
starts and recorded per-environment outcomes. Keep all lower action ownership,
physical parameters, and arm/task outputs frozen. Overall Phase 1 remains
`ESCALATE`.

## Phase 2 boundary decision

The current 2-D upper PPO is navigation-only; its replay cannot supply an
upper grasp success rate. The Phase 2 grasp-skill action contract is isolated
as a new action layout so existing navigation checkpoints are not silently
reinterpreted. Physical probes have not passed bilateral contact or secure
hold, so Phase 2 training and full-chain success reporting remain open. The
next decision cycle is an action/IK/contact-contract cycle, not a damping,
friction, effort, or PPO-duration sweep.
