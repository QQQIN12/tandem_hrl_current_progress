# Stationary grasp branch: scope and evidence boundary

Date: 2026-08-19

## Purpose

This is a temporary Phase 2 decomposition.  The lower navigation policy owns no
actions, the four wheel velocity targets are exactly zero, and the policy-side
contract is six Piper arm coordinates plus one physical gripper aperture.  It
is intended to unblock grasp learning while the full wheel-legged navigation
gate remains open.  It does not replace the final four-wheel-legged platform.

## Corrected premise

The earlier `TANDEMGraspSkillEnvCfg` had total action dimension 3, but those
channels were base `vx/wz` plus one gripper coordinate.  Its arm IK was a
zero-dimensional controller following `ee_goal`; PPO did not own the arm.
Training that task could not test arm-gripper policy acquisition.  The new
`TANDEM-HRL-StationaryGraspSkill-v0` contract is seven-dimensional and assigns
the base lock zero policy dimensions.

## Current facts

- Multi-environment contract smoke: arm/gripper action dimension 7, base action
  dimension 0, base command maximum 0, wheel target maximum 0, and open-gripper
  negative secure/lift count 0/2.
- Zero wheel target is not a mechanical wheel lock.  The same smoke measured an
  actual passive wheel-speed peak of `5.022604 rad/s` and base drift of
  `0.034219 m`; this distinction must remain explicit.
- A closed-loop, event-gated reference controller acting only through the same
  seven policy channels reached secure+lift+retain in 15/16 seed-42 randomized
  environments and 16/16 seed-45 randomized environments.  These are teacher
  results, not learned-policy results.
- Plain BC had low held-out action error but scored 0/32 in new-seed physical
  closed loop.  One DAgger aggregation improved secure/lift to 2/32 but retain
  stayed 0/32.  Exposing the event-gated HRL phase improved secure to 5/32 and
  reduced base drift, but retain stayed 0/32.

## Decision

Do not add BC epochs or sweep physics.  The next bounded algorithmic hypothesis
is a hybrid grasp Skill: the validated closed-loop controller supplies the
nominal seven-channel action, while PPO learns a small residual and the upper
HRL layer owns stage transitions.  A zero-residual randomized regression must
pass before PPO training starts.

The hybrid action term, task registration, PPO runner, explicit phase/latch
observation, and zero-residual harness now compile on the server.  Two bounded
runtime attempts stopped at `cfg_ready` before scene construction, so this is
implementation evidence only; it is not yet a zero-residual pass and PPO must
not start until that runtime gate completes.

No result in this branch establishes navigation, carry, placement, release, or
full-chain success.  Those gates remain governed by the runbook and production
event schema.
