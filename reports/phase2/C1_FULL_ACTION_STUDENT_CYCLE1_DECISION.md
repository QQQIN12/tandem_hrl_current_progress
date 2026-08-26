# P2-SO-C1 full-action student cycle 1 decision

Date: 2026-08-19

## Decision

Naive behavior cloning is rejected as the C1 deployment route. The evidence
supports DAgger-style on-policy state aggregation with a bounded contact-start
shield. No phase-conditioned or shielded result counts as final deployment.

## Dataset evidence

The support-conditioned full-action teacher was rolled out for 64 environments
and 400 steps. Only placement-valid trajectories were admitted to BC.

- seed92: release 28/64, settled 24/64, placement 16/64;
- seed93: identical counts and identical total collision steps (2895).

The two fixed-reset datasets are effectively duplicates; they were not merged
to inflate sample count. Seed92 supplied 16 successful trajectories, split at
trajectory level into 13 training and 3 validation trajectories.

## Phase-free full-action BC

Checkpoint:
`reports/phase2/static_place_bc_student_seed94/student_actor.pt`

- actor contract: 53-D actor-visible physical observation -> 7 full normalized
  arm/gripper actions;
- validation MSE: 0.001339;
- validation MAE: 0.01406;
- closed-loop seed95: bilateral 16/16, secure 0/16, support/release/settle/
  placement 0/16.

Low offline error did not transfer to closed loop.

## Phase-conditioned diagnostic

A 54-D student appended the scripted normalized place step. This is explicitly
curriculum-only and violates the final no-oracle-phase actor contract.

- validation MSE: 0.001320;
- closed-loop seed97: bilateral 16/16, secure 0/16, support 13/16,
  release/settle/placement 0/16;
- finger-platform collision: 371 total steps.

Phase did not repair secure acquisition and is not the primary missing variable.

## Contact-start shield diagnostic

The shield uses the validated C0 retention action, then hands full action
ownership to the phase-free student.

- 12-step shield, seed98: secure 0/16, support 0/16;
- 32-step shield, seed99: secure 16/16, support 0/16, zero collision and zero
  termination.

The earlier 90-step reset validation had a worst maximum contact streak of 61
steps, so up to roughly 29 settling steps were needed before sustained contact.
The 32-step result confirms that contact startup can be isolated, but the
student still leaves the successful state distribution after handoff.

## Error localization

Offline phase-free BC mean action error was 0.0187 over the first eight steps,
versus 0.0075 over steps 100--220. The first window is exactly where the event
tracker requires eight consecutive secure-contact steps. Small action error is
therefore amplified before the student reaches its well-fit trajectory region.

## Next bounded structural cycle

1. Add a DAgger collector in which the full-action student drives the state
   distribution while the support-conditioned teacher labels every visited
   state.
2. Use a safety mixture only when secure contact is at risk; log teacher/student
   ownership per step.
3. Aggregate by trajectory and failure family, not by duplicating deterministic
   seeds.
4. Retrain the 53-D phase-free student on original successful teacher data plus
   DAgger recovery states.
5. Evaluate shield schedules 32 -> 16 -> 0. A candidate is not promoted unless
   it reaches the runbook gates: release >=85%, settled >=80%, placement >=75%.
6. Do not change friction, damping, mass, or event thresholds in this cycle.

This preserves the learning-based HRL mainline: the final C1 Skill actor must
own the physical action, while teacher, reset, and shield are temporary
curriculum mechanisms that are progressively removed.
