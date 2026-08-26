# Phase 2 C1 engineering teacher and learning-route decision

Date: 2026-08-19

## Decision

`P2-SO-C1` is **BLOCKED as a screening-passed learned skill**.  It is not a
Phase 2 pass and no C1 checkpoint is frozen.

The best strict 64-environment physical teacher result is:

| Metric | Result | Runbook gate | Decision |
|---|---:|---:|---|
| secure | 64/64 (100.00%) | diagnostic | pass |
| target support | 64/64 (100.00%) | diagnostic | pass |
| release | 54/64 (84.38%) | >=85% (55/64) | fail by 1 env |
| settled on target | 52/64 (81.25%) | >=80% (52/64) | pass |
| placement | 40/64 (62.50%) | >=75% (48/64) | fail by 8 envs |
| drop | 8/64 (12.50%) | diagnostic | residual failure |
| finger/platform collision | 0 envs, 0 steps | must not grow | pass |
| termination rows | 0 | diagnostic | pass |

Evidence: `reports/phase2/static_place_offcenter_retry_seed118/summary.json`.
The test used 64 environments, 650 steps, seed 118, zero policy residual,
validated physical-grasp reset, and no object-pose writes during the episode.
It is a curriculum teacher baseline, not a learned-policy evaluation and not a
final deployment test.

## Causal finding from the final bounded probe

The proposed single off-center retry was enabled for one strict test.  It
triggered in 0/64 environments.  All first target-support events were already
inside the 5 cm release-readiness window.  Therefore the premise that the
remaining placement failures were caused by an off-center first support was
false for this bank.

The failure occurs mainly after support/release:

- 14 released environments did not become valid placements;
- 12 settled environments were outside placement tolerance;
- only 2 released environments failed to settle;
- final XY error median was 48.39 mm and p75 was 60.86 mm;
- eight drop cases produced a heavy-tailed final-error distribution, so the
  p90/max values are not representative of near-target placement accuracy.

The retry branch is retained only as recorded experimental code and disabled
in the production task configuration.  No further scripted retry states will
be added.

## Evidence accumulated before the final probe

### Validated rigid-body grasp reset

`reports/phase2/grasp_reset_validation_retention_target_seed85/summary.json`
proved 8/8 physical holds with bilateral contact and secure grasp.  Opening the
gripper caused 8/8 loss of bilateral/secure contact and 21.9--25.4 mm natural
descent.  The reset writes the validated state once at reset and does not move
the object during an episode.

### Engineering teacher progression

| Configuration | Release | Settled | Placement | Collision |
|---|---:|---:|---:|---:|
| original fixed-time teacher, seed 91 | 15/16 | 14/16 | 9/16 | 9 envs / 445 steps |
| contact hold + release-relative retract, seed 105 | 59/64 | 49/64 | 36/64 | 0 |
| one target-frame command correction, seed 111 | 54/64 | 52/64 | 40/64 | 0 |
| longer support streak, seed 112 | 54/64 | 46/64 | 38/64 | no gain |
| release XY readiness, seed 117 | 54/64 | 52/64 | 40/64 | 0 |
| bounded off-center retry, seed 118 | 54/64 | 52/64 | 40/64 | 0; retry 0/64 |

Only one target-frame correction was admitted from measured signed XY bias.
The longer support streak and retry were rejected.  This was not a physical
parameter sweep.

### Learning routes

- Residual PPO cycle 2, seed 91: best `model_49` produced 10/16 placement.
- Residual PPO cycle 3 on the safer teacher, seed 108: `model_49` produced
  30/64 placement with 10 drops and 10 collision environments; all checkpoints
  were rejected.
- Feed-forward behavioral cloning, phase-conditioned cloning, and bounded
  DAgger did not preserve secure grasp and complete placement in closed loop.
- A GRU student reached validation MAE 0.004746 on successful teacher
  trajectories, but closed-loop evaluation produced at most 2/16 supports and
  0 releases/placements without a retention shield; a 32-step shield still
  produced only 1/16 support and 0 placements.

These results disprove the inference that low offline imitation error is enough
to obtain a stable learned rigid-body skill.  The dominant issue is
closed-loop state-distribution shift plus post-release placement dynamics, not
an absence of another PPO gain or physics-parameter sweep.

Detailed evidence:

- `reports/phase2/C1_GRASP_RESET_AND_RESIDUAL_CYCLE2_DECISION.md`
- `reports/phase2/C1_FULL_ACTION_STUDENT_CYCLE1_DECISION.md`
- `reports/phase2/static_place_gru_student_seed114/`
- `reports/phase2/static_place_best_teacher_dataset_seed113/`

## Runbook boundary and next action

The runbook allows two structurally different C1 decision cycles, then requires
an object/platform envelope or `BLOCK`.  Those cycles have been exhausted:
release readiness/trajectory representation and learned-policy transfer both
failed the placement gate.  There is no measured object/platform variable on
which a truthful narrower envelope can yet be defined; selecting only favorable
environment indices would be seed cherry-picking, not an envelope.

Accordingly:

1. Keep C0 frozen and keep the validated grasp reset as a curriculum tool.
2. Keep the best collision-free C1 teacher only as a non-passing data/diagnostic
   teacher; do not freeze it as a learned skill.
3. Stop C1 state-machine expansion and blind parameter tuning.
4. In parallel, build and unit-test the learning HRL Task/Skill contracts and
   C2/C3 observations, action adapters, events, and handoff interfaces.  These
   are engineering preparation, not permission to claim C2/C3 or Phase 2 pass.
5. Do not enter C4/full-chain confirmation until C1 is repaired by a genuinely
   new causal layer (for example a contact-conditioned learned release/settle
   controller trained from on-policy closed-loop data), or a measurable honest
   object/platform envelope is established.

The main line remains learning-based HRL with Task/Skill decomposition and real
rigid-body grasp/release/settle events.  No pregrasp-only success, pose transfer,
adhesion, or hidden scripted task completion is accepted.
