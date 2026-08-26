# P2-SO-C1 validated grasp reset and residual PPO cycle 2 decision

Date: 2026-08-19

## Decision

- The validated grasp reset fixture is **PASS** as curriculum infrastructure.
- The support-conditioned physical release teacher is **feasible but not yet robust**.
- Residual PPO cycle 2 shows a small paired-seed improvement, but **does not pass** the runbook C1 placement gate. No checkpoint is frozen.
- No friction, damping, mass, contact threshold, or other physical parameter was tuned in this cycle.

Runbook P2-SO-C1 gates:

- release >= 85%;
- settled on target >= 80%;
- placement within training tolerance >= 75%.

## False premise corrected

The first seed80 snapshot was recorded from a historical `retention_latched`
condition. That did not prove that bilateral contact and secure grasp were still
true at the snapshot instant. Replaying it produced 0/8 secure resets.

A new seed83 snapshot was collected only when all current physical conditions
were true at the same instant:

- current bilateral contact: true;
- current secure: true;
- current lift: true;
- left/right finger-object force: 0.4749 / 0.2445 N;
- object-gripper slip: 0.00832 m.

The reset also had to preserve the existing C0 retention actuator target, not
only instantaneous joint positions. This is controller-state completeness, not
a physics-parameter change.

## Grasp-reset negative-control validation

Report: `reports/phase2/grasp_reset_validation_retention_target_seed85/summary.json`

- secure hold: 8/8;
- end-of-hold bilateral + secure: 8/8;
- maximum secure bilateral streak: 61--80 steps;
- maximum hold slip: 0.00014--0.00238 m;
- after physical open, bilateral + secure lost: 8/8;
- natural object descent after open: 0.0219--0.0254 m;
- termination rows: 0.

This excludes a hidden attachment/fixed-joint explanation. The object pose is
written once as reset assistance and is not written during the episode.

## Release-readiness diagnosis

The first grasp-reset teacher baseline reached target support at steps 224--228,
but lost bilateral contact at steps 226--245 and did not execute the fixed-time
open command until step 279. Therefore release was 0/8: the object stopped being
secure before the commanded release. The event definition was not relaxed.

The structural correction changed only the new C1 curriculum teacher to open
atomically one control step after current target-platform support is detected.
Seed88 then produced support/release/settled/placement 8/8 with zero drop,
collision, or termination.

## Paired seed91 strict comparison

All rows use 16 environments, 400 steps, the same validated reset, the same
support-conditioned release, and the same seed.

| Candidate | Release | Settled | Placement | Drop | Collision envs / steps | Raw action max |
|---|---:|---:|---:|---:|---:|---:|
| zero residual teacher | 15/16 | 14/16 | 9/16 (56.25%) | 2 | 9 / 445 | 0.000 |
| PPO model20 | 16/16 | 15/16 | 9/16 (56.25%) | 0 | 7 / 254 | 0.607 |
| PPO model40 | 11/16 | 8/16 | 8/16 (50.00%) | 5 | 5 / 156 | 6.302 |
| PPO model49 | 15/16 | 15/16 | 10/16 (62.50%) | 1 | 1 / 145 | 0.747 |

Model49 improves placement by one environment and substantially reduces the
number of collision environments relative to the paired zero-residual baseline.
That is evidence of learning signal, but 62.5% remains below the 75% placement
gate. Model40 also demonstrates that later PPO training is not monotonic.

## Next route

Do not launch another reward-weight or PPO-hyperparameter sweep. The next
structural cycle is teacher-student distillation:

1. collect actor-visible 53-D observations and the full physical arm/gripper
   teacher targets from the validated C1 trajectory;
2. train a student to output the full seven arm/gripper actions, rather than a
   residual around a permanently scripted controller;
3. validate student-only hover -> descend -> support-conditioned release ->
   settle under the same physical event tracker;
4. only then use a short bounded PPO fine-tune if the student-only result shows
   a specific residual failure family;
5. progressively remove grasp-reset and scripted release assistance as required
   by the runbook before unified Task/Skill deployment.

The final policy must remain learning-based and must autonomously own the Skill
action; the teacher and grasp reset are curriculum mechanisms, not deployment
claims.
