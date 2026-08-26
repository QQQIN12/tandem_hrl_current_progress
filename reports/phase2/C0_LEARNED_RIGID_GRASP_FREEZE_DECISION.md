# P2-SO-C0 learned rigid grasp screening decision

Date: 2026-08-19

Decision: `PASS` for the isolated C0 grasp Skill screening gate. Freeze the
candidate checkpoint below and proceed to C1 static physical placement. This is
not a Phase 2 PASS and is not evidence that the mobile wheel-legged base is
frozen.

## Frozen candidate

- Checkpoint: `logs/rsl_rl/tandem_stationary_grasp_residual/2026-08-19_14-37-19_zero_anchor_residual_50/model_49.pt`
- Policy contract: seven learned bounded residual actions around the nominal
  closed-loop grasp controller.
- Residual scale: 0.08 in the action term; maximum normalized actor output in
  confirmation was 0.305340.
- Training: PPO, seed 52, 64 environments, 50 iterations, 76,800 environment
  steps, exact zero actor-mean initialization.
- Physical semantics: dynamic rigid object, bilateral link7/link8 contact,
  contact-conditioned secure/lift/retain events. No adhesion, teleport, fixed
  joint, proximity-only success, or physics-parameter sweep.

## Three-seed confirmation

| Seed | Episodes | Bilateral | Secure | Lift | Retained at end | Finger/platform persistent collision | Terminations |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 53 | 32 | not recorded by pre-platform evaluator | 32/32 | 32/32 | 32/32 | not recorded | 0 |
| 54 | 32 | 32/32 | 32/32 | 32/32 | 32/32 | 0 steps, max streak 0 | 0 |
| 55 | 32 | 32/32 | 32/32 | 32/32 | 31/32 | 0 steps, max streak 0 | 0 |

Aggregate secure and lift are 96/96 (100%, Wilson 95% CI
[96.15%, 100%]). Aggregate retain given lift is 95/96 (98.96%, Wilson
95% CI [94.33%, 99.82%]). The one seed-55 failure is real: environment 2
lifted and then dropped, ending with relative lift -0.730000 m. It is counted as
a C0 failure and is not hidden by the aggregate.

Runbook P2-SO-C0 screening thresholds are bilateral contact >=85%, secure given
contact >=85%, hold given lift >=85%, with no persistent increase in unintended
finger/platform collision. The recorded candidate clears these thresholds.

## Evidence

- `reports/phase2/residual_grasp_ppo_train50/seed52.log`
- `reports/phase2/residual_grasp_ppo_eval_model49_seed53/summary.json`
- `reports/phase2/residual_grasp_ppo_eval_model49_seed54_platform_contact/summary.json`
- `reports/phase2/residual_grasp_ppo_eval_model49_seed55_platform_contact_retry1/summary.json/summary.json`
- `reports/phase2/residual_grasp_ppo_eval_model49_seed55_platform_contact_retry1/run.log`

## Envelope and unresolved items

- Seed 53 predates platform-side collision instrumentation, so collision
  confirmation has two independent post-instrumentation seeds, not three.
- The static branch has zero base policy action and zero wheel target but is not
  a mechanical wheel lock. It is a deterministic-support curriculum branch.
- Maximum observed base XY drift in the three evaluations was 0.033294 m.
- The mobile wheel-legged base still lacks validated yaw tracking. Therefore
  this C0 freeze permits C1 primitive development only; it cannot satisfy the
  runbook Phase 2 entrance/final mobile-chain requirements.
- Do not spend more C0 training budget merely to turn 98.96% into 99%.

