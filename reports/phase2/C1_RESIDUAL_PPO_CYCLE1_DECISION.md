# C1 bounded residual PPO cycle 1 decision

Date: 2026-08-19

Decision: discard all checkpoints from this cycle. Do not extend training.

The candidate used a 53-dimensional physical observation without scripted
place step/task ID, seven residual actions scaled by 0.08, exact zero actor-mean
initialization, 64 environments, seed 76, 50 PPO iterations, and 76,800
environment steps. C0 actions were forced to zero residual until the real secure
handoff. No physical parameters were swept.

Strict seed-77 screening (8 episodes per checkpoint, 760 steps) produced:

| Candidate | Secure | Release | Settled | Placement |
|---|---:|---:|---:|---:|
| atomic nominal, zero residual | 8/8 | 7/8 | 7/8 | 5/8 |
| PPO model 20 | 8/8 | 3/8 | 3/8 | 0/8 |
| PPO model 40 | 8/8 | 4/8 | 4/8 | 3/8 |
| PPO model 49 | 8/8 | 4/8 | 4/8 | 3/8 |

Training reward increased, but strict placement did not. This rejects the
premise that more iterations on the same reward/credit representation are the
next action. The next causal layer is trajectory representation: the nominal
controller regulates only gripper-center position and leaves orientation
unconstrained during transport. A single 6D pose-preserving DLS candidate will
be tested before any second learning cycle.

Evidence:

- `reports/phase2/static_place_residual_train50/seed76.log`
- `reports/phase2/static_place_atomic_baseline_seed77/summary.json`
- `reports/phase2/static_place_residual_screen_seed77_model20/summary.json`
- `reports/phase2/static_place_residual_screen_seed77_model40/summary.json`
- `reports/phase2/static_place_residual_screen_seed77_model49/summary.json`
- `logs/rsl_rl/tandem_static_place_residual/2026-08-19_15-42-09/`

