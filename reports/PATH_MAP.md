# Path Map

| Historical/reference path | New server path | Status |
|---|---|---|
| `/root/gpufree-data/tandem_hrl_620d798` | `/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress` | Main working tree |
| `/root/gpufree-data/legacy_zyb_check` | `/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress/legacy_zyb_check` | Historical evaluator and evidence |
| `/root/gpufree-data/checkpoints/TANDEM_HRL` | `checkpoints/TANDEM_HRL` | Current TANDEM checkpoint tree |
| `/root/gpufree-data/.../quadruped_arm_V3_tandem_inertia.usd` | `source/quadruped_arm/quadruped_arm/robots/assets/quadruped_arm_V3_tandem_inertia.usd` | Current USD; loaded by P0 |
| `/root/gpufree-data/.../model_25.pt` | `logs/rsl_rl/maniploco/2026-08-18_09-08-24_wheel_only_signfix_gain8_damp6_teacher_model100/model_25.pt` | Stable lower-body teacher; used by P0 |
| `/workspace/isaaclab` | `/workspace/isaaclab` | Immutable Isaac Lab/Sim installation; runtime entry is in `project.env` |
| `/root/gpufree-data/tandem_hrl_workspace/runs` | `/root/gpufree-data/tandem_hrl_workspace/runs` | Future run outputs; no training run created |
