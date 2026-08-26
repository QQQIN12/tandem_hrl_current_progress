#!/usr/bin/env bash
set -euo pipefail
source /root/gpufree-data/tandem_hrl_workspace/project.env
cd "$PROJECT_ROOT"

# Recorded command shapes; credentials are intentionally not stored.
"$ISAAC_PY" legacy_zyb_check/evaluate_checkpoint_stability_test.py \
  --task ZYB-PhysicalSafeLower-v0 \
  --checkpoint logs/rsl_rl/maniploco/2026-08-18_09-08-24_wheel_only_signfix_gain8_damp6_teacher_model100/model_25.pt \
  --num_envs 4 --num_steps 300 --zero_actions \
  --base_command_grid=-0.25,0.25,2,-0.10,0.10,2 \
  --out_csv reproduction_results/p0_smoke_base_summary.csv \
  --per_env_csv reproduction_results/p0_smoke_base_per_env.csv \
  --trace_csv reproduction_results/p0_smoke_base_steps.csv \
  --headless --experience /workspace/isaaclab/apps/isaaclab.python.kit --device cuda:0

# HRL event spotcheck: TACTIC-HRL-Unified-v0, 2 env, 30 zero-action steps.
# Full console evidence is in HRL-EVENT-SPOTCHECK.log.
