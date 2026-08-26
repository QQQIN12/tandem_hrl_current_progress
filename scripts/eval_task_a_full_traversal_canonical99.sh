#!/bin/bash
set -euo pipefail
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
RUN="$ROOT/logs/rsl_rl/tandem_atec_task_a_full_traversal_hrl/2026-08-22_07-23-27_canonical_skill_map_stage1_100_env256"
export TANDEM_ACCEPTED_B2W_SKILL_MANIFEST="$ROOT/reports/phase1/atec_skill_training/task_a_skill_bank_bootstrap_manifest.json"
cd "$ROOT"
exec /workspace/isaaclab/_isaac_sim/python.sh scripts/evaluate_task_a_full_route_hrl.py \
  --task TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullTraversal-Eval-v0 \
  --checkpoint "$RUN/model_99.pt" --num_envs 16 --steps 6000 --seed 42 \
  --out_csv reports/task_a_fulltraversal_canonical99_fixedroute_seed42_env16_steps6000.csv \
  --headless
