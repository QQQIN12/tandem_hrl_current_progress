#!/bin/bash
set -euo pipefail
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
export TANDEM_ACCEPTED_B2W_SKILL_MANIFEST="$ROOT/reports/phase1/atec_skill_training/task_a_skill_bank_bootstrap_manifest.json"
cd "$ROOT"
exec /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullTraversal-v0 \
  --num_envs 256 --max_iterations 100 --save_interval 25 \
  --run_name canonical_skill_map_stage1_100_env256 --headless
