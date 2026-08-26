#!/bin/bash
set -euo pipefail
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
RUN="$ROOT/logs/rsl_rl/tandem_atec_task_a_full_traversal_hrl/2026-08-22_07-23-27_canonical_skill_map_stage1_100_env256"
export TANDEM_ACCEPTED_B2W_SKILL_MANIFEST="$ROOT/reports/phase1/atec_skill_training/task_a_skill_bank_bootstrap_manifest.json"
cd "$ROOT"
for STEP in 0 25 50 75 99; do
  echo "=== traversal model_${STEP} start $(date -Is) ==="
  /workspace/isaaclab/_isaac_sim/python.sh scripts/evaluate_task_a_full_route_hrl.py \
    --task TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullTraversal-v0 \
    --checkpoint "$RUN/model_${STEP}.pt" --num_envs 64 --steps 600 --seed 42 \
    --out_csv "reports/task_a_upper_fulltraversal_canonical_model${STEP}_seed42_env64_steps600.csv" \
    --headless
  echo "=== traversal model_${STEP} done $(date -Is) ==="
done
