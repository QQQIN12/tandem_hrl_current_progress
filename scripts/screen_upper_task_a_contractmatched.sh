#!/bin/bash
set -euo pipefail
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
RUN="$ROOT/logs/rsl_rl/tandem_atec_task_a_full_route_hrl/2026-08-22_06-32-05_fixedseed_bootstrap_skillbank_300_env256"
export TANDEM_ACCEPTED_B2W_SKILL_MANIFEST="$ROOT/reports/phase1/atec_skill_training/task_a_skill_bank_bootstrap_manifest.json"
cd "$ROOT"
for STEP in 25 50 100 299; do
  echo "=== model_${STEP} start $(date -Is) ==="
  /workspace/isaaclab/_isaac_sim/python.sh scripts/evaluate_task_a_full_route_hrl.py \
    --task TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullRoute-Eval-v0 \
    --checkpoint "$RUN/model_${STEP}.pt" --num_envs 8 --steps 2000 --seed 42 \
    --out_csv "reports/task_a_upper_contractmatched_model${STEP}_seed42_env8_steps2000.csv" \
    --headless
  echo "=== model_${STEP} done $(date -Is) ==="
done
