#!/bin/bash
set -euo pipefail
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
RUN=$ROOT/logs/rsl_rl/tandem_atec_official_b2w_perceptive_himloco_stairs/2026-08-22_00-55-10_bridge04516_from_bridge224_train25_env512
cd "$ROOT"
for model in 225 230 235 240 245 248; do
  log="/tmp/stairsup_source0523_bridge45_model${model}_screen.log"
  out="reports/stairsup_source0523_bridge45_model${model}_seed42_env16_steps600.csv"
  /workspace/isaaclab/_isaac_sim/python.sh scripts/evaluate_himloco_task_a_stairs.py \
    --task TANDEM-HRL-ATEC-TaskA-OfficialB2W-PerceptiveHIMLocoStairsUpAcceptance-v0 \
    --checkpoint "$RUN/model_${model}.pt" --num_envs 16 --steps 600 --seed 42 \
    --out_csv "$out" --headless > "$log" 2>&1
  grep -E 'HIMLOCO_TASK_A_STAIRS' "$log" | tail -1
done
