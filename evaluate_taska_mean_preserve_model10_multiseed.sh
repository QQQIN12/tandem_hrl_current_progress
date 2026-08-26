#!/bin/bash
set -euo pipefail

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
RUN="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_perceptive_himloco_stairs/2026-08-23_00-43-39_taska_mesh_stairsdown_mean_preserve_from49_train50_std008_lr2e5"
TASK=TANDEM-HRL-ATEC-TaskA-OfficialB2W-PerceptiveHIMLocoStairsDownTaskAAcceptance-v0
cd "$ROOT"

evaluate_one() {
  local seed="$1"
  local out="$ROOT/reports/stairs_down_to_hold_gate/taska_mesh_mean_preserve_model10_seed${seed}_env16.csv"
  local log="/tmp/taska_mesh_mean_preserve_model10_seed${seed}_env16.log"
  /workspace/isaaclab/_isaac_sim/python.sh scripts/evaluate_himloco_task_a_stairs.py \
    --task "$TASK" --checkpoint "$RUN/model_10.pt" \
    --num_envs 16 --steps 700 --seed "$seed" \
    --disable_option_termination --minimum_traversal_local_x_m 9.0 \
    --post_traversal_grace_steps 50 --out_csv "$out" --headless >"$log" 2>&1
  grep -E 'HIMLOCO_TASK_A_STAIRS' "$log" | tail -1
}

for seed in 43 44 45; do evaluate_one "$seed" & done
wait
