#!/bin/bash
set -euo pipefail

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
RUN="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_perceptive_himloco_stairs/2026-08-23_00-30-10_taska_mesh_stairsdown_from_transfer49_continue200_env512_clip6"
TASK=TANDEM-HRL-ATEC-TaskA-OfficialB2W-PerceptiveHIMLocoStairsDownTaskAAcceptance-v0
OUT="$ROOT/reports/stairs_down_to_hold_gate/taska_mesh_continue200_model100_seed42_env16.csv"
LOG=/tmp/taska_mesh_continue200_model100_seed42_env16.log
cd "$ROOT"

/workspace/isaaclab/_isaac_sim/python.sh scripts/evaluate_himloco_task_a_stairs.py \
  --task "$TASK" \
  --checkpoint "$RUN/model_100.pt" \
  --num_envs 16 --steps 700 --seed 42 \
  --disable_option_termination \
  --minimum_traversal_local_x_m 9.0 \
  --post_traversal_grace_steps 50 \
  --out_csv "$OUT" --headless >"$LOG" 2>&1

grep -E 'HIMLOCO_TASK_A_STAIRS' "$LOG" | tail -1
