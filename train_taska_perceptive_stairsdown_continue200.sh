#!/bin/bash
set -euo pipefail

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
SOURCE="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_perceptive_himloco_stairs/2026-08-23_00-12-43_taska_mesh_stairsdown_from_him25_train50_env512_clip6/model_49.pt"
TASK=TANDEM-HRL-ATEC-TaskA-OfficialB2W-PerceptiveHIMLocoStairsDownTaskAAcceptance-v0
LOG="$ROOT/logs/train/taska_mesh_stairsdown_from_transfer49_continue200_env512_clip6.log"
cd "$ROOT"

/workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task "$TASK" \
  --num_envs 512 \
  --max_iterations 200 \
  --save_interval 50 \
  --resume_checkpoint "$SOURCE" \
  --resume_iteration_override 0 \
  --run_name taska_mesh_stairsdown_from_transfer49_continue200_env512_clip6 \
  --seed 43 --headless >"$LOG" 2>&1

tail -n 80 "$LOG"
