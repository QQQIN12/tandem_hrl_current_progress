#!/usr/bin/env bash
set -eu
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
SOURCE="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_mjlab_stairs_adapt/2026-08-24_00-57-25_mjlab_exact_route_bridge3_stall_ema_std0015_lr1e4_iter100_env512/model_20.pt"
cd "$ROOT"
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
/workspace/isaaclab/isaaclab.sh -p scripts/distill_mjlab_b2w_successful_rough_entry.py \
  --checkpoint "$SOURCE" \
  --output reports/phase1/atec_skill_training/distilled_exact_bridge3_model20_tinynoise001.pt \
  --num_envs 512 --steps 700 --seed 42 --command_vx 0.4 --start_x_offset 29 \
  --teacher_std 0.01 --policy_action_clip 5 --success_progress 2.5 \
  --minimum_successes 8 --top_trajectories 64 --bc_epochs 50 \
  --bc_batch_size 4096 --bc_learning_rate 1e-4 --anchor_weight 0.1 \
  --diagnostic_rough_noise_max 0.031 --diagnostic_rough_noise_step 0.005 --headless
