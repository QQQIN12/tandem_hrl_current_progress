#!/usr/bin/env bash
set -eu
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
cd "$ROOT"
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
/workspace/isaaclab/isaaclab.sh -p scripts/distill_mjlab_b2w_successful_rough_entry.py \
  --checkpoint reports/phase1/atec_skill_training/distilled_rough_entry_seed123_seed7_top64.pt \
  --output reports/phase1/atec_skill_training/distilled_rough_entry_seed123_seed7_seed999_rehearsal.pt \
  --num_envs 512 --steps 700 --seed 999 --command_vx 0.4 --start_x_offset 29 \
  --teacher_std 0.5 --policy_action_clip 5 --success_progress 2.5 \
  --minimum_successes 8 --top_trajectories 64 --bc_epochs 15 \
  --bc_batch_size 4096 --bc_learning_rate 2e-5 --anchor_weight 0.2 \
  --diagnostic_rough_noise_max 0.021 --diagnostic_rough_noise_step 0.005 --headless
