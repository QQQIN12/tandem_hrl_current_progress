#!/usr/bin/env bash
set -eu
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
CKPT="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_mjlab_stairs_adapt/2026-08-24_00-14-24_mjlab_bridge3_ppo_from_multiseed_distilled_std02_lr5e5_iter100_env1024/model_20.pt"
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
cd "$ROOT"
/workspace/isaaclab/isaaclab.sh -p scripts/evaluate_mjlab_b2w_full_route.py \
  --checkpoint "$CKPT" --checkpoint_contract adapted_source \
  --num_envs 1 --steps 1000 --seed 42 --command_vx 0.4 \
  --start_x_offset 29 --report_interval 1000 --policy_action_clip 5 \
  --diagnostic_rough_noise_max 0.031 --diagnostic_rough_noise_step 0.005 \
  --headless
