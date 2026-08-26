#!/usr/bin/env bash
set -eu
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
SOURCE="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_mjlab_stairs_adapt/2026-08-24_00-57-25_mjlab_exact_route_bridge3_stall_ema_std0015_lr1e4_iter100_env512/model_20.pt"
cd "$ROOT"
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
/workspace/isaaclab/isaaclab.sh -p scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabExactRouteBridge3PPOCurriculumSkill-v0 \
  --num_envs 512 --max_iterations 100 --seed 42 \
  --resume_checkpoint "$SOURCE" --resume_iteration_override 0 \
  --action_std_override 0.01 --policy_learning_rate_override 2e-5 \
  --save_interval 20 \
  --run_name mjlab_exact_route_bridge3_stall_model20_std001_lr2e5_iter100_env512 \
  --headless
