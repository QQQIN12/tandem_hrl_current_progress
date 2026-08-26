#!/usr/bin/env bash
set -eu
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
SOURCE="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_mjlab_stairs_adapt/2026-08-24_00-14-24_mjlab_bridge3_ppo_from_multiseed_distilled_std02_lr5e5_iter100_env1024/model_99.pt"
cd "$ROOT"
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
/workspace/isaaclab/isaaclab.sh -p scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabRoughEntryBridge3PPOCurriculumSkill-v0 \
  --num_envs 1024 --max_iterations 60 --seed 42 \
  --resume_checkpoint "$SOURCE" --resume_iteration_override 0 \
  --action_std_override 0.03 --policy_learning_rate_override 5e-5 \
  --save_interval 20 \
  --run_name mjlab_bridge3_mean_anneal_model99_std003_lr5e5_iter60_env1024 \
  --headless
