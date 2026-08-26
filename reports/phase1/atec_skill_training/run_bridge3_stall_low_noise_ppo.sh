#!/usr/bin/env bash
set -eu
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
SOURCE="$ROOT/reports/phase1/atec_skill_training/distilled_rough_entry_seed123_seed7_seed999_rehearsal.pt"
cd "$ROOT"
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
/workspace/isaaclab/isaaclab.sh -p scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabRoughEntryBridge3PPOCurriculumSkill-v0 \
  --num_envs 1024 --max_iterations 100 --seed 42 \
  --resume_checkpoint "$SOURCE" --resume_iteration_override 0 \
  --action_std_override 0.03 --policy_learning_rate_override 5e-5 \
  --save_interval 20 \
  --run_name mjlab_bridge3_stall_failure_from_accepted2cm_std003_lr5e5_iter100_env1024 \
  --headless
