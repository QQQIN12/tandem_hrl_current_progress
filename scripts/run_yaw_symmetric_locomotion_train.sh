#!/usr/bin/env bash
set -u
repo=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
cd "$repo"
export PYTHONPATH="$repo/source/quadruped_arm:${PYTHONPATH:-}"
out=reports/phase1/yaw_symmetric_locomotion
mkdir -p "$out"
log="$out/train_min_primary060_resume199_seed42_120_env64.log"
timeout 1800s /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-YawSymmetricLocomotionSkill-v0 \
  --headless --num_envs 64 --max_iterations 120 --save_interval 10 --seed 42 \
  --resume_checkpoint logs/rsl_rl/tandem_yaw_symmetric_locomotion_skill/2026-08-19_22-08-06_yaw_symmetric_scratch_200_env64/model_199.pt \
  --resume_model_only --resume_iteration_override 0 \
  --run_name yaw_symmetric_min_primary060_resume199_120_env64 > "$log" 2>&1
status=$?
printf 'YAW_SYMMETRIC_TRAIN status=%s\n' "$status" >> "$log"
printf 'YAW_SYMMETRIC_TRAIN status=%s\n' "$status"
exit "$status"
