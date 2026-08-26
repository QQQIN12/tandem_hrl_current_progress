#!/usr/bin/env bash
set -u
project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
cd "$project_root"
export PYTHONPATH="$project_root/source/quadruped_arm:${PYTHONPATH:-}"
mkdir -p reports/phase1/atec_skill_training

log_path=reports/phase1/atec_skill_training/wheel_teacher_omni_seed42_train200.log
timeout 1200s /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-WheelTeacherOmniSkill-v0 \
  --headless --num_envs 128 --max_iterations 200 --save_interval 20 --seed 42 \
  --run_name wheel_teacher_omni_operational_200 \
  --resume_checkpoint logs/rsl_rl/tandem_atec_wheel_teacher_skill/2026-08-19_13-49-20_wheel_teacher_fixed_contract_50/model_49.pt \
  --resume_model_only --resume_iteration_override 0 \
  > "$log_path" 2>&1
status=$?
printf 'ATEC_WHEEL_TEACHER_OMNI_TRAIN status=%s\n' "$status" >> "$log_path"
printf 'ATEC_WHEEL_TEACHER_OMNI_TRAIN status=%s\n' "$status"
exit "$status"
