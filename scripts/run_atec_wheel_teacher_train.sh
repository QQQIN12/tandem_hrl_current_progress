#!/usr/bin/env bash
set -uo pipefail

project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
cd "$project_root"
source /root/gpufree-data/tandem_hrl_workspace/project.env
mkdir -p reports/phase1/atec_skill_training

log_path=reports/phase1/atec_skill_training/wheel_teacher_seed42_train50.log
status_path=reports/phase1/atec_skill_training/wheel_teacher_seed42_train50.status
set +e
timeout 600s /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-WheelTeacherSkill-v0 \
  --headless \
  --num_envs 64 \
  --max_iterations 50 \
  --save_interval 10 \
  --seed 42 \
  --run_name wheel_teacher_fixed_contract_50 2>&1 | tee "$log_path"
run_status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$run_status" > "$status_path"
printf 'ATEC_WHEEL_TEACHER_TRAIN status=%s log=%s\n' \
  "$run_status" "$log_path"
exit "$run_status"
