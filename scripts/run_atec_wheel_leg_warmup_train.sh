#!/usr/bin/env bash
set -uo pipefail

project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
teacher_checkpoint="$project_root/logs/rsl_rl/tandem_atec_wheel_teacher_skill/2026-08-19_13-49-20_wheel_teacher_fixed_contract_50/model_49.pt"
cd "$project_root"
source /root/gpufree-data/tandem_hrl_workspace/project.env
mkdir -p reports/phase1/atec_skill_training

log_path=reports/phase1/atec_skill_training/wheel_leg_warmup_seed42_train8.log
status_path=reports/phase1/atec_skill_training/wheel_leg_warmup_seed42_train8.status
set +e
timeout 420s /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-WheelLegWarmupSkill-v0 \
  --headless \
  --num_envs 64 \
  --max_iterations 8 \
  --save_interval 4 \
  --seed 42 \
  --run_name wheel_teacher_to_16d_protected_8 \
  --wheel_teacher_actor_checkpoint "$teacher_checkpoint" \
  --freeze_transferred_actor \
  --physical_action_dim 12 \
  --leg_action_std_override 0.05 \
  --wheel_action_std_override 0.20 2>&1 | tee "$log_path"
run_status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$run_status" > "$status_path"
printf 'ATEC_WHEEL_LEG_WARMUP_TRAIN status=%s log=%s\n' \
  "$run_status" "$log_path"
exit "$run_status"
