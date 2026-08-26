#!/usr/bin/env bash
set -uo pipefail

project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
teacher_checkpoint="$project_root/logs/rsl_rl/tandem_atec_wheel_teacher_skill/2026-08-19_13-49-20_wheel_teacher_fixed_contract_50/model_49.pt"
cd "$project_root"
source /root/gpufree-data/tandem_hrl_workspace/project.env
mkdir -p reports/phase1/atec_skill_training

log_path=reports/phase1/atec_skill_training/wheel_leg_turn_shared_adapt_seed42_train40.log
status_path=reports/phase1/atec_skill_training/wheel_leg_turn_shared_adapt_seed42_train40.status
set +e
timeout --signal=TERM --kill-after=10s 600s \
  /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-WheelLegSkill-v0 \
  --headless \
  --num_envs 64 \
  --max_iterations 40 \
  --save_interval 10 \
  --seed 42 \
  --run_name wheel_teacher_turn_shared_adapt_40 \
  --wheel_teacher_actor_checkpoint "$teacher_checkpoint" \
  --protect_transferred_action_rows_only \
  --physical_action_dim 12 \
  --leg_action_std_override 0.05 \
  --wheel_action_std_override 0.20 2>&1 | tee "$log_path"
run_status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$run_status" > "$status_path"
printf 'ATEC_WHEEL_LEG_TURN_TRAIN status=%s log=%s\n' \
  "$run_status" "$log_path"
exit "$run_status"
