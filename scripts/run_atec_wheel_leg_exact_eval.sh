#!/usr/bin/env bash
set -uo pipefail

project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
checkpoint_path="$project_root/logs/rsl_rl/tandem_atec_wheel_leg_skill/exact_wheel_teacher_to_16d/model_exact.pt"
scenario_name="${1:?scenario required}"
cd "$project_root"
source /root/gpufree-data/tandem_hrl_workspace/project.env
out_dir=reports/phase1/atec_skill_eval/wheel_leg_exact_transfer
mkdir -p "$out_dir"
log_path="$out_dir/${scenario_name}_seed42_retry.log"
status_path="$out_dir/${scenario_name}_seed42_retry.status"
set +e
timeout --signal=TERM --kill-after=10s 240s \
  /workspace/isaaclab/_isaac_sim/python.sh \
  scripts/phase1_atec_pure_leg_policy_eval.py \
  --task_id TANDEM-HRL-ATEC-WheelLegWarmupSkill-v0 \
  --checkpoint "$checkpoint_path" \
  --scenario "$scenario_name" \
  --num_envs 4 \
  --steps 180 \
  --seed 42 \
  --out_dir "$out_dir" \
  --headless 2>&1 | tee "$log_path"
run_status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$run_status" > "$status_path"
printf 'ATEC_WHEEL_LEG_EXACT_EVAL scenario=%s status=%s log=%s\n' \
  "$scenario_name" "$run_status" "$log_path"
exit "$run_status"
