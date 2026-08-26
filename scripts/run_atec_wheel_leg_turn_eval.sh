#!/usr/bin/env bash
set -uo pipefail

project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
scenario_name="${1:?scenario required}"
checkpoint_path="${2:?checkpoint required}"
checkpoint_label="${3:-model39}"
cd "$project_root"
source /root/gpufree-data/tandem_hrl_workspace/project.env
out_dir="reports/phase1/atec_skill_eval/wheel_leg_turn_train40/${checkpoint_label}"
mkdir -p "$out_dir"
log_path="$out_dir/${scenario_name}_seed42.log"
status_path="$out_dir/${scenario_name}_seed42.status"
set +e
timeout --signal=TERM --kill-after=10s 240s \
  /workspace/isaaclab/_isaac_sim/python.sh \
  scripts/phase1_atec_pure_leg_policy_eval.py \
  --task_id TANDEM-HRL-ATEC-WheelLegSkill-v0 \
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
printf 'ATEC_WHEEL_LEG_TURN_EVAL scenario=%s status=%s log=%s\n' \
  "$scenario_name" "$run_status" "$log_path"
exit "$run_status"
