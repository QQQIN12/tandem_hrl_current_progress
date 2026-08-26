#!/usr/bin/env bash
set -uo pipefail

project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
cd "$project_root"
source /root/gpufree-data/tandem_hrl_workspace/project.env
mkdir -p reports/phase1/atec_skill_smoke

task_name="${1:-pure_leg}"
log_path="reports/phase1/atec_skill_smoke/${task_name}_seed42.log"
set +e
timeout 180s /workspace/isaaclab/_isaac_sim/python.sh \
  scripts/phase1_atec_skill_contract_smoke.py \
  --task "$task_name" \
  --num_envs 2 \
  --num_steps 20 \
  --headless 2>&1 | tee "$log_path"
run_status=${PIPESTATUS[0]}
set -e
printf 'ATEC_SKILL_SMOKE_WRAPPER task=%s status=%s log=%s\n' \
  "$task_name" "$run_status" "$log_path"
exit "$run_status"
