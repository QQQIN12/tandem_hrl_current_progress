#!/usr/bin/env bash
set -uo pipefail

project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
cd "$project_root"
source /root/gpufree-data/tandem_hrl_workspace/project.env
mkdir -p reports/phase1/atec_skill_training

log_path=reports/phase1/atec_skill_training/pure_leg_seed42_train200.log
status_path=reports/phase1/atec_skill_training/pure_leg_seed42_train200.status
set +e
timeout 900s /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-PureLegSkill-v0 \
  --headless \
  --num_envs 64 \
  --max_iterations 200 \
  --save_interval 50 \
  --seed 42 \
  --run_name pure_leg_fixed_contract_200 2>&1 | tee "$log_path"
run_status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$run_status" > "$status_path"
printf 'ATEC_PURE_LEG_TRAIN_200 status=%s log=%s\n' \
  "$run_status" "$log_path"
exit "$run_status"
