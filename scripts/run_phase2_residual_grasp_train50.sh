#!/usr/bin/env bash
set -uo pipefail

project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
cd "$project_root"
source /root/gpufree-data/tandem_hrl_workspace/project.env
mkdir -p reports/phase2/residual_grasp_ppo_train50
log_path=reports/phase2/residual_grasp_ppo_train50/seed52.log
status_path=reports/phase2/residual_grasp_ppo_train50/seed52.status
set +e
timeout --signal=TERM --kill-after=10s 900s \
  /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ResidualStationaryGraspSkill-v0 \
  --headless \
  --num_envs 64 \
  --max_iterations 50 \
  --save_interval 25 \
  --seed 52 \
  --run_name zero_anchor_residual_50 \
  --zero_actor_output 2>&1 | tee "$log_path"
run_status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$run_status" > "$status_path"
printf 'PHASE2_RESIDUAL_GRASP_TRAIN status=%s log=%s\n' \
  "$run_status" "$log_path"
exit "$run_status"
