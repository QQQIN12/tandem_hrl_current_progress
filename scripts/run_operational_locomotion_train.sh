#!/usr/bin/env bash
set -u
project_root=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
cd "$project_root"
export PYTHONPATH="$project_root/source/quadruped_arm:${PYTHONPATH:-}"
mkdir -p reports/phase1/operational_locomotion

log_path=reports/phase1/operational_locomotion/train_leg_symmetry_gain4_resume99_seed42_150_env64.log
timeout 1800s /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-OperationalLocomotionSkill-v0 \
  --headless --num_envs 64 --max_iterations 150 --save_interval 10 --seed 42 \
  --resume_checkpoint logs/rsl_rl/tandem_operational_locomotion_skill/2026-08-19_21-36-23_operational_signed_diagonal_gain8_resume99_100_env64/model_99.pt \
  --resume_model_only --resume_iteration_override 0 \
  --run_name operational_leg_symmetry_gain4_resume99_150_env64 > "$log_path" 2>&1
status=$?
printf 'OPERATIONAL_LOCOMOTION_TRAIN status=%s\n' "$status" >> "$log_path"
printf 'OPERATIONAL_LOCOMOTION_TRAIN status=%s\n' "$status"
exit "$status"
