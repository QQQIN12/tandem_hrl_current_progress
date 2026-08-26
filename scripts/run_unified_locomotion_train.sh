#!/usr/bin/env bash
set -u
repo=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
cd "$repo"
export PYTHONPATH="$repo/source/quadruped_arm:${PYTHONPATH:-}"
out=reports/phase1/unified_locomotion
mkdir -p "$out"
iterations="${UNIFIED_ITERATIONS:-250}"
envs="${UNIFIED_ENVS:-64}"
seed="${UNIFIED_SEED:-42}"
run_name="${UNIFIED_RUN_NAME:-unified_resume_yaw119_${iterations}_env${envs}}"
log="$out/train_${run_name}_seed${seed}.log"
checkpoint="${UNIFIED_CHECKPOINT:-logs/converted_checkpoints/yaw_model119_compact16.pt}"
timeout 2400s /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-UnifiedLocomotionSkill-v0 \
  --headless --num_envs "$envs" --max_iterations "$iterations" \
  --save_interval 25 --seed "$seed" \
  --resume_checkpoint "$checkpoint" \
  --resume_model_only --resume_iteration_override 0 \
  --run_name "$run_name" > "$log" 2>&1
status=$?
printf 'UNIFIED_LOCOMOTION_TRAIN status=%s\n' "$status" >> "$log"
printf 'UNIFIED_LOCOMOTION_TRAIN status=%s\n' "$status"
exit "$status"
