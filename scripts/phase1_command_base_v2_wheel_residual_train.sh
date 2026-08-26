#!/usr/bin/env bash
set -u
source /root/gpufree-data/tandem_hrl_workspace/project.env
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/scripts/rsl_rl:$PROJECT_ROOT"

# Algorithm-only P1.3 repair candidate: preserve BASE_V2 signed leg pairs and
# unlock only the side-averaged wheel residual. Upper HRL, arm, USD, contact,
# friction, actuator limits, damping, and wheel geometry remain unchanged.
run_log="reports/phase1/command_base_v2_wheel_residual_train.log"
mkdir -p reports/phase1

timeout 900s "$ISAAC_PY" scripts/rsl_rl/train.py \
  --task ZYB-PhysicalSafeCommandBaseV2ProjectedJointAdaptLower-v0 \
  --num_envs 32 \
  --max_iterations 100 \
  --save_interval 25 \
  --seed 42 \
  --run_name command_base_v2_wheel_residual_resume100 \
  --resume_checkpoint logs/rsl_rl/maniploco/2026-08-19_04-03-28_command_base_v2_resume100/model_99.pt \
  --resume_model_only \
  --resume_iteration_override 0 \
  --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit \
  --kit_args "--enable omni.replicator.core --/app/hangDetector/enabled=0" \
  > "$run_log" 2>&1

status=$?
printf 'command_base_v2_wheel_residual_train_status=%s\n' "$status" >> "$run_log"
printf 'command_base_v2_wheel_residual_train_status=%s\n' "$status"
exit "$status"
