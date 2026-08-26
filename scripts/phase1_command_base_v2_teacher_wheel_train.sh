#!/usr/bin/env bash
set -u
source /root/gpufree-data/tandem_hrl_workspace/project.env
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/scripts/rsl_rl:$PROJECT_ROOT"

# Algorithm-only teacher-student candidate.  The frozen BASE_V2 checkpoint is
# retained as the student initialization; MultiTeacherVecEnv supplies a
# privileged signed yaw-rate correction for the wheel residual, while the
# action executor projects the learned residual into a yaw-only subspace.
# No USD, contact, friction, actuator, damping, stiffness, effort, velocity,
# or wheel-geometry setting is changed by this run.
run_log="reports/phase1/command_base_v2_teacher_wheel_train.log"
mkdir -p reports/phase1

timeout 900s "$ISAAC_PY" scripts/rsl_rl/train.py \
  --task ZYB-PhysicalSafeCommandBaseV2TeacherWheelStudentLower-v0 \
  --num_envs 32 \
  --max_iterations 100 \
  --save_interval 25 \
  --seed 42 \
  --run_name command_base_v2_teacher_wheel_student_resume100 \
  --resume_checkpoint logs/rsl_rl/maniploco/2026-08-19_04-03-28_command_base_v2_resume100/model_99.pt \
  --resume_model_only \
  --resume_iteration_override 0 \
  --multi_teacher \
  --teacher_checkpoint logs/rsl_rl/maniploco/2026-08-18_09-08-24_wheel_only_signfix_gain8_damp6_teacher_model100/model_25.pt \
  --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit \
  --kit_args "--enable omni.replicator.core --/app/hangDetector/enabled=0" \
  > "$run_log" 2>&1

status=$?
printf 'command_base_v2_teacher_wheel_train_status=%s\n' "$status" >> "$run_log"
printf 'command_base_v2_teacher_wheel_train_status=%s\n' "$status"
exit "$status"
