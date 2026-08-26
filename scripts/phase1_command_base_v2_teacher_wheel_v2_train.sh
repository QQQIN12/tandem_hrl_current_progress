#!/usr/bin/env bash
set -u
source /root/gpufree-data/tandem_hrl_workspace/project.env
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/scripts/rsl_rl:$PROJECT_ROOT"

run_log="reports/phase1/command_base_v2_teacher_wheel_v2_train.log"
mkdir -p reports/phase1

timeout 1200s "$ISAAC_PY" scripts/rsl_rl/train.py \
  --task ZYB-PhysicalSafeCommandBaseV2TeacherWheelStudentV2Lower-v0 \
  --num_envs 64 \
  --max_iterations 160 \
  --save_interval 20 \
  --seed 42 \
  --run_name command_base_v2_teacher_wheel_v2_resume160 \
  --resume_checkpoint logs/rsl_rl/maniploco/2026-08-19_06-13-41_command_base_v2_teacher_wheel_student_resume100/model_99.pt \
  --resume_model_only \
  --resume_iteration_override 0 \
  --multi_teacher \
  --teacher_checkpoint logs/rsl_rl/maniploco/2026-08-18_09-08-24_wheel_only_signfix_gain8_damp6_teacher_model100/model_25.pt \
  --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit \
  --kit_args "--enable omni.replicator.core --/app/hangDetector/enabled=0" \
  > "$run_log" 2>&1

status=$?
printf 'command_base_v2_teacher_wheel_v2_train_status=%s\n' "$status" >> "$run_log"
printf 'command_base_v2_teacher_wheel_v2_train_status=%s\n' "$status"
exit "$status"
