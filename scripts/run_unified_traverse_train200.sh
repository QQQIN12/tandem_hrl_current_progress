#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseTaskASkill-v0
SOURCE="$ROOT/reports/phase1/atec_skill_training/unified_traverse_rough99_actor243_init.pt"
NAME=unified_traverse_all15_from_rough99_actor243_lr1e4_200_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"

mkdir -p "$ROOT/logs/train"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

"$PY" scripts/rsl_rl/train.py \
  --task "$TASK" \
  --num_envs 2048 \
  --max_iterations 200 \
  --save_interval 25 \
  --resume_checkpoint "$SOURCE" \
  --resume_iteration_override 0 \
  --run_name "$NAME" \
  --seed 42 \
  --headless >"$LOG" 2>&1
rc=$?
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
