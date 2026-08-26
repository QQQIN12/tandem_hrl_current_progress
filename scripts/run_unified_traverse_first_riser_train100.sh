#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseInvertedFirstRiserSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_taska/2026-08-24_11-18-36_unified_traverse_all15_from_rough99_actor243_lr1e4_200_env2048_seed42/model_125.pt"
NAME=unified_traverse_first_riser_1to4cm_from_model125_lr1e4_100_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"

mkdir -p "$ROOT/logs/train"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

"$PY" scripts/rsl_rl/train.py \
  --task "$TASK" \
  --num_envs 2048 \
  --max_iterations 100 \
  --save_interval 10 \
  --resume_checkpoint "$SOURCE" \
  --resume_iteration_override 0 \
  --run_name "$NAME" \
  --seed 42 \
  --headless >"$LOG" 2>&1
rc=$?
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
