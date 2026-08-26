#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseDensePostLiftCrossTrackTailRiserSkill-v0
SOURCE_RUN=2026-08-24_17-53-12_unified_traverse_dense13_postliftstable_from_corr25_init0to6_fixedlr1e5_20_env2048_seed42
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/$SOURCE_RUN/model_19.pt"
NAME=unified_traverse_dense13_postliftcrosstrack_from_stable19_init0to6_fixedlr1e5_15_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"

if [ ! -s "$SOURCE" ]; then
  echo "Missing source checkpoint: $SOURCE" >&2
  exit 3
fi
if [ -e "$LOG" ] || [ -e "$EXIT" ]; then
  echo "Refusing to overwrite existing training artifacts for $NAME" >&2
  exit 4
fi
mkdir -p "$ROOT/logs/train"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py \
  --task "$TASK" --num_envs 2048 --max_iterations 15 --save_interval 5 \
  --resume_checkpoint "$SOURCE" --resume_iteration_override 0 \
  --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
