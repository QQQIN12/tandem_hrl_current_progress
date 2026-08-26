#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseDenseAnchoredTailRiserSkill-v0
SOURCE_RUN=2026-08-24_15-33-46_unified_traverse_dense13_safe_from_streak59_init0to4_fixedlr1e5_60_env2048_seed42
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/$SOURCE_RUN/model_45.pt"
NAME=unified_traverse_dense13_anchoredtail_from_safe45_init0to6_kl2p5_fixedlr1e5_40_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"

mkdir -p "$ROOT/logs/train"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py \
  --task "$TASK" --num_envs 2048 --max_iterations 40 --save_interval 5 \
  --resume_checkpoint "$SOURCE" --resume_iteration_override 0 \
  --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
