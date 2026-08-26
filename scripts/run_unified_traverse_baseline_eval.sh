#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
NAME=unified_traverse_rough99_actor243_init_segments_seed42_steps600_env60
CHECKPOINT="$ROOT/reports/phase1/atec_skill_training/unified_traverse_rough99_actor243_init.pt"
CSV="$ROOT/reports/phase1/atec_skill_training/${NAME}.csv"
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"

mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_training"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

"$PY" scripts/evaluate_unified_traverse_segments.py \
  --checkpoint "$CHECKPOINT" \
  --envs_per_level 4 \
  --steps 600 \
  --seed 42 \
  --out_csv "$CSV" \
  --headless >"$LOG" 2>&1
rc=$?
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
