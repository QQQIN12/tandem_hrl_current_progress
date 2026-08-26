#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
RUN="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_slope_regular243/2026-08-25_03-57-41_20260825_unified_slope_regular243_recovery_from_legacy99_15_env2048_seed42"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
overall=0
for model in 0 5 10 14; do
  NAME="20260825_unified_slope_regular243_recovery_model${model}_fixed_seed5"
  JSON="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
  CSV="$ROOT/reports/phase1/atec_skill_eval/${NAME}.csv"
  LOG="$ROOT/logs/eval/${NAME}.log"
  EXIT="$ROOT/logs/eval/${NAME}.exit"
  mkdir -p "$(dirname "$JSON")" "$(dirname "$LOG")"
  "$PY" scripts/evaluate_unified_slope243_columns.py \
    --checkpoint "$RUN/model_${model}.pt" \
    --family slope_regular \
    --terrain_seed 5 \
    --seed 42 \
    --envs_per_column 1 \
    --steps 600 \
    --out_json "$JSON" \
    --out_csv "$CSV" \
    --headless >"$LOG" 2>&1
  rc=$?
  if ! grep -q 'UNIFIED_SLOPE243_COLUMNS' "$LOG"; then
    [ "$rc" -ne 0 ] || rc=97
  fi
  printf '%s\n' "$rc" >"$EXIT"
  [ "$rc" -eq 0 ] || overall="$rc"
done
printf '%s\n' "$overall" >"$ROOT/logs/eval/20260825_unified_slope_regular243_train15_fixed_screen.exit"
exit "$overall"
