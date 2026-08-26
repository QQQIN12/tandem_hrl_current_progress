#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
NAME=20260825_unified_slope243_migrated0_wheel_action_diagnostic_seed42
CHECKPOINT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_slope243/2026-08-25_zeroupdate_migration_from_legacy99/model_migrated0.pt"
JSON="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
CSV="$ROOT/reports/phase1/atec_skill_eval/${NAME}.csv"
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"
mkdir -p "$(dirname "$JSON")" "$(dirname "$LOG")"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/diagnose_unified_slope243_wheel_actions.py \
  --checkpoint "$CHECKPOINT" \
  --envs_per_column 1 \
  --steps 600 \
  --seed 42 \
  --out_json "$JSON" \
  --out_csv "$CSV" \
  --headless >"$LOG" 2>&1
rc=$?
if ! grep -q 'UNIFIED_SLOPE243_WHEEL_ACTIONS' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=97
fi
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
