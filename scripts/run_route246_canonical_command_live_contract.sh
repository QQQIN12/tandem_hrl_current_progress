#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
NAME=20260825_route246_canonical_command_live_contract_retry3
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"
OUT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_training"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/validate_task_a_route_canonical_command_live.py \
  --out "$OUT" --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=96
fi
if [ ! -s "$OUT" ] || ! grep -q 'TASK_A_ROUTE_CANONICAL_COMMAND_LIVE ' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=95
fi
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
