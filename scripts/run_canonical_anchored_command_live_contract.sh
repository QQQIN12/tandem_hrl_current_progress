#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
OUT="$ROOT/reports/phase1/atec_skill_training/20260825_canonical_anchored_command_live_contract.json"
LOG="$ROOT/logs/eval/20260825_canonical_anchored_command_live_contract.log"
EXIT="$ROOT/logs/eval/20260825_canonical_anchored_command_live_contract.exit"
mkdir -p "$(dirname "$OUT")" "$(dirname "$LOG")"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/validate_task_a_canonical_anchored_command_live.py --out "$OUT" --headless >"$LOG" 2>&1
rc=$?
if ! grep -q 'TASK_A_CANONICAL_ANCHORED_COMMAND_LIVE' "$LOG"; then [ "$rc" -ne 0 ] || rc=97; fi
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
