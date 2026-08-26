#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress; PY=/workspace/isaaclab/_isaac_sim/python.sh; NAME=20260825_unified_slope243_live_contract
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_slope_bidirectional/2026-08-22_04-22-06_upright3_from_exact299_100_env2048/model_99.pt"; MIGRATED="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_slope243/2026-08-25_zeroupdate_migration_from_legacy99/model_migrated0.pt"; OUT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"; LOG="$ROOT/logs/eval/${NAME}.log"; EXIT="$ROOT/logs/eval/${NAME}.exit"
mkdir -p "$(dirname "$OUT")" "$(dirname "$LOG")"; cd "$ROOT" || exit 1; export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/validate_task_a_unified_slope243_live.py --source "$SOURCE" --checkpoint_out "$MIGRATED" --out "$OUT" --headless >"$LOG" 2>&1; rc=$?; if ! grep -q 'TASK_A_UNIFIED_SLOPE243_LIVE' "$LOG"; then [ "$rc" -ne 0 ] || rc=97; fi; printf '%s\n' "$rc" >"$EXIT"; exit "$rc"
