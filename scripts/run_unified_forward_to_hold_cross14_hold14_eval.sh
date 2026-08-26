#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedHoldLateralRecoverySkill-v0
FORWARD="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/2026-08-24_18-11-54_unified_traverse_dense13_postliftcrosstrack_from_stable19_init0to6_fixedlr1e5_15_env2048_seed42/model_14.pt"
HOLD="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_hold_lateral_recovery/2026-08-24_21-02-05_unified_hold_lateral_recovery_from_transition14_15_env2048_seed42/model_14.pt"
NAME=unified_forward_to_hold_cross14_hold14_seed42_env32_steps150_150
CSV="$ROOT/reports/phase1/atec_skill_eval/${NAME}.csv"
RESULTS="$ROOT/reports/phase1/atec_skill_eval/${NAME}.results.json"
REPORT="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"
PID_FILE="$ROOT/logs/eval/${NAME}.pid"

mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

"$PY" scripts/evaluate_unified_forward_to_hold.py \
  --task "$TASK" --forward_checkpoint "$FORWARD" --hold_checkpoint "$HOLD" \
  --num_envs 32 --forward_steps 150 --hold_steps 150 --seed 42 \
  --out_csv "$CSV" --out_json "$RESULTS" --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=96
fi
printf '%s\n' "$rc" >"$EXIT"
python3 - "$rc" "$PID_FILE" "$LOG" "$EXIT" "$CSV" "$RESULTS" "$REPORT" <<'PY'
import json,sys
from pathlib import Path
rc,pid_file,log,exit_file,csv_path,results_path,report=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
results=None
try: results=json.loads(Path(results_path).read_text())
except Exception: pass
payload={
 "schema":"tandem.task_a.unified_forward_to_hold_run.v1",
 "pid":pid,"log":log,"exit_file":exit_file,"exit_code":int(rc),
 "csv":csv_path,"results_json":results_path,"results":results,
 "passed_execution":int(rc)==0 and results is not None and Path(csv_path).is_file(),
 "accepted":False,
 "interpretation_limit":"This wrapper records one fixed-seed nominal learned-policy transition evaluation; quality requires the embedded gates and later robustness evidence."
}
Path(report).write_text(json.dumps(payload,indent=2)+"\n")
print(report)
PY
exit "$rc"
