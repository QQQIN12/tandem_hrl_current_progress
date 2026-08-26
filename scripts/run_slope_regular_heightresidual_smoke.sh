#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243HeightResidualSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_slope243/2026-08-25_zeroupdate_migration_from_legacy99/model_migrated0.pt"
NAME=20260825_slope_regular_heightresidual_from_migrated0_smoke1_retry2_env64_seed42
LOG="$ROOT/logs/train/${NAME}.log"; EXIT="$ROOT/logs/train/${NAME}.exit"; PID_FILE="$ROOT/logs/train/${NAME}.pid"; REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$(dirname "$REPORT")"; cd "$ROOT" || exit 1; export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py --task "$TASK" --num_envs 64 --max_iterations 1 --save_interval 1 --resume_checkpoint "$SOURCE" --resume_iteration_override 0 --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?; if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then [ "$rc" -ne 0 ] || rc=96; fi; printf '%s\n' "$rc" >"$EXIT"
checkpoint=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_slope_regular243_heightresidual" -type f -name 'model_0.pt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$PID_FILE" "$REPORT" "$checkpoint" "$SOURCE" "$LOG" "$EXIT" <<'PY'
import json,sys
from pathlib import Path
rc,pid_file,report,checkpoint,source,log,exit_file=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
d={'schema':'tandem.task_a.slope_regular_heightresidual_smoke.v1','task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243HeightResidualSkill-v0','source_checkpoint':source,'seed':42,'num_envs':64,'max_iterations':1,'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'checkpoint':checkpoint or None,'passed':int(rc)==0 and bool(checkpoint),'accepted':False,'interpretation_limit':'One-update optimizer and serialization smoke only.'}
Path(report).write_text(json.dumps(d,indent=2)+'\n')
PY
exit "$rc"
