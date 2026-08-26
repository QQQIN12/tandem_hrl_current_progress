#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243HeightResidualSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_slope243/2026-08-25_zeroupdate_migration_from_legacy99/model_migrated0.pt"
NAME=20260825_slope_regular_heightresidual_from_migrated0_15_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"; EXIT="$ROOT/logs/train/${NAME}.exit"; PID_FILE="$ROOT/logs/train/${NAME}.pid"; REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$(dirname "$REPORT")"; cd "$ROOT" || exit 1; export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py --task "$TASK" --num_envs 2048 --max_iterations 15 --save_interval 5 --resume_checkpoint "$SOURCE" --resume_iteration_override 0 --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?; if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then [ "$rc" -ne 0 ] || rc=96; fi; printf '%s\n' "$rc" >"$EXIT"
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_slope_regular243_heightresidual" -mindepth 1 -maxdepth 1 -type d -name "*_${NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$PID_FILE" "$REPORT" "$run_dir" "$SOURCE" "$LOG" "$EXIT" <<'PY'
import json,sys
from pathlib import Path
rc,pid_file,report,run_dir,source,log,exit_file=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
checkpoints=[]
if run_dir:
 for i in (0,5,10,14):
  p=Path(run_dir)/f'model_{i}.pt'
  if p.is_file(): checkpoints.append(str(p))
d={'schema':'tandem.task_a.slope_regular_heightresidual_train.v1','task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243HeightResidualSkill-v0','source_checkpoint':source,'seed':42,'num_envs':2048,'max_iterations':15,'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,'checkpoints':checkpoints,'passed':int(rc)==0 and len(checkpoints)==4,'accepted':False,'interpretation_limit':'Training completion is not Skill acceptance.'}
Path(report).write_text(json.dumps(d,indent=2)+'\n')
PY
exit "$rc"
