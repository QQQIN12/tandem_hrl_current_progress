#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalAnchoredCommandSkill-v0
CHECKPOINT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_canonical_anchored_command/2026-08-25_02-38-56_20260825_canonical_anchored_command_rows0to9_from_symmetry5_10_env2048_seed42/model_0.pt"
NAME=20260825_canonical_anchored_model0_levels3_7_9_wheel_action_diagnostic_seed42
CSV="$ROOT/reports/phase1/atec_skill_eval/${NAME}.csv"
JSON="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"
PID_FILE="$ROOT/logs/eval/${NAME}.pid"
mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/diagnose_unified_traverse_wheel_actions.py --task "$TASK" \
  --checkpoint "$CHECKPOINT" --levels 3,7,9 --envs_per_level 20 --steps 600 \
  --seed 42 --out_csv "$CSV" --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then [ "$rc" -ne 0 ] || rc=96; fi
printf '%s\n' "$rc" >"$EXIT"
python3 - "$rc" "$CHECKPOINT" "$CSV" "$LOG" "$EXIT" "$PID_FILE" "$JSON" <<'PY'
import csv,json,sys
from pathlib import Path
rc,checkpoint,csv_path,log_path,exit_path,pid_path,out_path=sys.argv[1:]
summary=None
for line in Path(log_path).read_text(errors='replace').splitlines():
    if line.startswith('UNIFIED_TRAVERSE_SEGMENTS '): summary=json.loads(line[len('UNIFIED_TRAVERSE_SEGMENTS '):])
rows=[]
if Path(csv_path).is_file():
    rows=list(csv.DictReader(open(csv_path,newline='')))
fields=('wheel_p99_radps','wheel_peak_radps','wheel_raw_action_p99','wheel_raw_action_peak',
        'wheel_processed_command_p99_radps','wheel_processed_command_peak_radps',
        'wheel_applied_torque_p99_nm','wheel_applied_torque_peak_nm')
per_level={}
for level in (3,7,9):
    selected=[r for r in rows if int(r['terrain_level'])==level]
    per_level[str(level)]={f:max(float(r[f]) for r in selected) for f in fields} if selected else None
try: pid=int(Path(pid_path).read_text().strip())
except Exception: pid=None
p={'schema':'tandem.task_a.wheel_action_diagnostic.v1','checkpoint':checkpoint,
 'scope':{'seed':42,'levels':[3,7,9],'envs_per_level':20,'steps':600,'command_vx_mps':0.4,'command_wz_radps':0.0},
 'pid':pid,'log':log_path,'exit_file':exit_path,'exit_code':int(rc),'csv':csv_path,
 'summary':summary,'per_level_maxima':per_level,
 'passed_execution':int(rc)==0 and summary is not None and len(rows)==60,
 'interpretation_limit':'Mechanism diagnostic only; it does not qualify a checkpoint or Skill.'}
Path(out_path).write_text(json.dumps(p,indent=2)+'\n')
PY
exit "$rc"
