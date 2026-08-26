#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress; PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceWheelOutputOnlyDenseSafeSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_canonical_anchored_command/2026-08-25_02-38-56_20260825_canonical_anchored_command_rows0to9_from_symmetry5_10_env2048_seed42/model_0.pt"
NAME=20260825_wheeloutputonly_densesafe_from_anchored0_smoke1_env64_seed42; LOG="$ROOT/logs/train/${NAME}.log"; EXIT="$ROOT/logs/train/${NAME}.exit"; PID_FILE="$ROOT/logs/train/${NAME}.pid"; REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_training"; cd "$ROOT" || exit 1; export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py --task "$TASK" --num_envs 64 --max_iterations 1 --save_interval 1 --resume_checkpoint "$SOURCE" --resume_iteration_override 0 --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?; if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then [ "$rc" -ne 0 ] || rc=96; fi
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_wheeloutputonly_densesafe" -mindepth 1 -maxdepth 1 -type d -name "*${NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-); checkpoint="${run_dir:+$run_dir/model_0.pt}"
AUDIT="$ROOT/reports/phase1/atec_skill_training/${NAME}_parameter_audit.json"
if [ "$rc" -eq 0 ] && [ -f "$checkpoint" ]; then "$PY" scripts/audit_wheeloutputonly_checkpoint.py --source "$SOURCE" --candidate "$checkpoint" --out "$AUDIT" >>"$LOG" 2>&1 || rc=$?; fi
printf '%s\n' "$rc" >"$EXIT"
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$run_dir" "$checkpoint" "$SOURCE" "$AUDIT" <<'PY'
import json,re,sys
from pathlib import Path
rc,log,exit_file,pid_file,report,run_dir,checkpoint,source,audit=sys.argv[1:]; text=Path(log).read_text(errors='replace')
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
reward=[float(v) for v in re.findall(r'Episode_Reward/wheel_coordinate_dense:\s*([-+0-9.eE]+)',text)]
ad=json.loads(Path(audit).read_text()) if Path(audit).is_file() else None
p={'schema':'tandem.task_a.wheeloutputonly_densesafe_smoke.v1','task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceWheelOutputOnlyDenseSafeSkill-v0','source_checkpoint':source,
 'seed':42,'num_envs':64,'max_iterations':1,'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,'checkpoint':checkpoint if checkpoint and Path(checkpoint).is_file() else None,
 'wheel_coordinate_dense_rewards':reward,'restriction_marker':'actor optimization restricted to final action rows (12, 13, 14, 15)' in text,'parameter_audit':audit,'parameter_audit_passed':bool(ad and ad.get('passed')),
 'passed':int(rc)==0 and bool(reward) and bool(ad and ad.get('passed')) and 'actor optimization restricted to final action rows (12, 13, 14, 15)' in text,
 'policy_quality_evidence':False,'interpretation_limit':'One-update optimizer and exact parameter-scope smoke only; no behavior or Skill claim.'}
Path(report).write_text(json.dumps(p,indent=2)+'\n')
PY
exit "$rc"
