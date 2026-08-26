#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteMirrorLossSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246_symmetry/2026-08-25_01-06-43_20260825_route246_symmetry_rows0to9_from_forward14_15_env2048_seed42/model_5.pt"
NAME=20260825_route246_mirrorloss0p01_from_symmetry5_smoke1_env64_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"
PID_FILE="$ROOT/logs/train/${NAME}.pid"
REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_training"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py --task "$TASK" --num_envs 64 \
  --max_iterations 1 --save_interval 1 --resume_checkpoint "$SOURCE" \
  --resume_iteration_override 0 --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then [ "$rc" -ne 0 ] || rc=96; fi
printf '%s\n' "$rc" >"$EXIT"
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246_mirrorloss" \
  -mindepth 1 -maxdepth 1 -type d -name "*${NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
checkpoint="${run_dir:+$run_dir/model_0.pt}"
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$checkpoint" "$SOURCE" "$run_dir" <<'PY'
import json,re,sys
from pathlib import Path
rc,log,exit_file,pid_file,report,checkpoint,source,run_dir=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
text=Path(log).read_text(errors='replace')
values=[float(v) for v in re.findall(r'Mean symmetry loss:\s*([0-9.eE+-]+)',text)]
payload={'schema':'tandem.task_a.route246_mirrorloss_training_smoke.v1',
 'task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteMirrorLossSkill-v0',
 'source_checkpoint':source,'seed':42,'num_envs':64,'max_iterations':1,
 'symmetry':{'data_augmentation_factor':2,'use_mirror_loss':True,'mirror_loss_coeff':0.01},
 'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,
 'checkpoint':checkpoint if Path(checkpoint).is_file() else None,'logged_symmetry_losses':values,
 'passed':int(rc)==0 and bool(checkpoint) and Path(checkpoint).is_file() and bool(values),
 'policy_quality_evidence':False,
 'interpretation_limit':'One-update optimizer-path smoke only; no behavior or Skill claim.'}
Path(report).write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps(payload,indent=2))
PY
exit "$rc"
