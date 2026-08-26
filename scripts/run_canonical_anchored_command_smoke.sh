#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalAnchoredCommandSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246_symmetry/2026-08-25_01-06-43_20260825_route246_symmetry_rows0to9_from_forward14_15_env2048_seed42/model_5.pt"
NAME=20260825_canonical_anchored_command_from_symmetry5_smoke1_env64_seed42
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
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_canonical_anchored_command" \
  -mindepth 1 -maxdepth 1 -type d -name "*${NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$run_dir" "$SOURCE" <<'PY'
import json,re,sys
from pathlib import Path
rc,log,exit_file,pid_file,report,run_dir,source=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
text=Path(log).read_text(errors='replace')
anchor=[float(v) for v in re.findall(r'Loss/anchor_kl:\s*([-+0-9.eE]+)',text)]
if not anchor:
    anchor=[float(v) for v in re.findall(r'anchor_kl:\s*([-+0-9.eE]+)',text)]
checkpoint=str(Path(run_dir)/'model_0.pt') if run_dir else None
p={'schema':'tandem.task_a.canonical_anchored_command_smoke.v1','task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalAnchoredCommandSkill-v0',
 'source_checkpoint':source,'seed':42,'num_envs':64,'max_iterations':1,'pid':pid,
 'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,
 'checkpoint':checkpoint if checkpoint and Path(checkpoint).is_file() else None,
 'anchor_kl_values':anchor,'anchor_initialized_marker':'froze the loaded policy as anchor' in text,
 'passed':int(rc)==0 and bool(checkpoint) and Path(checkpoint).is_file() and bool(anchor) and all(v >= 0 for v in anchor) and 'froze the loaded policy as anchor' in text,
 'policy_quality_evidence':False,'interpretation_limit':'One-update optimizer and frozen-anchor smoke only; no behavior or Skill claim.'}
Path(report).write_text(json.dumps(p,indent=2)+'\n')
PY
exit "$rc"
