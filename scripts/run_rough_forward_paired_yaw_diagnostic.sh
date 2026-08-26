#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseTaskASkill-v0
CHECKPOINT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface/2026-08-24_22-23-37_20260824_unified_forward_surface_rows0to9_corridor_from_cross14_15_env2048_seed42/model_14.pt"
MASTER=20260825_rough_forward_model14_paired_yaw_diagnostic
mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
overall_rc=0
reports=()
for spec in m0p08:-0.08 m0p04:-0.04 p0p04:0.04 p0p08:0.08; do
  label=${spec%%:*}; yaw=${spec#*:}
  name="rough_forward_model14_paired_yaw_${label}_rows2to5_seed42_steps600"
  csv="$ROOT/reports/phase1/atec_skill_eval/${name}.csv"
  json="$ROOT/reports/phase1/atec_skill_eval/${name}.json"
  log="$ROOT/logs/eval/${name}.log"
  exit_file="$ROOT/logs/eval/${name}.exit"
  "$PY" scripts/evaluate_unified_traverse_segments.py \
    --task "$TASK" --checkpoint "$CHECKPOINT" --levels 2,3,4,5 \
    --fixed_yaw "$yaw" --envs_per_level 1 --steps 600 --seed 42 \
    --out_csv "$csv" --headless >"$log" 2>&1
  rc=$?
  if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$log"; then
    [ "$rc" -ne 0 ] || rc=96
  fi
  printf '%s\n' "$rc" >"$exit_file"
  python3 - "$rc" "$yaw" "$csv" "$log" "$exit_file" "$ROOT/logs/eval/${MASTER}.pid" "$json" <<'PY'
import json,sys
from pathlib import Path
rc,yaw,csv_path,log_path,exit_path,pid_path,out_path=sys.argv[1:]
summary=None
for line in Path(log_path).read_text(errors='replace').splitlines():
    if line.startswith('UNIFIED_TRAVERSE_SEGMENTS '):
        summary=json.loads(line[len('UNIFIED_TRAVERSE_SEGMENTS '):])
try: pid=int(Path(pid_path).read_text().strip())
except Exception: pid=None
payload={'schema':'tandem.task_a.rough_forward_paired_yaw_diagnostic.v1',
 'fixed_initial_yaw_rad':float(yaw),'levels':[2,3,4,5],'envs_per_level':1,
 'steps':600,'seed':42,'checkpoint':summary.get('checkpoint') if summary else None,
 'pid':pid,'log':log_path,'exit_file':exit_path,'csv':csv_path,'exit_code':int(rc),
 'summary':summary,'passed_execution':int(rc)==0 and summary is not None and Path(csv_path).is_file(),
 'interpretation_limit':'Causal paired-reset diagnostic on a rejected checkpoint; not promotion or Skill acceptance evidence.'}
Path(out_path).write_text(json.dumps(payload,indent=2)+'\n')
PY
  reports+=("$json")
  if [ "$rc" -ne 0 ]; then overall_rc="$rc"; fi
done
printf '%s\n' "$overall_rc" >"$ROOT/logs/eval/${MASTER}.exit"
python3 - "$overall_rc" "$ROOT/logs/eval/${MASTER}.pid" "$ROOT/reports/phase1/atec_skill_eval/${MASTER}.json" "${reports[@]}" <<'PY'
import json,sys
from pathlib import Path
rc,pid_path,out_path,*reports=sys.argv[1:]
try: pid=int(Path(pid_path).read_text().strip())
except Exception: pid=None
items=[json.loads(Path(path).read_text()) for path in reports if Path(path).is_file()]
payload={'schema':'tandem.task_a.rough_forward_paired_yaw_diagnostic_master.v1',
 'pid':pid,'exit_code':int(rc),'all_executed':int(rc)==0 and len(items)==4 and all(x['passed_execution'] for x in items),
 'reports':reports,'results':items,
 'interpretation_limit':'Exact paired initial-yaw diagnostic only; it cannot qualify the rejected checkpoint.'}
Path(out_path).write_text(json.dumps(payload,indent=2)+'\n')
PY
exit "$overall_rc"
