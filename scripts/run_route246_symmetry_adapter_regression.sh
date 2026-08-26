#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteSymmetrySkill-v0
CHECKPOINT="$ROOT/logs/checkpoint_adapters/unified_forward_surface_route246_symmetry_from_forward14.pt"
NAME=20260825_route246_symmetry_adapter_from_forward14_full15_seed42
CSV="$ROOT/reports/phase1/atec_skill_eval/${NAME}.csv"
SOURCE_CSV="$ROOT/reports/phase1/atec_skill_eval/unified_forward_surface_model14_full15_segments_seed42_env300_steps600.csv"
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"
REPORT="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/evaluate_unified_traverse_segments.py \
  --task "$TASK" --checkpoint "$CHECKPOINT" \
  --envs_per_level 20 --steps 600 --seed 42 --out_csv "$CSV" --headless \
  >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=96
fi
python3 - "$rc" "$TASK" "$CHECKPOINT" "$CSV" "$SOURCE_CSV" "$LOG" "$REPORT" <<'PY'
import csv,json,sys
from pathlib import Path
rc,task,checkpoint,csv_path,source_csv,log_path,report=sys.argv[1:]
prefix='UNIFIED_TRAVERSE_SEGMENTS '
summary=None
for line in Path(log_path).read_text(errors='replace').splitlines():
    if line.startswith(prefix): summary=json.loads(line[len(prefix):])
comparison=None
if Path(csv_path).is_file() and Path(source_csv).is_file():
    with open(csv_path,newline='') as f: new=list(csv.DictReader(f))
    with open(source_csv,newline='') as f: old=list(csv.DictReader(f))
    common=[key for key in old[0] if key in new[0]] if old and new else []
    diffs=[]
    for index,(a,b) in enumerate(zip(old,new)):
        changed={key:[a[key],b[key]] for key in common if a[key]!=b[key]}
        if changed: diffs.append({'row':index,'changed':changed})
    comparison={'source_rows':len(old),'adapter_rows':len(new),'common_fields':common,
                'differing_rows':len(diffs),'first_differences':diffs[:5],
                'exact_on_common_fields':len(old)==len(new) and not diffs}
payload={'schema':'tandem.task_a.route246_symmetry_adapter_behavior_regression.v1',
 'task':task,'checkpoint':checkpoint,'source_csv':source_csv,'adapter_csv':csv_path,
 'log':log_path,'exit_code':int(rc),'summary':summary,'comparison':comparison,
 'passed':int(rc)==0 and summary is not None and comparison is not None and comparison['exact_on_common_fields'],
 'interpretation_limit':'Deterministic zero-column adapter regression only; not policy-quality or Skill acceptance.'}
Path(report).write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps(payload,indent=2))
PY
rc2=$?
[ "$rc" -ne 0 ] || rc=$rc2
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
