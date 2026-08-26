#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteCanonicalCommandProbeSkill-v0
CHECKPOINT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246_symmetry/2026-08-25_01-06-43_20260825_route246_symmetry_rows0to9_from_forward14_15_env2048_seed42/model_5.pt"
MASTER=20260825_route246_source_symmetry5_canonicalabi_small_yaw_command_probe_seed42
MASTER_PID="$ROOT/logs/eval/${MASTER}.pid"
MASTER_EXIT="$ROOT/logs/eval/${MASTER}.exit"
MASTER_JSON="$ROOT/reports/phase1/atec_skill_eval/${MASTER}.json"
mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
overall_rc=0
reports=()
for token in m0p10 p0p10; do
  if [ "$token" = m0p10 ]; then wz=-0.10; else wz=0.10; fi
  name="route246_source_symmetry5_canonicalabi_command_wz_${token}_rows0to9and14_seed42_env110_steps300"
  csv="$ROOT/reports/phase1/atec_skill_eval/${name}.csv"
  json="$ROOT/reports/phase1/atec_skill_eval/${name}.json"
  log="$ROOT/logs/eval/${name}.log"
  exit_file="$ROOT/logs/eval/${name}.exit"
  "$PY" scripts/evaluate_unified_traverse_segments.py \
    --task "$TASK" --checkpoint "$CHECKPOINT" --levels 0,1,2,3,4,5,6,7,8,9,14 \
    --envs_per_level 10 --steps 300 --seed 42 --command_wz "$wz" \
    --out_csv "$csv" --headless >"$log" 2>&1
  rc=$?
  if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$log"; then
    [ "$rc" -ne 0 ] || rc=96
  fi
  printf '%s\n' "$rc" >"$exit_file"
  python3 - "$rc" "$TASK" "$CHECKPOINT" "$wz" "$csv" "$log" "$exit_file" "$MASTER_PID" "$json" <<'PY'
import json,sys
from pathlib import Path
rc,task,checkpoint,wz,csv_path,log_path,exit_path,pid_path,out_path=sys.argv[1:]
summary=None
for line in Path(log_path).read_text(errors='replace').splitlines():
    if line.startswith('UNIFIED_TRAVERSE_SEGMENTS '): summary=json.loads(line[len('UNIFIED_TRAVERSE_SEGMENTS '):])
try: pid=int(Path(pid_path).read_text().strip())
except Exception: pid=None
p={'schema':'tandem.task_a.route246_small_yaw_command_probe.v1','task':task,
 'checkpoint':checkpoint,'command':{'vx_mps':0.4,'wz_radps':float(wz)},
 'scope':{'seed':42,'terrain_levels':[0,1,2,3,4,5,6,7,8,9,14],
          'envs_per_level':10,'steps':300,'domain_randomization':False},
 'pid':pid,'log':log_path,'exit_file':exit_path,'csv':csv_path,'exit_code':int(rc),
 'summary':summary,'passed_execution':int(rc)==0 and summary is not None and Path(csv_path).is_file(),
 'interpretation_limit':'Frozen-policy command-interface diagnostic only; no adapter or Skill qualification.'}
Path(out_path).write_text(json.dumps(p,indent=2)+'\n')
PY
  reports+=("$json")
  if [ "$rc" -ne 0 ]; then overall_rc="$rc"; fi
done
printf '%s\n' "$overall_rc" >"$MASTER_EXIT"
python3 - "$overall_rc" "$MASTER_PID" "$MASTER_EXIT" "$MASTER_JSON" "${reports[@]}" <<'PY'
import json,sys
from pathlib import Path
rc,pid_path,exit_path,out_path,*reports=sys.argv[1:]
try: pid=int(Path(pid_path).read_text().strip())
except Exception: pid=None
items=[json.loads(Path(p).read_text()) if Path(p).is_file() else {'missing':p} for p in reports]
p={'schema':'tandem.task_a.route246_small_yaw_command_probe_pair.v1','pid':pid,
 'exit_file':exit_path,'exit_code':int(rc),'reports':reports,
 'all_executed':int(rc)==0 and len(items)==2 and all(x.get('passed_execution') for x in items),
 'interpretation_limit':'Paired small-command diagnostic only; results decide whether a new learned mixed-command curriculum is justified.'}
Path(out_path).write_text(json.dumps(p,indent=2)+'\n')
PY
exit "$overall_rc"
