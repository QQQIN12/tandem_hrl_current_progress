#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalMixedCommandSkill-v0
RUN="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_canonical_mixed_command/2026-08-25_02-19-43_20260825_canonical_mixed_command_rows0to9_from_symmetry5_15_env2048_seed42"
MASTER=20260825_canonical_mixed_command_full15_checkpoint_screen_seed42
MASTER_PID="$ROOT/logs/eval/${MASTER}.pid"
MASTER_EXIT="$ROOT/logs/eval/${MASTER}.exit"
MASTER_JSON="$ROOT/reports/phase1/atec_skill_eval/${MASTER}.json"
mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
overall_rc=0
reports=()
for iteration in 0 5 10 14; do
  checkpoint="$RUN/model_${iteration}.pt"
  name="canonical_mixed_command_model${iteration}_full15_segments_seed42_env300_steps600"
  csv="$ROOT/reports/phase1/atec_skill_eval/${name}.csv"
  json="$ROOT/reports/phase1/atec_skill_eval/${name}.json"
  log="$ROOT/logs/eval/${name}.log"
  exit_file="$ROOT/logs/eval/${name}.exit"
  "$PY" scripts/evaluate_unified_traverse_segments.py \
    --task "$TASK" --checkpoint "$checkpoint" --envs_per_level 20 \
    --steps 600 --seed 42 --out_csv "$csv" --headless >"$log" 2>&1
  rc=$?
  if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$log"; then [ "$rc" -ne 0 ] || rc=96; fi
  printf '%s\n' "$rc" >"$exit_file"
  python3 - "$rc" "$TASK" "$checkpoint" "$csv" "$log" "$exit_file" "$MASTER_PID" "$json" "$iteration" <<'PY'
import json,sys
from pathlib import Path
rc,task,checkpoint,csv_path,log_path,exit_path,pid_path,out_path,iteration=sys.argv[1:]
summary=None
for line in Path(log_path).read_text(errors='replace').splitlines():
    if line.startswith('UNIFIED_TRAVERSE_SEGMENTS '): summary=json.loads(line[len('UNIFIED_TRAVERSE_SEGMENTS '):])
try: pid=int(Path(pid_path).read_text().strip())
except Exception: pid=None
p={'schema':'tandem.task_a.canonical_mixed_command_full15_segment_eval.v1','task':task,
 'checkpoint':checkpoint,'iteration':int(iteration),
 'scope':{'seed':42,'terrain_levels':list(range(15)),'envs_per_level':20,'total_envs':300,
          'steps':600,'command_vx_mps':0.4,'command_wz_radps':0.0,'domain_randomization':False,
          'fixed_lateral_m':0.0,'fixed_yaw_rad':0.0},
 'actor_observation_dim':246,'critic_observation_dim':243,'action_dim':16,'control_hz':50,
 'canonical_command_abi':True,'pid':pid,'log':log_path,'exit_file':exit_path,'csv':csv_path,
 'exit_code':int(rc),'summary':summary,
 'passed_execution':int(rc)==0 and summary is not None and Path(csv_path).is_file(),
 'interpretation_limit':'Predeclared zero-yaw fixed-reset retention gate; no perturbation or Skill claim.'}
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
p={'schema':'tandem.task_a.canonical_mixed_command_checkpoint_screen.v1','pid':pid,
 'exit_file':exit_path,'exit_code':int(rc),'reports':reports,
 'all_executed':int(rc)==0 and len(items)==4 and all(x.get('passed_execution') for x in items),
 'results':[{'iteration':x.get('iteration'),'checkpoint':x.get('checkpoint'),
             'summary':x.get('summary'),'passed_execution':x.get('passed_execution',False)} for x in items],
 'qualification_rule':'Only checkpoints passing all 11 unchanged behavior rows and all 11 wheel-safety rows may enter paired signed-command evaluation.',
 'interpretation_limit':'Fixed seed retention screen only; not a Skill acceptance claim.'}
Path(out_path).write_text(json.dumps(p,indent=2)+'\n')
PY
exit "$overall_rc"
