#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedHoldLateralRecoverySkill-v0
FORWARD="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/2026-08-24_18-11-54_unified_traverse_dense13_postliftcrosstrack_from_stable19_init0to6_fixedlr1e5_15_env2048_seed42/model_14.pt"
RUN="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_hold_forward_braking/2026-08-25_00-20-01_20260825_unified_hold_forward_braking_vx0p45to0p70_from_lateral14_15_env2048_seed42"
MASTER=20260825_unified_forward_to_hold_braking_checkpoint_screen_seed42
MASTER_PID="$ROOT/logs/eval/${MASTER}.pid"
MASTER_EXIT="$ROOT/logs/eval/${MASTER}.exit"
MASTER_JSON="$ROOT/reports/phase1/atec_skill_eval/${MASTER}.json"
mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
overall_rc=0
result_paths=()
for iteration in 0 5 10 14; do
  hold="$RUN/model_${iteration}.pt"
  name="unified_forward_to_hold_braking_model${iteration}_seed42_env32_steps150_150"
  csv="$ROOT/reports/phase1/atec_skill_eval/${name}.csv"
  results="$ROOT/reports/phase1/atec_skill_eval/${name}.results.json"
  log="$ROOT/logs/eval/${name}.log"
  exit_file="$ROOT/logs/eval/${name}.exit"
  "$PY" scripts/evaluate_unified_forward_to_hold.py \
    --task "$TASK" --forward_checkpoint "$FORWARD" --hold_checkpoint "$hold" \
    --num_envs 32 --forward_steps 150 --hold_steps 150 --seed 42 \
    --out_csv "$csv" --out_json "$results" --headless >"$log" 2>&1
  rc=$?
  if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$log"; then
    [ "$rc" -ne 0 ] || rc=96
  fi
  printf '%s\n' "$rc" >"$exit_file"
  result_paths+=("$results")
  if [ "$rc" -ne 0 ]; then overall_rc="$rc"; fi
done
printf '%s\n' "$overall_rc" >"$MASTER_EXIT"
python3 - "$overall_rc" "$MASTER_PID" "$MASTER_EXIT" "$MASTER_JSON" "${result_paths[@]}" <<'PY'
import json,sys
from pathlib import Path
rc,pid_path,exit_path,out_path,*paths=sys.argv[1:]
try: pid=int(Path(pid_path).read_text().strip())
except Exception: pid=None
items=[]
for path in paths:
    p=Path(path)
    items.append(json.loads(p.read_text()) if p.is_file() else {"missing":path})
payload={
 "schema":"tandem.task_a.forward_to_hold_braking_checkpoint_screen.v1",
 "pid":pid,"exit_file":exit_path,"exit_code":int(rc),"result_paths":paths,
 "all_executed":int(rc)==0 and len(items)==4 and all("results" in x for x in items),
 "results":[{
   "hold_checkpoint":x.get("hold_checkpoint"),"scope":x.get("scope"),
   "gates":x.get("gates"),"results":x.get("results"),"csv":x.get("rows_csv")
 } for x in items],
 "accepted":False,
 "interpretation_limit":"Checkpoint selection requires all 32 environments to pass the unchanged fixed-seed gate before any multi-seed promotion."
}
Path(out_path).write_text(json.dumps(payload,indent=2)+"\n")
PY
exit "$overall_rc"
