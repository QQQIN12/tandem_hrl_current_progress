#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteSkill-v0
CHECKPOINT="$ROOT/logs/checkpoint_adapters/unified_forward_surface_route246_from_cross14.pt"
NAME=unified_forward_surface_route246_adapter_full15_seed42_env300_steps600
CSV="$ROOT/reports/phase1/atec_skill_eval/${NAME}.csv"
JSON="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"
PID_FILE="$ROOT/logs/eval/${NAME}.pid"

mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

"$PY" scripts/evaluate_unified_traverse_segments.py \
  --task "$TASK" --checkpoint "$CHECKPOINT" \
  --envs_per_level 20 --steps 600 --seed 42 \
  --out_csv "$CSV" --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=96
fi
printf '%s\n' "$rc" >"$EXIT"
python3 - "$rc" "$TASK" "$CHECKPOINT" "$CSV" "$LOG" "$EXIT" "$PID_FILE" "$JSON" <<'PY'
import json,sys
from pathlib import Path
rc,task,checkpoint,csv_path,log_path,exit_path,pid_path,out_path=sys.argv[1:]
summary=None
prefix="UNIFIED_TRAVERSE_SEGMENTS "
for line in Path(log_path).read_text(errors="replace").splitlines():
    if line.startswith(prefix): summary=json.loads(line[len(prefix):])
try: pid=int(Path(pid_path).read_text().strip())
except Exception: pid=None
payload={
 "schema":"tandem.task_a.forward_surface_route246_adapter_full15_eval.v1",
 "task":task,"checkpoint":checkpoint,
 "scope":{"seed":42,"terrain_levels":list(range(15)),"envs_per_level":20,
          "total_envs":300,"steps":600,"command_vx_mps":0.4,"domain_randomization":False},
 "actor_observation_dim":246,"critic_observation_dim":243,"action_dim":16,"control_hz":50,
 "new_route_columns_have_zero_actor_weights":True,
 "pid":pid,"log":log_path,"exit_file":exit_path,"csv":csv_path,
 "exit_code":int(rc),"summary":summary,
 "passed_execution":int(rc)==0 and summary is not None and Path(csv_path).is_file(),
 "policy_quality_evidence":False,
 "interpretation_limit":"This screen checks adapter and environment behavioral regression before route-state learning; it is not candidate improvement or Skill acceptance evidence."
}
Path(out_path).write_text(json.dumps(payload,indent=2)+"\n")
print(out_path)
PY
exit "$rc"
