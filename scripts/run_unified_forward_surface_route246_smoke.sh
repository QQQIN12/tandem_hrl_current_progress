#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteSkill-v0
SOURCE="$ROOT/logs/checkpoint_adapters/unified_forward_surface_route246_from_cross14.pt"
NAME=20260824_unified_forward_surface_route246_from_cross14_smoke1_env64_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"
PID_FILE="$ROOT/logs/train/${NAME}.pid"
REPORT="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"

mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

"$PY" scripts/rsl_rl/train.py \
  --task "$TASK" \
  --num_envs 64 \
  --max_iterations 1 \
  --save_interval 1 \
  --resume_checkpoint "$SOURCE" \
  --resume_iteration_override 0 \
  --run_name "$NAME" \
  --seed 42 \
  --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=96
fi
printf '%s\n' "$rc" >"$EXIT"
checkpoint=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246" \
  -type f -name 'model_0.pt' -printf '%T@ %p\n' 2>/dev/null \
  | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$checkpoint" "$SOURCE" <<'PY'
import json,sys
from pathlib import Path
rc,log,exit_file,pid_file,report,checkpoint,source=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
payload={
 "schema":"tandem.task_a.forward_surface_route246_smoke.v1",
 "task":"TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteSkill-v0",
 "scope":"registration_full_checkpoint_resume_one_ppo_update_and_checkpoint_serialization_only",
 "source_checkpoint":source,"seed":42,"num_envs":64,"max_iterations":1,
 "actor_observation_dim":246,"critic_observation_dim":243,"action_dim":16,
 "control_hz":50,"terrain_rows":list(range(10)),
 "route_state_fields":["normalized_local_lateral_offset","sin_route_yaw_error","cos_route_yaw_error_minus_one"],
 "terrain_label_observation":False,"scripted_control":False,"domain_randomization":False,
 "pid":pid,"log":log,"exit_file":exit_file,"exit_code":int(rc),
 "checkpoint":checkpoint or None,"passed":int(rc)==0 and bool(checkpoint),
 "policy_quality_evidence":False,
 "interpretation_limit":"A pass is contract compatibility only; it does not establish improved corridor behavior or Skill acceptance."
}
Path(report).write_text(json.dumps(payload,indent=2)+"\n")
print(report)
PY
exit "$rc"
