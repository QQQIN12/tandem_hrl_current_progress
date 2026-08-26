#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedHoldForwardBrakingSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_hold_lateral_recovery/2026-08-24_21-02-05_unified_hold_lateral_recovery_from_transition14_15_env2048_seed42/model_14.pt"
NAME=20260825_unified_hold_forward_braking_from_lateral14_smoke1_env64_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"
PID_FILE="$ROOT/logs/train/${NAME}.pid"
REPORT="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py \
  --task "$TASK" --num_envs 64 --max_iterations 1 --save_interval 1 \
  --resume_checkpoint "$SOURCE" --resume_iteration_override 0 \
  --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=96
fi
printf '%s\n' "$rc" >"$EXIT"
checkpoint=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_hold_forward_braking" \
  -type f -name 'model_0.pt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$checkpoint" "$SOURCE" <<'PY'
import json,sys
from pathlib import Path
rc,log,exit_file,pid_file,report,checkpoint,source=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
payload={
 "schema":"tandem.task_a.hold_forward_braking_smoke.v1",
 "task":"TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedHoldForwardBrakingSkill-v0",
 "source_checkpoint":source,"seed":42,"num_envs":64,"max_iterations":1,
 "actor_observation_dim":243,"critic_observation_dim":243,"action_dim":16,"control_hz":50,
 "initial_forward_velocity_range_m_s":[0.45,0.70],
 "asset_or_physics_changed":False,"scripted_fsm":False,
 "pid":pid,"log":log,"exit_file":exit_file,"exit_code":int(rc),
 "checkpoint":checkpoint or None,"passed":int(rc)==0 and bool(checkpoint),
 "policy_quality_evidence":False,
 "interpretation_limit":"A pass proves only registration, checkpoint resume, one PPO update and serialization."
}
Path(report).write_text(json.dumps(payload,indent=2)+"\n")
print(report)
PY
exit "$rc"
