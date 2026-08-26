#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTurnRecurrentCompatibilitySkill-v0
NAME=20260824_unified_turn_recurrent_compatibility_smoke1_env64_seed42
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
  --run_name "$NAME" \
  --seed 42 \
  --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=96
fi
printf '%s\n' "$rc" >"$EXIT"

checkpoint=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_turn_recurrent_compatibility" \
  -type f -name 'model_0.pt' -printf '%T@ %p\n' 2>/dev/null \
  | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$checkpoint" <<'PY'
import json
import sys
from pathlib import Path

rc, log, exit_file, pid_file, report, checkpoint = sys.argv[1:]
pid = None
try:
    pid = int(Path(pid_file).read_text().strip())
except Exception:
    pass
payload = {
    "schema": "tandem.task_a.recurrent_compatibility_smoke.v1",
    "task": "TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTurnRecurrentCompatibilitySkill-v0",
    "scope": "registration_checkpoint_serialization_only_not_policy_acceptance",
    "seed": 42,
    "num_envs": 64,
    "max_iterations": 1,
    "actor_observation_dim": 243,
    "action_dim": 16,
    "policy_class": "ActorCriticRecurrent",
    "rnn_type": "lstm",
    "rnn_hidden_dim": 256,
    "rnn_num_layers": 1,
    "pid": pid,
    "log": log,
    "exit_file": exit_file,
    "exit_code": int(rc),
    "checkpoint": checkpoint or None,
    "passed": int(rc) == 0 and bool(checkpoint),
    "interpretation_limit": "A pass proves only recurrent runner compatibility and checkpoint creation; it is not locomotion, Skill Library, HRL, or route evidence."
}
Path(report).write_text(json.dumps(payload, indent=2) + "\n")
print(report)
PY
exit "$rc"
