#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/2026-08-24_18-11-54_unified_traverse_dense13_postliftcrosstrack_from_stable19_init0to6_fixedlr1e5_15_env2048_seed42/model_14.pt"
NAME=20260824_unified_forward_surface_rows0to9_corridor_from_cross14_15_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"
PID_FILE="$ROOT/logs/train/${NAME}.pid"
REPORT="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"

mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_eval"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

"$PY" scripts/rsl_rl/train.py \
  --task "$TASK" \
  --num_envs 2048 \
  --max_iterations 15 \
  --save_interval 5 \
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
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface" \
  -mindepth 1 -maxdepth 1 -type d -name "*${NAME}" -printf '%T@ %p\n' 2>/dev/null \
  | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$run_dir" "$SOURCE" <<'PY'
import json,sys
from pathlib import Path
rc,log,exit_file,pid_file,report,run_dir,source=sys.argv[1:]
pid=None
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pass
checkpoints=[]
if run_dir:
    for i in (0,5,10,14):
        p=Path(run_dir)/f"model_{i}.pt"
        if p.is_file(): checkpoints.append(str(p))
payload={
 "schema":"tandem.task_a.forward_surface_training_run.v1",
 "task":"TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceSkill-v0",
 "source_checkpoint":source,"seed":42,"num_envs":2048,"max_iterations":15,
 "save_interval":5,"terrain_rows":list(range(10)),"domain_randomization":False,
 "corridor_half_width_m":0.5,"corridor_reward_weight":-10.0,
 "yaw_tracking_weight":1.5,"asset_or_physics_changed":False,
 "terrain_label_observation":False,"scripted_fsm":False,
 "pid":pid,"log":log,"exit_file":exit_file,"exit_code":int(rc),
 "run_dir":run_dir or None,"checkpoints":checkpoints,
 "completed":int(rc)==0 and len(checkpoints)==4,
 "interpretation_limit":"Training completion and curriculum rewards are not Skill acceptance; checkpoints require fixed full-row evaluation."
}
Path(report).write_text(json.dumps(payload,indent=2)+"\n")
print(report)
PY
exit "$rc"
