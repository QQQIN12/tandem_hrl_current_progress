#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteSymmetrySkill-v0
SOURCE="$ROOT/logs/checkpoint_adapters/unified_forward_surface_route246_symmetry_from_forward14.pt"
NAME=20260825_route246_symmetry_rows0to9_from_forward14_15_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"
PID_FILE="$ROOT/logs/train/${NAME}.pid"
REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_training"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py \
  --task "$TASK" --num_envs 2048 --max_iterations 15 --save_interval 5 \
  --resume_checkpoint "$SOURCE" --resume_iteration_override 0 \
  --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=96
fi
printf '%s\n' "$rc" >"$EXIT"
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246_symmetry" \
  -mindepth 1 -maxdepth 1 -type d -name "*${NAME}" -printf '%T@ %p\n' 2>/dev/null \
  | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$run_dir" "$SOURCE" <<'PY'
import json,sys
from pathlib import Path
rc,log,exit_file,pid_file,report,run_dir,source=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
checkpoints=[]
if run_dir:
    for i in (0,5,10,14):
        p=Path(run_dir)/('model_%s.pt'%i)
        if p.is_file(): checkpoints.append(str(p))
text=Path(log).read_text(errors='replace')
payload={'schema':'tandem.task_a.route246_symmetry_training_run.v1',
 'task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteSymmetrySkill-v0',
 'source_checkpoint':source,'seed':42,'num_envs':2048,'max_iterations':15,'save_interval':5,
 'terrain_rows':list(range(10)),'domain_randomization':False,
 'actor_observation_dim':246,'critic_observation_dim':243,'action_dim':16,'control_hz':50,
 'route_state_fields':['normalized_local_lateral_offset','sin_route_yaw_error','cos_route_yaw_error_minus_one'],
 'symmetry':{'type':'left_right_data_augmentation','factor':2,'use_mirror_loss':False},
 'corridor_half_width_m':0.5,'corridor_reward_weight':-10.0,
 'route_heading_reward_weight':4.0,'route_heading_reward_sigma':0.35,
 'yaw_rate_tracking_weight':1.5,'asset_or_physics_changed':False,
 'terrain_label_observation':False,'scripted_fsm':False,
 'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,
 'checkpoints':checkpoints,'symmetry_metric_logged':'symmetry:' in text,
 'completed':int(rc)==0 and len(checkpoints)==4,
 'interpretation_limit':'Training completion and symmetry loss are not Skill acceptance; all checkpoints require unchanged behavior, wheel, perturbation, and mirror gates.'}
Path(report).write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps(payload,indent=2))
PY
exit "$rc"
