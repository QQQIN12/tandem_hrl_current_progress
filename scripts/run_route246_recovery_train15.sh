#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteRecoverySkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246_symmetry/2026-08-25_01-06-43_20260825_route246_symmetry_rows0to9_from_forward14_15_env2048_seed42/model_5.pt"
NAME=20260825_route246_recovery_rows0to9_from_symmetry5_15_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"
PID_FILE="$ROOT/logs/train/${NAME}.pid"
REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_training"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py --task "$TASK" --num_envs 2048 \
  --max_iterations 15 --save_interval 5 --resume_checkpoint "$SOURCE" \
  --resume_iteration_override 0 --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then
  [ "$rc" -ne 0 ] || rc=96
fi
printf '%s\n' "$rc" >"$EXIT"
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246_recovery" \
  -mindepth 1 -maxdepth 1 -type d -name "*${NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$run_dir" "$SOURCE" <<'PY'
import json,re,sys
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
recovery=[float(v) for v in re.findall(r'Episode_Reward/route_recovery_progress:\s*([-+0-9.eE]+)',text)]
heading=[float(v) for v in re.findall(r'Episode_Reward/route_heading:\s*([-+0-9.eE]+)',text)]
corridor=[float(v) for v in re.findall(r'Episode_Reward/slope_corridor:\s*([-+0-9.eE]+)',text)]
payload={'schema':'tandem.task_a.route246_recovery_training_run.v1',
 'task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceRouteRecoverySkill-v0',
 'source_checkpoint':source,'source_status':'best_fixed_screen_initialization_not_accepted_skill',
 'seed':42,'num_envs':2048,'max_iterations':15,'save_interval':5,
 'terrain_rows':list(range(10)),'domain_randomization':False,
 'actor_observation_dim':246,'critic_observation_dim':243,'action_dim':16,'control_hz':50,
 'reset_lateral_m':[-0.60,0.60],'reset_yaw_rad':[-0.25,0.25],
 'recovery_reward':{'type':'potential_decrease','weight':2.0,'lateral_scale':0.50,
                    'heading_scale':0.25,'cross_track_gain':0.35,'max_target_yaw_rad':0.30},
 'symmetry_augmentation':False,'mirror_loss':False,
 'asset_or_physics_changed':False,'terrain_label_observation':False,
 'terrain_label_reward':False,'scripted_fsm':False,'scripted_steering':False,
 'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,
 'checkpoints':checkpoints,'logged_route_recovery_rewards':recovery,
 'logged_route_heading_rewards':heading,'logged_corridor_rewards':corridor,
 'completed':int(rc)==0 and len(checkpoints)==4 and len(recovery)==15,
 'protocol':'/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress/reports/phase1/atec_skill_training/route246_recovery_branch_protocol_20260825.json',
 'interpretation_limit':'Training reward is not Skill acceptance; only predeclared fixed and bilateral closed-loop gates can qualify a checkpoint.'}
Path(report).write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps(payload,indent=2))
PY
exit "$rc"
