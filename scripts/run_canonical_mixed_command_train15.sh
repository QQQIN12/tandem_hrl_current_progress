#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalMixedCommandSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246_symmetry/2026-08-25_01-06-43_20260825_route246_symmetry_rows0to9_from_forward14_15_env2048_seed42/model_5.pt"
NAME=20260825_canonical_mixed_command_rows0to9_from_symmetry5_15_env2048_seed42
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
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then [ "$rc" -ne 0 ] || rc=96; fi
printf '%s\n' "$rc" >"$EXIT"
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_canonical_mixed_command" \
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
        p=Path(run_dir)/f'model_{i}.pt'
        if p.is_file(): checkpoints.append(str(p))
text=Path(log).read_text(errors='replace')
yaw=[float(v) for v in re.findall(r'Episode_Reward/mixed_command_yaw_error:\s*([-+0-9.eE]+)',text)]
wheel=[float(v) for v in re.findall(r'Episode_Reward/mixed_command_wheel_speed_excess:\s*([-+0-9.eE]+)',text)]
angular=[float(v) for v in re.findall(r'Episode_Reward/logic_tars_angular_tracking:\s*([-+0-9.eE]+)',text)]
p={'schema':'tandem.task_a.canonical_mixed_command_training_run.v1',
 'task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalMixedCommandSkill-v0',
 'source_checkpoint':source,'source_status':'initialization_only_not_accepted_skill',
 'seed':42,'num_envs':2048,'max_iterations':15,'save_interval':5,'terrain_rows':list(range(10)),
 'actor_observation_dim':246,'critic_observation_dim':243,'action_dim':16,'control_hz':50,
 'command_sampling':{'straight_fraction':0.50,'arc_fraction':0.50,'linear_x_mps':[0.35,0.45],
                     'yaw_rate_radps':[-0.12,0.12],'min_abs_yaw_rate_radps':0.05,'paired_yaw_signs':True},
 'canonical_command_abi':True,'symmetry_augmentation':False,'mirror_loss':False,
 'asset_or_physics_changed':False,'terrain_label_observation':False,'terrain_label_reward':False,
 'scripted_fsm':False,'scripted_steering':False,'route_command_adapter':False,
 'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,
 'checkpoints':checkpoints,'logged_yaw_error_rewards':yaw,'logged_wheel_excess_rewards':wheel,
 'logged_angular_tracking_rewards':angular,
 'completed':int(rc)==0 and len(checkpoints)==4 and len(yaw)==15 and len(wheel)==15,
 'protocol':'/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress/reports/phase1/atec_skill_training/canonical_mixed_command_branch_protocol_20260825.json',
 'interpretation_limit':'Training rewards do not qualify a Skill; fixed full15 and paired signed-command gates are predeclared.'}
Path(report).write_text(json.dumps(p,indent=2)+'\n')
PY
exit "$rc"
