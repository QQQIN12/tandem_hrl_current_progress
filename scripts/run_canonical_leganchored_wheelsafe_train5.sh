#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalLegAnchoredWheelSafeSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_canonical_anchored_command/2026-08-25_02-38-56_20260825_canonical_anchored_command_rows0to9_from_symmetry5_10_env2048_seed42/model_0.pt"
NAME=20260825_canonical_leganchored_wheelsafe_rows0to9_from_anchored0_5_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"
PID_FILE="$ROOT/logs/train/${NAME}.pid"
REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_training"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py --task "$TASK" --num_envs 2048 --max_iterations 5 --save_interval 2 \
  --resume_checkpoint "$SOURCE" --resume_iteration_override 0 --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then [ "$rc" -ne 0 ] || rc=96; fi
printf '%s\n' "$rc" >"$EXIT"
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_canonical_leganchored_wheelsafe" \
  -mindepth 1 -maxdepth 1 -type d -name "*${NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$run_dir" "$SOURCE" <<'PY'
import json,re,sys
from pathlib import Path
rc,log,exit_file,pid_file,report,run_dir,source=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
checkpoints=[]
if run_dir:
    for i in (0,2,4):
        p=Path(run_dir)/f'model_{i}.pt'
        if p.is_file(): checkpoints.append(str(p))
text=Path(log).read_text(errors='replace')
anchor=[float(v) for v in re.findall(r'(?:Mean )?anchor_kl(?: loss)?:\s*([-+0-9.eE]+)',text)]
barrier=[float(v) for v in re.findall(r'Episode_Reward/wheel_command_excess:\s*([-+0-9.eE]+)',text)]
yaw=[float(v) for v in re.findall(r'Episode_Reward/mixed_command_yaw_error:\s*([-+0-9.eE]+)',text)]
speed=[float(v) for v in re.findall(r'Episode_Reward/mixed_command_wheel_speed_excess:\s*([-+0-9.eE]+)',text)]
p={'schema':'tandem.task_a.canonical_leganchored_wheelsafe_training_run.v1','task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalLegAnchoredWheelSafeSkill-v0',
 'source_checkpoint':source,'source_status':'rejected_skill_used_only_as_11of11_behavior_initialization',
 'seed':42,'num_envs':2048,'max_iterations':5,'save_interval':2,'terrain_rows':list(range(10)),
 'actor_observation_dim':246,'critic_observation_dim':243,'action_dim':16,'control_hz':50,
 'algorithm':{'class':'TANDEMAnchoredPPO','learning_rate':1e-5,'anchor_kl_coef':2.5,
              'anchor_action_indices':list(range(12)),'unanchored_wheel_indices':[12,13,14,15],
              'ppo_remainders':[0,1,2,3],'anchor_env_remainders':[0,1]},
 'wheel_command_barrier':{'raw_action_limit':2.0,'official_scale':5.0,'processed_limit_radps':10.0,'weight':-2.0},
 'asset_or_physics_changed':False,'terrain_label':False,'scripted_fsm':False,'route_adapter':False,
 'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,'checkpoints':checkpoints,
 'logged_anchor_kl':anchor,'logged_wheel_command_barrier_rewards':barrier,
 'logged_yaw_error_rewards':yaw,'logged_measured_wheel_excess_rewards':speed,
 'anchor_initialized_marker':'anchor_action_indices=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)' in text,
 'completed':int(rc)==0 and len(checkpoints)==3 and len(anchor)==5 and len(barrier)==5,
 'protocol':'/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress/reports/phase1/atec_skill_training/canonical_leganchored_wheelsafe_branch_protocol_20260825.json',
 'interpretation_limit':'Training reward and KL are not closed-loop qualification evidence.'}
Path(report).write_text(json.dumps(p,indent=2)+'\n')
PY
exit "$rc"
