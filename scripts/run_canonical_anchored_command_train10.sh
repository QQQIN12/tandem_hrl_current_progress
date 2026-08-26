#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalAnchoredCommandSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_route246_symmetry/2026-08-25_01-06-43_20260825_route246_symmetry_rows0to9_from_forward14_15_env2048_seed42/model_5.pt"
NAME=20260825_canonical_anchored_command_rows0to9_from_symmetry5_10_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"
PID_FILE="$ROOT/logs/train/${NAME}.pid"
REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_training"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py --task "$TASK" --num_envs 2048 \
  --max_iterations 10 --save_interval 5 --resume_checkpoint "$SOURCE" \
  --resume_iteration_override 0 --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?
if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then [ "$rc" -ne 0 ] || rc=96; fi
printf '%s\n' "$rc" >"$EXIT"
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_canonical_anchored_command" \
  -mindepth 1 -maxdepth 1 -type d -name "*${NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$run_dir" "$SOURCE" <<'PY'
import json,re,sys
from pathlib import Path
rc,log,exit_file,pid_file,report,run_dir,source=sys.argv[1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
checkpoints=[]
if run_dir:
    for i in (0,5,9):
        p=Path(run_dir)/f'model_{i}.pt'
        if p.is_file(): checkpoints.append(str(p))
text=Path(log).read_text(errors='replace')
anchor=[float(v) for v in re.findall(r'Loss/anchor_kl:\s*([-+0-9.eE]+)',text)]
if not anchor: anchor=[float(v) for v in re.findall(r'anchor_kl:\s*([-+0-9.eE]+)',text)]
yaw=[float(v) for v in re.findall(r'Episode_Reward/mixed_command_yaw_error:\s*([-+0-9.eE]+)',text)]
wheel=[float(v) for v in re.findall(r'Episode_Reward/mixed_command_wheel_speed_excess:\s*([-+0-9.eE]+)',text)]
p={'schema':'tandem.task_a.canonical_anchored_command_training_run.v1','task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceCanonicalAnchoredCommandSkill-v0',
 'source_checkpoint':source,'source_status':'frozen_anchor_and_initialization_only_not_accepted_skill',
 'seed':42,'num_envs':2048,'max_iterations':10,'save_interval':5,'terrain_rows':list(range(10)),
 'actor_observation_dim':246,'critic_observation_dim':243,'action_dim':16,'control_hz':50,
 'command_partition':{'modulus':4,'straight_remainders':[0,1],'positive_arc_remainder':2,'negative_arc_remainder':3},
 'algorithm':{'class':'TANDEMAnchoredPPO','learning_rate':1e-5,'anchor_kl_coef':2.5,
              'ppo_remainders':[0,1,2,3],'anchor_remainders':[0,1]},
 'asset_or_physics_changed':False,'terrain_label':False,'scripted_fsm':False,'route_adapter':False,
 'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,
 'checkpoints':checkpoints,'logged_anchor_kl':anchor,'logged_yaw_error_rewards':yaw,
 'logged_wheel_excess_rewards':wheel,'anchor_initialized_marker':'froze the loaded policy as anchor' in text,
 'completed':int(rc)==0 and len(checkpoints)==3 and len(anchor)==10 and 'froze the loaded policy as anchor' in text,
 'protocol':'/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress/reports/phase1/atec_skill_training/canonical_anchored_command_branch_protocol_20260825.json',
 'interpretation_limit':'Training rewards and KL do not qualify a Skill; the predeclared closed-loop gates control eligibility.'}
Path(report).write_text(json.dumps(p,indent=2)+'\n')
PY
exit "$rc"
