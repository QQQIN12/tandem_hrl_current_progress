#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress; PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceWheelOutputOnlyDenseSafeSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_canonical_anchored_command/2026-08-25_02-38-56_20260825_canonical_anchored_command_rows0to9_from_symmetry5_10_env2048_seed42/model_0.pt"
NAME=20260825_wheeloutputonly_densesafe_rows0to9_from_anchored0_5_env2048_seed42; LOG="$ROOT/logs/train/${NAME}.log"; EXIT="$ROOT/logs/train/${NAME}.exit"; PID_FILE="$ROOT/logs/train/${NAME}.pid"; REPORT="$ROOT/reports/phase1/atec_skill_training/${NAME}.json"
mkdir -p "$ROOT/logs/train" "$ROOT/reports/phase1/atec_skill_training"; cd "$ROOT" || exit 1; export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py --task "$TASK" --num_envs 2048 --max_iterations 5 --save_interval 2 --resume_checkpoint "$SOURCE" --resume_iteration_override 0 --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?; if grep -Eq 'Traceback \(most recent call last\)|(^|[^A-Za-z])Error:' "$LOG"; then [ "$rc" -ne 0 ] || rc=96; fi
run_dir=$(find "$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_forward_surface_wheeloutputonly_densesafe" -mindepth 1 -maxdepth 1 -type d -name "*${NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
audit_reports=(); checkpoints=()
if [ "$rc" -eq 0 ] && [ -n "$run_dir" ]; then
 for i in 0 2 4; do checkpoint="$run_dir/model_${i}.pt"; audit="$ROOT/reports/phase1/atec_skill_training/${NAME}_model${i}_parameter_audit.json"; checkpoints+=("$checkpoint"); audit_reports+=("$audit"); "$PY" scripts/audit_wheeloutputonly_checkpoint.py --source "$SOURCE" --candidate "$checkpoint" --out "$audit" >>"$LOG" 2>&1 || rc=$?; done
fi
printf '%s\n' "$rc" >"$EXIT"
python3 - "$rc" "$LOG" "$EXIT" "$PID_FILE" "$REPORT" "$run_dir" "$SOURCE" "${checkpoints[@]}" -- "${audit_reports[@]}" <<'PY'
import json,re,sys
from pathlib import Path
args=sys.argv[1:]; sep=args.index('--'); rc,log,exit_file,pid_file,report,run_dir,source=args[:7]; checkpoints=args[7:sep]; audits=args[sep+1:]
try: pid=int(Path(pid_file).read_text().strip())
except Exception: pid=None
text=Path(log).read_text(errors='replace'); dense=[float(v) for v in re.findall(r'Episode_Reward/wheel_coordinate_dense:\s*([-+0-9.eE]+)',text)]; anchor=[float(v) for v in re.findall(r'(?:Mean )?anchor_kl(?: loss)?:\s*([-+0-9.eE]+)',text)]
audit_payloads=[json.loads(Path(p).read_text()) for p in audits if Path(p).is_file()]
p={'schema':'tandem.task_a.wheeloutputonly_densesafe_training_run.v1','task':'TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedForwardSurfaceWheelOutputOnlyDenseSafeSkill-v0','source_checkpoint':source,'source_status':'rejected_skill_used_only_as_11of11_behavior_initialization',
 'seed':42,'num_envs':2048,'max_iterations':5,'save_interval':2,'terrain_rows':list(range(10)),'actor_observation_dim':246,'critic_observation_dim':243,'action_dim':16,'control_hz':50,
 'actor_trainable_action_indices':[12,13,14,15],'actor_frozen_action_indices':list(range(12)),'wheel_coordinate_dense_weight':-0.01,
 'asset_or_physics_changed':False,'terrain_label':False,'scripted_fsm':False,'route_adapter':False,
 'pid':pid,'log':log,'exit_file':exit_file,'exit_code':int(rc),'run_dir':run_dir or None,'checkpoints':checkpoints,'parameter_audits':audits,'all_parameter_audits_passed':len(audit_payloads)==3 and all(a.get('passed') for a in audit_payloads),
 'logged_wheel_coordinate_dense_rewards':dense,'logged_anchor_kl':anchor,'restriction_marker':'actor optimization restricted to final action rows (12, 13, 14, 15)' in text,
 'completed':int(rc)==0 and len(checkpoints)==3 and len(dense)==5 and len(audit_payloads)==3 and all(a.get('passed') for a in audit_payloads),
 'protocol':'/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress/reports/phase1/atec_skill_training/wheeloutputonly_densesafe_branch_protocol_20260825.json','interpretation_limit':'Training rewards and exact freezing do not qualify behavior or a Skill.'}
Path(report).write_text(json.dumps(p,indent=2)+'\n')
PY
exit "$rc"
