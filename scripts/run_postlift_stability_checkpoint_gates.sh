#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
RUN=2026-08-24_17-53-12_unified_traverse_dense13_postliftstable_from_corr25_init0to6_fixedlr1e5_20_env2048_seed42
RUN_DIR="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/$RUN"
EVAL="$ROOT/scripts/evaluate_unified_traverse_riser_curriculum.py"
REPORT_DIR="$ROOT/reports/phase1/atec_skill_eval"
LOG_DIR="$ROOT/logs/eval"

mkdir -p "$REPORT_DIR" "$LOG_DIR"
cd "$ROOT" || exit 1
export PYTHONUNBUFFERED=1

eval_one() {
  checkpoint_index=$1
  gate=$2
  if [ "$gate" = fixed4 ]; then
    task=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseProgressiveRiserSkill-v0
    num_levels=4
  else
    task=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseDensePostLiftStabilityTailRiserSkill-v0
    num_levels=13
  fi
  name="unified_traverse_postliftstable_candidate${checkpoint_index}_${gate}_fullcolumns_seed42"
  checkpoint="$RUN_DIR/model_${checkpoint_index}.pt"
  out="$REPORT_DIR/$name.json"
  log="$LOG_DIR/$name.log"
  pid_file="$LOG_DIR/$name.pid"
  exit_file="$LOG_DIR/$name.exit"
  if [ ! -s "$checkpoint" ]; then
    echo "Missing checkpoint: $checkpoint" >&2
    return 3
  fi
  for artifact in "$out" "$log" "$pid_file" "$exit_file"; do
    if [ -e "$artifact" ]; then
      echo "Refusing to overwrite existing artifact: $artifact" >&2
      return 4
    fi
  done
  "$PY" "$EVAL" --task "$task" --checkpoint "$checkpoint" --num_levels "$num_levels" --envs_per_level 20 --steps 500 --seed 42 --step_height_min 0.08 --step_height_max 0.20 --out_json "$out" --device cuda:0 --headless >"$log" 2>&1 &
  evaluator_pid=$!
  printf '%s\n' "$evaluator_pid" >"$pid_file"
  echo "STARTED $name pid=$evaluator_pid"
  wait "$evaluator_pid"
  rc=$?
  if [ "$rc" -eq 0 ] && [ ! -s "$out" ]; then rc=97; fi
  printf '%s\n' "$rc" >"$exit_file"
  echo "FINISHED $name exit=$rc"
  return "$rc"
}

for checkpoint_index in 0 5 10 15 19; do
  eval_one "$checkpoint_index" fixed4 || exit $?
done
for checkpoint_index in 0 5 10 15 19; do
  eval_one "$checkpoint_index" dense13 || exit $?
done
