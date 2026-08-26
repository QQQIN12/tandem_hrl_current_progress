#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
RUN=2026-08-24_18-11-54_unified_traverse_dense13_postliftcrosstrack_from_stable19_init0to6_fixedlr1e5_15_env2048_seed42
CHECKPOINT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/$RUN/model_14.pt"
EVAL="$ROOT/scripts/evaluate_unified_traverse_riser_curriculum.py"
REPORT_DIR="$ROOT/reports/phase1/atec_skill_eval"
LOG_DIR="$ROOT/logs/eval"
mkdir -p "$REPORT_DIR" "$LOG_DIR"
cd "$ROOT" || exit 1
export PYTHONUNBUFFERED=1

eval_one() {
  gate=$1
  if [ "$gate" = fixed4 ]; then
    task=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseProgressiveRouteCommandRiserSkill-v0
    levels=4
  else
    task=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseDenseRouteCommandTailRiserSkill-v0
    levels=13
  fi
  name="unified_traverse_routecommand_frozen_crosstrack14_${gate}_fullcolumns_seed42"
  out="$REPORT_DIR/$name.json"; log="$LOG_DIR/$name.log"
  pid_file="$LOG_DIR/$name.pid"; exit_file="$LOG_DIR/$name.exit"
  for artifact in "$out" "$log" "$pid_file" "$exit_file"; do
    if [ -e "$artifact" ]; then echo "Refusing to overwrite: $artifact" >&2; return 4; fi
  done
  "$PY" "$EVAL" --task "$task" --checkpoint "$CHECKPOINT" --num_levels "$levels" --envs_per_level 20 --steps 500 --seed 42 --step_height_min 0.08 --step_height_max 0.20 --out_json "$out" --device cuda:0 --headless >"$log" 2>&1 &
  p=$!; printf '%s\n' "$p" >"$pid_file"; echo "STARTED $name pid=$p"
  wait "$p"; rc=$?; if [ "$rc" -eq 0 ] && [ ! -s "$out" ]; then rc=97; fi
  printf '%s\n' "$rc" >"$exit_file"; echo "FINISHED $name exit=$rc"; return "$rc"
}

eval_one fixed4 || exit $?
eval_one dense13 || exit $?
