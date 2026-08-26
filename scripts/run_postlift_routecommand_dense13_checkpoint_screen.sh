#!/usr/bin/env bash
set -u
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
RUN=2026-08-24_18-39-25_unified_traverse_dense13_postliftroutecmd_from_cross14_init0to6_fixedlr1e5_15_env2048_seed42
RUN_DIR="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/$RUN"
EVAL="$ROOT/scripts/evaluate_unified_traverse_riser_curriculum.py"
REPORT_DIR="$ROOT/reports/phase1/atec_skill_eval"; LOG_DIR="$ROOT/logs/eval"
mkdir -p "$REPORT_DIR" "$LOG_DIR"; cd "$ROOT" || exit 1; export PYTHONUNBUFFERED=1
for idx in 0 5 10 14; do
  name="unified_traverse_postliftroutecmd_candidate${idx}_dense13_fullcolumns_seed42"
  checkpoint="$RUN_DIR/model_${idx}.pt"; out="$REPORT_DIR/$name.json"; log="$LOG_DIR/$name.log"; pid_file="$LOG_DIR/$name.pid"; exit_file="$LOG_DIR/$name.exit"
  if [ ! -s "$checkpoint" ]; then echo "Missing $checkpoint" >&2; exit 3; fi
  for artifact in "$out" "$log" "$pid_file" "$exit_file"; do if [ -e "$artifact" ]; then echo "Refusing overwrite $artifact" >&2; exit 4; fi; done
  "$PY" "$EVAL" --task TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseDensePostLiftRouteCommandTailRiserSkill-v0 --checkpoint "$checkpoint" --num_levels 13 --envs_per_level 20 --steps 500 --seed 42 --step_height_min 0.08 --step_height_max 0.20 --out_json "$out" --device cuda:0 --headless >"$log" 2>&1 &
  p=$!; printf '%s\n' "$p" >"$pid_file"; echo "STARTED $name pid=$p"; wait "$p"; rc=$?; if [ "$rc" -eq 0 ] && [ ! -s "$out" ]; then rc=97; fi; printf '%s\n' "$rc" >"$exit_file"; echo "FINISHED $name exit=$rc"; if [ "$rc" -ne 0 ]; then exit "$rc"; fi
done
