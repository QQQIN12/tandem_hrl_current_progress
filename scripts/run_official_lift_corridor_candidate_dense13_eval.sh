#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseDenseLiftCorridorTailRiserSkill-v0
MODEL_INDEX=${1:?model index required}
RUN=2026-08-24_15-58-38_unified_traverse_dense13_liftcorridor_from_lift39_init0to6_fixedlr1e5_30_env2048_seed42
CHECKPOINT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/$RUN/model_${MODEL_INDEX}.pt"
NAME="unified_traverse_liftcorridor_candidate${MODEL_INDEX}_dense13_fullcolumns_seed42"
OUT="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"

mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
rm -f "$OUT" "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/evaluate_unified_traverse_riser_curriculum.py \
  --task "$TASK" --checkpoint "$CHECKPOINT" \
  --num_levels 13 --envs_per_level 20 --steps 500 --seed 42 \
  --step_height_min 0.08 --step_height_max 0.20 \
  --out_json "$OUT" --headless >"$LOG" 2>&1
rc=$?
if [ "$rc" -eq 0 ] && [ ! -s "$OUT" ]; then rc=97; fi
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
