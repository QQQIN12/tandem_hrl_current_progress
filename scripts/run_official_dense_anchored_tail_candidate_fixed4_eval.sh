#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseProgressiveRiserSkill-v0
MODEL_INDEX=${1:?model index required}
RUN=2026-08-24_15-43-42_unified_traverse_dense13_anchoredtail_from_safe45_init0to6_kl2p5_fixedlr1e5_40_env2048_seed42
CHECKPOINT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/$RUN/model_${MODEL_INDEX}.pt"
NAME="unified_traverse_dense13_anchoredtail_candidate${MODEL_INDEX}_fixed4_fullcolumns_seed42"
OUT="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"

mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
rm -f "$OUT" "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/evaluate_unified_traverse_riser_curriculum.py \
  --task "$TASK" --checkpoint "$CHECKPOINT" \
  --num_levels 4 --envs_per_level 20 --steps 500 --seed 42 \
  --step_height_min 0.08 --step_height_max 0.20 \
  --out_json "$OUT" --headless >"$LOG" 2>&1
rc=$?
if [ "$rc" -eq 0 ] && [ ! -s "$OUT" ]; then rc=97; fi
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
