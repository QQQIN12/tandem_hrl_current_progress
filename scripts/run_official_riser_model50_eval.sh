#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseOfficialInvertedRiserCurriculumSkill-v0
CKPT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_first_riser/2026-08-24_11-46-21_unified_traverse_first_riser_1to4cm_from_model125_lr1e4_100_env2048_seed42/model_50.pt"
NAME=unified_traverse_official_riser_fullcolumns_fixedseed42_oldmodel50_eval
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"
OUT="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"

mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/evaluate_unified_traverse_riser_curriculum.py \
  --task "$TASK" --checkpoint "$CKPT" --envs_per_level 20 \
  --steps 500 --seed 42 --step_height_min 0.05 --step_height_max 0.20 \
  --out_json "$OUT" --headless >"$LOG" 2>&1
rc=$?
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
