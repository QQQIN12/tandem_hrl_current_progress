#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseOfficialInvertedRiserCurriculumSkill-v0
RUN="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/2026-08-24_13-18-39_unified_traverse_physicalsuccess_sparse_nodr_uniformlevels_from_safe20_lr5e5_20_env2048_seed42"
SWEEP=unified_traverse_nominal10_fulldr_physicalgate_diagnostics
EXIT="$ROOT/logs/eval/${SWEEP}.exit"

mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
for ITER in 10; do
  NAME="unified_traverse_nominal_model${ITER}_fulldr_physicalgate_fullcolumns_diagnostics_eval"
  OUT="$ROOT/reports/phase1/atec_skill_eval/${NAME}.json"
  rm -f "$OUT"
  "$PY" scripts/evaluate_unified_traverse_riser_curriculum.py \
    --task "$TASK" --checkpoint "$RUN/model_${ITER}.pt" \
    --envs_per_level 20 --steps 500 --seed 42 \
    --step_height_min 0.05 --step_height_max 0.20 \
    --keep_domain_randomization \
    --out_json "$OUT" \
    --headless >"$ROOT/logs/eval/${NAME}.log" 2>&1 || {
      rc=$?
      printf '%s\n' "$rc" >"$EXIT"
      exit "$rc"
    }
  if [ ! -s "$OUT" ]; then
    printf '97\n' >"$EXIT"
    exit 97
  fi
done
printf '0\n' >"$EXIT"
