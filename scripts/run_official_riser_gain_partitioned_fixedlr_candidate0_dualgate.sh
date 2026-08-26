#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
NOMINAL_TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseOfficialInvertedRiserCurriculumSkill-v0
STAGE1_TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseOfficialRiserGainStage1Skill-v0
CHECKPOINT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/2026-08-24_14-38-55_unified_traverse_gain_partitionedppo_anchorKL2p5_fixedlr1e5_from_nominal10_5_env2048_seed42/model_0.pt"
SWEEP=unified_traverse_gain_partitioned_fixedlr_candidate0_dualgate_seed42
EXIT="$ROOT/logs/eval/${SWEEP}.exit"

mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

run_case() {
  local task=$1
  local name=$2
  shift 2
  local out="$ROOT/reports/phase1/atec_skill_eval/${name}.json"
  rm -f "$out"
  "$PY" scripts/evaluate_unified_traverse_riser_curriculum.py \
    --task "$task" --checkpoint "$CHECKPOINT" \
    --envs_per_level 20 --steps 500 --seed 42 \
    --step_height_min 0.05 --step_height_max 0.20 \
    "$@" --out_json "$out" --headless >"$ROOT/logs/eval/${name}.log" 2>&1 || return $?
  [ -s "$out" ] || return 97
}

run_case "$NOMINAL_TASK" unified_traverse_gain_partitioned_fixedlr_candidate0_nominal_fullcolumns_seed42 \
  || { rc=$?; printf '%s\n' "$rc" >"$EXIT"; exit "$rc"; }
run_case "$STAGE1_TASK" unified_traverse_gain_partitioned_fixedlr_candidate0_stage1_fullcolumns_seed42 \
  --keep_domain_randomization \
  || { rc=$?; printf '%s\n' "$rc" >"$EXIT"; exit "$rc"; }
printf '0\n' >"$EXIT"
