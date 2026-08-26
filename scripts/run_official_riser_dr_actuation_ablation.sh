#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseOfficialInvertedRiserCurriculumSkill-v0
CHECKPOINT="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/2026-08-24_13-18-39_unified_traverse_physicalsuccess_sparse_nodr_uniformlevels_from_safe20_lr5e5_20_env2048_seed42/model_10.pt"
SWEEP=unified_traverse_nominal10_dr_actuation_ablation_seed42
EXIT="$ROOT/logs/eval/${SWEEP}.exit"

mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_eval"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

run_case() {
  local name=$1
  shift
  local out="$ROOT/reports/phase1/atec_skill_eval/${name}.json"
  rm -f "$out"
  "$PY" scripts/evaluate_unified_traverse_riser_curriculum.py \
    --task "$TASK" --checkpoint "$CHECKPOINT" \
    --envs_per_level 20 --steps 500 --seed 42 \
    --step_height_min 0.05 --step_height_max 0.20 \
    --keep_domain_randomization "$@" --out_json "$out" --headless \
    >"$ROOT/logs/eval/${name}.log" 2>&1 || return $?
  [ -s "$out" ] || return 97
}

STATIC_DISABLE=(
  --disable_dr_event logic_randomize_material
  --disable_dr_event logic_randomize_base_mass
  --disable_dr_event logic_randomize_other_mass
  --disable_dr_event logic_randomize_com
)

run_case unified_traverse_nominal10_dr_gains_only_seed42 \
  "${STATIC_DISABLE[@]}" \
  --disable_dr_event logic_external_wrench \
  --disable_dr_event logic_push || { rc=$?; printf '%s\n' "$rc" >"$EXIT"; exit "$rc"; }

run_case unified_traverse_nominal10_dr_wrench_only_seed42 \
  "${STATIC_DISABLE[@]}" \
  --disable_dr_event logic_randomize_gains \
  --disable_dr_event logic_push || { rc=$?; printf '%s\n' "$rc" >"$EXIT"; exit "$rc"; }

run_case unified_traverse_nominal10_dr_push_only_seed42 \
  "${STATIC_DISABLE[@]}" \
  --disable_dr_event logic_external_wrench \
  --disable_dr_event logic_randomize_gains || { rc=$?; printf '%s\n' "$rc" >"$EXIT"; exit "$rc"; }

printf '0\n' >"$EXIT"
