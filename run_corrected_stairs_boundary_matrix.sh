#!/bin/bash
set -euo pipefail

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
STAIRS_RUN="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_perceptive_himloco_stairs/2026-08-22_23-03-40_down_optionterm_from_safe225_train50_env512"
FORWARD_CKPT=/root/gpufree-data/tandem_hrl_workspace/external_references/Logic-TARS-ATEC2026/outputs/rsl_rl/unitree_b2w_task_a_traversal/2026-08-21_06-21-27_exact_task_a_from_rough200_1200_env2048/model_1399.pt
TASK=TANDEM-HRL-ATEC-TaskA-OfficialB2W-PerceptiveHIMLocoStairsDownSkill-v0
OUT_DIR="$ROOT/reports/stairs_down_to_hold_gate/corrected_no_reset_v2"
mkdir -p "$OUT_DIR"
cd "$ROOT"

run_case() {
  local name=$1
  shift
  local log="/tmp/${name}.log"
  /workspace/isaaclab/_isaac_sim/python.sh scripts/evaluate_himloco_task_a_stairs.py \
    --task "$TASK" \
    --checkpoint "$STAIRS_RUN/model_25.pt" \
    --num_envs 16 --steps 320 --seed 42 \
    --out_csv "$OUT_DIR/${name}.csv" --headless "$@" >"$log" 2>&1
  grep -E 'HIMLOCO_TASK_A_STAIRS' "$log" | tail -1
}

run_case option_boundary3_corrected \
  --minimum_traversal_local_x_m 3.0

for boundary in 3.0 3.5 3.8; do
  label=${boundary/./p}
  run_case "to_taska1399_local${label}_corrected" \
    --disable_option_termination \
    --minimum_traversal_local_x_m "$boundary" \
    --post_traversal_forward_checkpoint "$FORWARD_CKPT"
done

echo MATRIX_COMPLETE
