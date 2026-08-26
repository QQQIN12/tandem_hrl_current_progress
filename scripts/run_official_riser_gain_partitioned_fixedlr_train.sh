#!/usr/bin/env bash
set -u

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
TASK=TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedTraverseOfficialRiserGainMixedPartitionedSkill-v0
SOURCE="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_official_riser/2026-08-24_13-18-39_unified_traverse_physicalsuccess_sparse_nodr_uniformlevels_from_safe20_lr5e5_20_env2048_seed42/model_10.pt"
NAME=unified_traverse_gain_partitionedppo_anchorKL2p5_fixedlr1e5_from_nominal10_5_env2048_seed42
LOG="$ROOT/logs/train/${NAME}.log"
EXIT="$ROOT/logs/train/${NAME}.exit"

mkdir -p "$ROOT/logs/train"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
"$PY" scripts/rsl_rl/train.py \
  --task "$TASK" --num_envs 2048 --max_iterations 5 --save_interval 1 \
  --resume_checkpoint "$SOURCE" --resume_iteration_override 0 \
  --run_name "$NAME" --seed 42 --headless >"$LOG" 2>&1
rc=$?
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
