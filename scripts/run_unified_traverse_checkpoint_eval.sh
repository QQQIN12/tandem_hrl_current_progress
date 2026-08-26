#!/usr/bin/env bash
set -u

if [ "$#" -ne 1 ]; then
  echo "usage: $0 MODEL_ITERATION" >&2
  exit 2
fi
ITER="$1"
case "$ITER" in
  ''|*[!0-9]*) echo "MODEL_ITERATION must be numeric" >&2; exit 2 ;;
esac

ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
PY=/workspace/isaaclab/_isaac_sim/python.sh
RUN="$ROOT/logs/rsl_rl/tandem_logic_tars_b2w_unified_traverse_taska/2026-08-24_11-18-36_unified_traverse_all15_from_rough99_actor243_lr1e4_200_env2048_seed42"
NAME="unified_traverse_model${ITER}_segments_seed42_steps600_env60"
CHECKPOINT="$RUN/model_${ITER}.pt"
CSV="$ROOT/reports/phase1/atec_skill_training/${NAME}.csv"
LOG="$ROOT/logs/eval/${NAME}.log"
EXIT="$ROOT/logs/eval/${NAME}.exit"

if [ ! -f "$CHECKPOINT" ]; then
  echo "missing checkpoint: $CHECKPOINT" >&2
  exit 2
fi
mkdir -p "$ROOT/logs/eval" "$ROOT/reports/phase1/atec_skill_training"
rm -f "$EXIT"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"

"$PY" scripts/evaluate_unified_traverse_segments.py \
  --checkpoint "$CHECKPOINT" \
  --envs_per_level 4 \
  --steps 600 \
  --seed 42 \
  --out_csv "$CSV" \
  --headless >"$LOG" 2>&1
rc=$?
printf '%s\n' "$rc" >"$EXIT"
exit "$rc"
