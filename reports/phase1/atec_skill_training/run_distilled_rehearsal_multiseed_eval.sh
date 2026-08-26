#!/usr/bin/env bash
set -eu
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
CKPT="$ROOT/reports/phase1/atec_skill_training/distilled_rough_entry_seed123_seed7_seed999_rehearsal.pt"
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
cd "$ROOT"
for SEED in 42 7 123 999; do
  echo "EVAL_SEED=$SEED"
  /workspace/isaaclab/isaaclab.sh -p scripts/evaluate_mjlab_b2w_full_route.py \
    --checkpoint "$CKPT" --checkpoint_contract adapted_source \
    --num_envs 1 --steps 1000 --seed "$SEED" --command_vx 0.4 \
    --start_x_offset 29 --report_interval 1000 --policy_action_clip 5 \
    --diagnostic_rough_noise_max 0.021 --diagnostic_rough_noise_step 0.005 \
    --headless
done
