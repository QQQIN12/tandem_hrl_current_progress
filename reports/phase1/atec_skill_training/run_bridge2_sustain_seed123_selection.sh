#!/usr/bin/env bash
set -e
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
RUN="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_mjlab_stairs_adapt/2026-08-23_22-50-08_mjlab_bridge2_sustain_model40_std015_lr5e5_adapt50_env1024"
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
cd "$ROOT"
for N in 25 40; do
  /workspace/isaaclab/isaaclab.sh -p scripts/evaluate_mjlab_b2w_full_route.py \
    --checkpoint "$RUN/model_${N}.pt" --checkpoint_contract adapted_source \
    --num_envs 1 --steps 600 --seed 123 --command_vx 0.4 \
    --start_x_offset 29 --report_interval 600 --policy_action_clip 5 \
    --diagnostic_rough_noise_max 0.021 --diagnostic_rough_noise_step 0.005 \
    --headless
done
