#!/usr/bin/env bash
set -e
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
RUN="$ROOT/logs/rsl_rl/tandem_atec_official_b2w_mjlab_stairs_adapt/2026-08-23_22-36-51_mjlab_bridge2_diverse_model49_std02_lr5e5_adapt75_env1024"
export PYTHONPATH="$ROOT/source/quadruped_arm:${PYTHONPATH:-}"
cd "$ROOT"
for SEED in 42 7 123; do
  /workspace/isaaclab/isaaclab.sh -p scripts/evaluate_mjlab_b2w_full_route.py \
    --checkpoint "$RUN/model_40.pt" --checkpoint_contract adapted_source \
    --num_envs 1 --steps 1000 --seed "$SEED" --command_vx 0.4 \
    --start_x_offset 29 --report_interval 1000 --policy_action_clip 5 \
    --diagnostic_rough_noise_max 0.021 --diagnostic_rough_noise_step 0.005 \
    --headless
done
