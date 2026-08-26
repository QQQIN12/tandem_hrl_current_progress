#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
export PYTHONPATH="$PWD/source/quadruped_arm:${PYTHONPATH:-}"
exec timeout 1800s /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-TaskA-Learned-v0 \
  --num_envs 128 \
  --max_iterations 100 \
  --resume \
  --load_run 2026-08-19_19-12-33 \
  --checkpoint model_240.pt \
  --headless
