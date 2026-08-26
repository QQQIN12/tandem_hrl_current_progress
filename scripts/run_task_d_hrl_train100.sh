#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
export PYTHONPATH="$PWD/source/quadruped_arm:${PYTHONPATH:-}"
exec timeout 1800s /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/train.py \
  --task TANDEM-HRL-ATEC-TaskD-Learned-v0 \
  --num_envs 128 \
  --max_iterations 100 \
  --headless
