#!/bin/bash
set -euo pipefail
SCREEN_PID="${1:?screen pid required}"
ROOT=/root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
while kill -0 "$SCREEN_PID" 2>/dev/null; do
  sleep 10
done
python3 -m py_compile \
  "$ROOT/source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/task_a_env_cfg.py" \
  "$ROOT/source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/agents/rsl_rl_ppo_cfg.py"
chmod +x "$ROOT/scripts/train_upper_task_a_full_traversal300.sh"
exec bash "$ROOT/scripts/train_upper_task_a_full_traversal300.sh"
