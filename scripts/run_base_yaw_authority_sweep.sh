#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress
export PYTHONPATH="$PWD/source/quadruped_arm:${PYTHONPATH:-}"
out=reports/phase1/base_v2_yaw_authority_20260819
mkdir -p "$out"
checkpoint=logs/rsl_rl/maniploco/2026-08-19_04-03-28_command_base_v2_resume100/model_99.pt
for seed in 17 42 73; do
  for value in -0.10 -0.05 0.05 0.10; do
    label=$(printf '%s' "$value" | sed 's/-/minus/; s/\./p/')
    /workspace/isaaclab/_isaac_sim/python.sh scripts/evaluate_base_yaw_authority.py \
      --task_id ZYB-PhysicalSafeCommandBaseV2StudentLower-v0 \
      --checkpoint "$checkpoint" --scenario turn --command_wz "$value" \
      --num_envs 4 --steps 120 --seed "$seed" \
      --out_dir "$out/${label}" --headless \
      >"$out/${label}_seed${seed}.log" 2>&1
  done
done
grep -h 'ATEC_PURE_LEG_EVAL status' "$out"/*.log
