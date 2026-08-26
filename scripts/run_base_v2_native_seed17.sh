#!/usr/bin/env bash
set -u

source /root/gpufree-data/tandem_hrl_workspace/project.env
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/scripts/rsl_rl:$PROJECT_ROOT/legacy_zyb_check:$PROJECT_ROOT"

out_dir="reports/phase1/base_v2_native_seed17_20260819"
status_file="reports/phase1_base_v2_native_seed17_20260819.status"
mkdir -p "$out_dir"
: > "$status_file"

run_one() {
  local label="$1"
  local wz="$2"
  timeout 360s "$ISAAC_PY" legacy_zyb_check/evaluate_checkpoint_stability_test.py \
    --task ZYB-PhysicalSafeCommandBaseV2StudentLower-v0 \
    --checkpoint logs/rsl_rl/maniploco/2026-08-19_04-03-28_command_base_v2_resume100/model_99.pt \
    --num_envs 4 \
    --num_steps 180 \
    --seed 17 \
    --fixed_base_command "0.25,0,${wz}" \
    --out_csv "$out_dir/${label}_summary.csv" \
    --per_env_csv "$out_dir/${label}_per_env.csv" \
    --trace_csv "$out_dir/${label}_trace.csv" \
    --trace_all_envs \
    --compact_metrics \
    --headless \
    --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit \
    --kit_args "--enable omni.replicator.core --/app/hangDetector/enabled=0" \
    > "$out_dir/${label}.log" 2>&1
  local rc=$?
  printf '%s=%s\n' "$label" "$rc" >> "$status_file"
  return "$rc"
}

run_one turn_plus 0.1
plus_rc=$?
run_one turn_minus -0.1
minus_rc=$?

if [[ "$plus_rc" -eq 0 && "$minus_rc" -eq 0 ]]; then
  echo complete >> "$status_file"
else
  echo failed >> "$status_file"
fi
