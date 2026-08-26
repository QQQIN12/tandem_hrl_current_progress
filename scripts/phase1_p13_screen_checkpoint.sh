#!/usr/bin/env bash
set -u
source /root/gpufree-data/tandem_hrl_workspace/project.env
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/scripts/rsl_rl:$PROJECT_ROOT/legacy_zyb_check:$PROJECT_ROOT"

scenario="${1:?scenario required}"
steps="${2:?num_steps required}"
task="${3:?task required}"
checkpoint="${4:?checkpoint required}"
label="${5:?output label required}"
prefix="reports/phase1/p13_${label}"
run_log="${prefix}.log"

timeout 300s "$ISAAC_PY" legacy_zyb_check/evaluate_checkpoint_stability_test.py \
  --task "$task" \
  --checkpoint "$checkpoint" \
  --num_envs 4 --num_steps "$steps" \
  --p13_scenario "$scenario" \
  --out_csv "${prefix}_summary.csv" \
  --per_env_csv "${prefix}_per_env.csv" \
  --trace_csv "${prefix}_trace.csv" \
  --trace_all_envs \
  --compact_metrics \
  --headless \
  --experience /workspace/isaaclab/apps/isaaclab.python.headless.kit \
  --kit_args "--enable omni.replicator.core --/app/hangDetector/enabled=0" \
  > "$run_log" 2>&1

status=$?
printf 'p13_scenario=%s\n' "$scenario" >> "$run_log"
printf 'p13_status=%s\n' "$status" >> "$run_log"
printf 'p13_scenario=%s status=%s\n' "$scenario" "$status"
exit "$status"
