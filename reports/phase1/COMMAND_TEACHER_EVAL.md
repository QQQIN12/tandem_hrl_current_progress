# Command-teacher lower-body evaluation

Date: 2026-08-19 (Asia/Shanghai)

## Test record

| Item | Value |
|---|---|
| Task | `ZYB-PhysicalSafeCommandTeacherLower-v0` |
| Checkpoint | `logs/rsl_rl/maniploco/2026-08-18_09-08-24_wheel_only_signfix_gain8_damp6_teacher_model100/model_25.pt` |
| Policy mode | `--zero_actions` |
| Environments / steps | 4 / 300 |
| Command grid | `vx=(-0.25,+0.25)`, `wz=(-0.10,+0.10)`, 2 x 2 |
| Simulation step | 0.03333333333333333 s |
| Scene creation / sim start | 137.889406 s / 3.295047 s |
| Rollout elapsed | 32.33 s |
| Exit | 0 |
| Kit path | `isaaclab.python.headless.kit`, replicator enabled, hang detector disabled |

Artifacts:

- `reports/phase1/command_teacher_gain8_eval.log`
- `reports/phase1/command_teacher_gain8_summary.csv`
- `reports/phase1/command_teacher_gain8_per_env.csv`
- `reports/phase1/command_teacher_gain8_trace.csv`

## Results

The grid order is inferred from the wheel target pattern and is consistent
with the requested 2 x 2 command grid. Values below are per-environment means
from `command_teacher_gain8_per_env.csv`.

| env | inferred `(vx,wz)` | mean `base_wz` | mean left target | mean right target | mean left actual | mean right actual | mean `|wz|/|cmd|` | bad/tilt/low/failure |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0 | `(-0.25,-0.10)` | +0.001233 | -0.5607 | -2.8924 | -0.9875 | -1.8422 | 0.0123 | 0/0/0/0 |
| 1 | `(-0.25,+0.10)` | -0.000666 | -2.8924 | -0.5610 | -1.8086 | -1.0320 | 0.0067 | 0/0/0/0 |
| 2 | `(+0.25,-0.10)` | -0.002789 | +2.8924 | +0.5605 | +1.9218 | +1.1632 | 0.0279 | 0/0/0/0 |
| 3 | `(+0.25,+0.10)` | +0.002071 | +0.5597 | +2.8924 | +1.0868 | +1.9775 | 0.0207 | 0/0/0/0 |

The command teacher residual was exactly zero in all four wheel channels.
The target differential therefore existed, but body yaw remained near zero;
the absolute yaw tracking error was approximately 0.0972--0.1012 rad/s.
Targets stayed below the inherited 3 rad/s reference envelope; this test did
not change USD, actuator effort, actuator velocity limit, damping, friction,
or stiffness.

## Decision

`SAFE_AUTHORITY_PROVIDER`: **FAIL for authority, PASS for safety envelope**.

This is not evidence that PPO is defective. It is a controlled counterexample
to the assumption that a frozen four-leg stance plus differential wheel
feed-forward is sufficient for this articulated platform. The action contract
needs lower-body leg--wheel coordination. The next registered candidate is
`ZYB-PhysicalSafeCommandJointStudentLower-v0`: upper/task layers remain
frozen, the command teacher remains the nominal wheel target, and PPO is
allowed to learn the existing 12-leg + 4-wheel lower action contract with
bounded residuals. No physical parameter sweep is authorized by this result.

## Launch issue record

Attempt 1 exited before Kit initialization with
`ModuleNotFoundError: No module named 'cli_args'`. The launcher was missing
`$PROJECT_ROOT/scripts/rsl_rl` in `PYTHONPATH`; the command was corrected and
rerun once. This was an entry-point failure, not a control result.
