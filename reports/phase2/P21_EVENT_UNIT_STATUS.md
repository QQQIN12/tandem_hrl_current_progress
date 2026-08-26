# P2.1 physical event unit-test status

Date: 2026-08-19

Run P2-07 used fixed seed 42, one environment, and 560 control steps. Evidence:

- `reports/phase2/current_reference_replay_20260819_1/summary.json`
- `reports/phase2/current_reference_replay_20260819_1/grasp_debug.csv`
- `reports/phase2_current_reference_replay_20260819_1.log`

The object was initialized once and was never attached, constrained, or
teleported. The base command was exactly zero.

| Metric | Result |
|---|---:|
| Passed environments | `1/1` |
| First bilateral step | `119` |
| First lift step | `139` |
| Maximum bilateral streak | `414` steps |
| Maximum lift | `0.0694788 m` |
| Final lift | `0.0693402 m` |
| Maximum object/gripper slip | `0.0189918 m` |
| Maximum base tilt | `0.0929723 rad` |
| Minimum support count | `4` |
| Logged rows / bilateral rows | `282 / 223` |
| Maximum left/right filtered force | `9.31410 / 1.30580 N` |

The force asymmetry is retained as evidence. The pass depends on bilateral
persistence, force-balance acquisition, retention, lift, slip, and support,
not on equal peak forces.

| Event | Positive evidence | Negative evidence | Status |
|---|---|---|---|
| Bilateral contact | P2-07 | P2-03/P2-04 single-finger and wrist contacts | `PASS_DIAGNOSTIC`; formal paired test pending |
| Secure grasp/retention | P2-07 retained for 414 bilateral steps | P2-05 closed gripper without bilateral retention | `PASS_DIAGNOSTIC`; production event tensor pending |
| Lift | P2-07 final lift `0.06934 m` | P2-01 no-contact object drift only `0.000517 m` | `PASS_DIAGNOSTIC`; formal paired test pending |
| Carry | No base transport performed | None | `OPEN` |
| Target support | None | None | `OPEN` |
| Release | None | None | `OPEN` |
| Settled | None | None | `OPEN` |
| Placement valid | None | None | `OPEN` |
| Drop | None | None | `OPEN` |
| Platform/finger collision | Raw contact probes exist, no event assertion | None | `OPEN` |

P2.1 is not complete and training remains disallowed. The next implementation
step was the production event-state module. P2-08 re-ran the same 560-step
physical calibration with that tracker and reported
`secure_memory=true`, `lift_memory=true`, while carry/release/settled/place/drop
remained false as expected for a static-base acquisition test.

Three target-support sensor layouts then exited during environment construction.
The control run without the added dynamic-object ContactSensor completed. See
`reports/phase2/EVENT_SCHEMA_BLOCKER.md`. Downstream support/release/settled
events are blocked and training remains disallowed; the active implementation
fails closed rather than substituting geometry-only placement.
