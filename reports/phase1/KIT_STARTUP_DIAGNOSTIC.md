# Kit startup diagnostic and local-asset repair

Date: 2026-08-19 (Asia/Shanghai)

## Hypothesis

The recurring `status=124` is caused by a remote scene asset being resolved
during headless startup, not by the lower PPO policy or the robot dynamics.
The test is considered discriminating only if the control task, checkpoint,
command bank, seed, and horizon remain fixed and only scene visual assets
change.

## Before repair

`command_base_v2_final_eval` used the BASE_V2 `model_99` checkpoint, 4 envs,
the fixed `vx={-0.25,+0.25}`, `wz={-0.10,+0.10}` bank, and 300 steps with a
300-second timeout. Kit reached `Simulation App Startup Complete`, but the
IsaacLab log then stopped at terrain/scene loading. The Kit log shows an
Omniverse HTTP/S3 provider opening:

`https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Environments/Grid/default_environment.usd`

The remote asset opened only around the timeout boundary; the process closed
with status 124 and produced no control CSV. No `zenity` string was found in
the inspected IsaacLab/Kit logs. This is therefore recorded as a network
asset-resolution stall, not a zenity or PPO diagnosis.

## Repair

`maniploco_env_cfg.py` now uses a local `PreviewSurfaceCfg` for the plane and a
color-only local `DomeLightCfg`. The previous Nucleus Mdl/HDR references were
removed from this control-test scene. Collision geometry, friction,
actuator/effort settings, observations, policy checkpoint, and command logic
were not changed.

## Verification

| Test | Env/steps | Evaluator elapsed | Status | CSV | Remote URL hit |
|---|---:|---:|---:|---|---|
| local-asset smoke | 4/30 | 4.359 s | 0 | present | none |
| BASE_V2 final current contract | 4/300 | 40.832 s | 0 | present | none |
| BASE_V2 zero-command stand | 4/300 | 42.454 s | 0 | present | none |

The smoke log reports scene creation `2.481741 s` and simulation start
`2.445965 s`. The final and standing runs both completed the environment loop
and wrote per-env and trace CSVs. The old `status=124` artifact remains
preserved as the pre-repair control, not overwritten or reinterpreted.

## Decision

The startup blocker is reduced to a documented runtime configuration issue
for this task. Keep the local-asset scene configuration for headless control
and HRL evaluation. Do not spend further time on repeated identical Kit
starts or on physical-parameter changes for this symptom; only reopen the
runtime investigation if a later run again shows a local-asset-independent
stall.
