# TANDEM-HRL frozen-base command regression

Date: 2026-08-19  
Seed: 42  
Environment count: 4  
Lower executor: frozen BASE_V2 model 99  
Upper action: 20 dimensions, all zeros; legacy wheel channels bypassed  
Wheel mapping: `[15, 16, 17, 18] = [FL, FR, RL, RR]`, physical signs `(1,1,1,1)`  
Physical changes: none in the experiment; the upper config was changed to reuse the already validated lower actuator/action contract.

## Causal A/B sequence

The first TANDEM upper configuration inherited the generic `ManipLoco` actuator
settings. A zero-action stand then reached actual wheel speeds of about
`7.83 rad/s`, tilt `0.320 rad`, and displacement `0.315--0.366 m`; the full
command bank reached roughly `7.5--8.4 rad/s`. This is a configuration
divergence and cannot be used to conclude that PPO is broken.

The temporary rear-sign A/B `(1,1,-1,-1)` reduced tilt in some cases but still
left actual wheel speed near `7--8 rad/s` and conflicted with the validated
BASE_V2 all-positive physical mapping. It was not promoted. Settling,
reference re-anchoring, and disabling body feedback also failed to remove the
generic-config instability. These branches are frozen.

The promoted integration candidate copies the validated lower actuator
envelope into both TANDEM skill configs and keeps the physical all-positive
wheel sign contract. This is a contract-consistency repair, not a parameter
sweep.

## Production regression

The command bank ran with no test-side overrides: stand, forward, positive yaw,
negative yaw, and forward-then-stop. All runs returned status 0, had zero
safety termination rows, and had finite state/target traces.

| Scenario | Displacement (m) | Max actual wheel (rad/s) | Max tilt (rad) | Heading integral (rad) | Longest >3 run | Decision |
|---|---:|---:|---:|---:|---:|---|
| stand | `0.021954--0.037187` | `2.095300` | `0.044544` | `-0.008504..0.004479` | `0` | pass |
| forward `vx=0.25` | `1.329609--1.333533` | `3.932688` | `0.035396` | `-0.002778..0.002854` | `13` | pass with speed caveat |
| turn `wz=+0.10` | `0.973224--0.983331` | `4.043001` | `0.040714` | `+0.033822..+0.038028` | `3` | correct direction, speed caveat |
| turn `wz=-0.10` | `0.961105--0.970542` | `3.276021` | `0.046805` | `-0.050298..-0.040173` | `4` | correct direction, speed caveat |
| stop release | `1.409299--1.424333` | `3.626187` | `0.040487` | `-0.011059..+0.004114` | `11` | drift `0.080802--0.084061 m`, speed caveat |

The regression therefore establishes a stable engineering integration candidate:
the platform stands, follows forward commands, turns in the requested
direction, and stops with bounded post-release drift. It does not close the
runbook final speed gate because actual wheel speed exceeds the 3 rad/s
working limit in motion scenarios. No effort, damping, friction, stiffness,
track-width, or gain sweep is authorized from this result.

## Contract smoke

The fixed-state bypass probe changed only the historical wheel channels from
zero to `(+100,-100,+100,-100)`. The pre-slew frozen-base target difference was
`0.000000000`; `policy_wheel_ignored_min=1.0`. The production smoke used 4 envs
and 60 steps, clipped requested `|vx|=0.181154`, `|wz|=0.303752` to
`0.181154`, `0.100000`, reached max target `2.267679`, and produced zero
non-finite/termination rows.

This proves the upper wheel bypass and command envelope wiring. It is not a
claim of learned upper navigation or grasp success.

Evidence: `production_contract_smoke.log`, `production_command_regression.log`,
`scripts/phase1_tandem_frozen_base_contract_smoke.py`,
`scripts/phase1_tandem_frozen_base_command_regression.py`,
`controllers/frozen_base_adapter.py`, and the TANDEM skill configs.
