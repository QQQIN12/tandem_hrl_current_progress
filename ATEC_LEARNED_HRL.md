# TANDEM learned-HRL ATEC mission suite

The final controller never advances a mission phase from a scripted state
threshold. PPO owns a 16-D hierarchy action:

- Task logits (4), Skill logits (6)
- continuous Task subgoal (2), Skill parameters (2)
- independent learned Task and Skill termination logits (2)

Each option has an independent semi-Markov dwell. A maximum dwell is only a
safety/liveness bound. The lower BASE_V2 executor consumes bounded `(vx, wz)`
intent; it owns actuator envelopes but cannot choose the mission phase.

## Missions

`mission_contract.py` defines four mission modes: single-object transport,
multi-object transport, ATEC Task A, and ATEC Task D. The transport modes adapt
the existing TACTIC object hierarchy; A and D use the same PPO hierarchy action
and frozen stable base boundary.

Task A curriculum starts with bounded forward route and heading errors, then
expands reset heading/lateral range, adds height-scan observations and mild
rough terrain, and finally uses the official-style route bank. Promotion gate:
75% route completion, 95% no-fall, 60% worst seed.

Task D curriculum starts with a 5 kg box on flat terrain, then increases box
mass and introduces pit/platform geometry. Its policy state adds relative box
bearing, distance, velocity and progress. Promotion gate: 70% full chain, 90%
contact, 80% sustained push, catastrophic tilt at most 5%.

Open-source analytic stage/command logic may supply PPO curriculum rewards or
teacher targets. It is not called to select or terminate final Task/Skill
options.

## Commands

Train Task A with `scripts/run_task_a_hrl_train100.sh`. Evaluate either mission
with `scripts/evaluate_learned_hrl_mission.py`, passing the registered task ID,
checkpoint, rollout length and output CSV.
