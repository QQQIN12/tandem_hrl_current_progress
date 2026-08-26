# B2-W terrain Skill transplant contract

## Decision

Port upstream training contracts, not isolated rewards or checkpoints.  A
source becomes an accepted Skill only after its platform mapping and outcome
gates pass on the official B2-W+Piper asset.

## Evidence classification

| Source | What is directly reusable | What is not established |
|---|---|---|
| Logic-TARS B2-W | 16D action ABI, FR/FL/RR/RL leg order, FL/FR/RL/RR wheel order, joint action scales, 50 Hz loop, flat PPO initialization | Stable Task-A stairs |
| DreamwaQ `highplatform` B2-W | 73D one-step proprioception, five-step history design, 16D wheel-leg control, asymmetric critic and mixed-terrain curriculum | Its B2-W task is commented out in `envs/__init__.py`, required DreamWaQ history/latent fields are absent from `B2WRoughCfg.env`, and no B2-W checkpoint is shipped; treat as reference code, not a verified policy |
| HIMLoco-for-Go2W | Active 16D task, 57D x 6 actor history, asymmetric critic with a 17 x 11 height scan, mixed slope/up/down-stair curriculum | Different Go2W asset and no shipped checkpoint |
| uw-himloco `high` | Success curriculum, permissive high-platform contact model, platform progress/mount rewards | Different pure-leg 12D robot and policy ABI |

## Architecture gate

- The active HIMLoco runner uses `HIMActorCritic` plus `HIMPPO`, not a plain
  history MLP. Its estimator maps six 57D frames to estimated base velocity
  and a 16D contrastive latent; HIMPPO trains that estimator from the next
  privileged observation.
- The temporary Isaac Lab 342D history-MLP task is an interface smoke adapter
  only. It is not eligible to become the accepted terrain Skill or to launch a
  long training run.
- Acceptance requires porting the estimator and its auxiliary update/storage
  path, then reproducing observation ordering, reward clipping, terrain and
  command curricula, PPO schedule, and the 50 Hz control loop before Task-A
  fine-tuning.
- Upstream policy/action order is FL, FR, RL, RR with each wheel interleaved.
  The accepted Logic-TARS flat checkpoint is FR, FL, RR, RL leg triplets
  followed by FL, FR, RL, RR wheels. The TANDEM official-B2-W manager is FR,
  FL, RR, RL for both legs and wheels. Both observation history and executed
  actions must use the explicit bidirectional permutation; equal tensor
  dimensions are not ABI compatibility.

## Official B2-W boundary

- Robot: official B2-W+Piper asset.
- Leg order: FR, FL, RR, RL; three joints per leg.
- Wheel order: FR, FL, RR, RL.
- Action: 12 joint-position residuals plus four wheel-velocity targets.
- Leg scale: hip 0.125; thigh/calf 0.25.
- Wheel scale: 5.0 for compatibility with the accepted flat Skills.
- Simulation/control: 0.005 s simulation step and decimation 4 (50 Hz).
- Wheel actuator: effort limit 20, simulation velocity limit 50,
  stiffness 0, damping 1.

Any change to this boundary creates a new policy contract and requires flat
regression before terrain training.

## Migration order

1. Reproduce the upstream observation history, asymmetric critic, terrain
   mixture, curriculum update, rewards, PPO schedule, and control loop as one
   named source contract.
2. Apply only the explicit B2-W asset/name/safety mapping above.
3. Pass environment and tensor-shape smoke tests.
4. Train from the accepted Forward actor where tensor overlap is exact; new
   history/perception columns start neutral.
5. Evaluate first-riser ascent, sustained traversal, falls, tilt, lateral
   departure, and measured wheel-speed tails on multiple initial-condition
   seeds.  Reward alone is not an acceptance criterion.
6. Only then publish the checkpoint as `slope` or `stairs` in the six-Skill
   manifest and connect it to the learned HRL upper policy.

## Current fallback experiment

`TANDEM-HRL-ATEC-TaskA-OfficialB2W-FullScanStairsEasyCurriculumSkill-v0`
is a 243D full-scan actor environment.  It has passed a two-iteration,
32-environment creation/training smoke test with 53D-to-243D partial
initialization, but it has not passed a terrain outcome gate and is not an
accepted Skill.

The estimator-based adapter now passes a two-iteration, 32-environment runtime
smoke with actor342/critic262/action16. The ported HIMPPO auxiliary losses are
active (`him_estimation` 0.4578 to 0.4406; `him_swap` 0.1069 to 0.1064), and the
53D flat actor maps into the 76D HIM actor input without tensor mismatch. This
is architecture evidence only: mean clipped reward still rounds to zero, so no
long run or Skill acceptance is authorized until the source terrain/command
curriculum and a non-zero learning-signal gate pass.

The first 20-iteration transfer run dated `2026-08-21_21-46-16` is rejected.
Its return rose from 0.04 to 1.95, but deterministic first-step evaluation was
0/128 with only 0.0325 m mean progress. Runtime inspection proved that the
legacy `ManipLoco` post-init had silently rewritten same-named source rewards
(including `action_rate=-0.01` to `+0.6`). Source reward terms are now rebuilt
after all parent adapters, so stale naming cannot survive into the new task.

With exact source rewards restored, the B2-W+Piper lower-body torque term was
measured at -0.444 versus +0.030 combined velocity tracking credit. The strict
source task retains `torques=-5e-4`; the separately named B2-W transfer task
uses an explicit load-normalized `-1e-5` adapter. Its two-iteration smoke
restored non-zero learning signal (mean reward 0.03 then 0.06) with zero bad
contacts. This adapter must still pass deterministic terrain outcomes.

## 2026-08-21 ABI and curriculum evidence

- A wheel-order audit found that the first HIMLoco transplant swapped every
  accepted flat wheel observation, previous action, and output pair. The shared
  mapping now names the accepted checkpoint ABI explicitly. A 4096-sample
  float64 network equivalence test passes with maximum action error
  `1.77635684e-14`.
- The B2-W warm-start adapter now preserves the accepted flat action contract:
  hip scale 0.125, other leg scale 0.25, wheel scale 5, and policy-coordinate
  wheel clip +/-1.5 (target ceiling +/-7.5 rad/s). The exact HIMLoco audit task
  remains separately named with source leg scale 0.25 and wheel scale 2.5.
- Correcting the ABI improved the untrained Task-A approach progress from
  0.0395 m to 0.0719 m, but it did not create stair ascent. The corrected
  fixed-first-riser 30-iteration checkpoint is rejected: deterministic
  0/128, progress 0.0560 m, height gain 0.
- Restoring the upstream mixed-terrain curriculum and specializing only the
  command domain to a learned `ForwardTerrain` Skill improved Task-A approach
  progress to 0.1296 m with 0/128 falls, but still produced 0/128 first-riser
  passes. On the source mixture it traveled about 3.03 m on average. Failures
  were concentrated in terrain columns 11--14, exactly the four regular-stair
  columns implied by the 0.20 source proportion (42/200 total failures).
- The regular-stair columns reached roughly 0.29 m height before later failure,
  while the seven inverted-stair columns made about 1.15 m progress with no
  height gain. A dedicated inverted-stair 30-iteration stage demoted entirely
  to curriculum level 0 and converged to survival; its Task-A gate remained
  0/128, progress 0.1130 m, height gain 0. It is rejected.

These results support the staged transplant design but disprove the assumption
that the upstream positive-clipped reward and terrain curriculum alone prevent
a stationary local optimum after B2-W warm-start. No current HIMLoco terrain
checkpoint is eligible for the six-Skill manifest.
