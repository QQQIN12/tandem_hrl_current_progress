# B2-W+Piper canonical asset decision

## Decision

The production robot remains the official ATEC2026 `b2w_piper.usda`.  The
three candidates must not be blended at USD level.  Source-policy differences
are represented by explicit compatibility profiles, while geometry, mass,
inertia, collision geometry, joint axes, and joint topology stay official.

## Evidence

| Candidate | Evidence-backed role | Rejected use |
|---|---|---|
| Current TANDEM asset | Already loads the official ATEC B2-W+Piper USD and matches the official actuator configuration | Not an independent third dynamics authority |
| ATEC2026 official asset | Sole competition geometry/dynamics and joint-ABI authority: 27 rigid bodies, 26 authored joints (24 simulated DOFs), 23 collision prims, 87.08984375512227 kg authored mass | No rejection; this is the canonical target |
| `yibozhou0505/quadruped_arm` | Reference for task/environment organization only | Its custom `joint1..joint8` arm ABI, Franka-labelled gains, `TODO` B2-W parameters, and unavailable `B2W_fixed_wheel.usd` are not authoritative for B2-W+Piper |
| `unitree_rl_mjlab` B2-W | Policy-source ABI and locomotion/PPO reference | Its bare B2-W MJCF has no Piper, different per-link mass/inertia and wheel contact model; the 20 kg stair checkpoint is especially not the official robot dynamics |

The public MJCF bare B2-W has about 87.170292 kg total mass, close to the
official B2-W+Piper total only by coincidence.  Its base is 40.8426 kg and each
leg/wheel chain is about 11.581923 kg.  In the official B2-W+Piper USD the base
is 40.0894966 kg, each leg/wheel chain about 10.5826 kg, and the Piper links
supply the remaining mass.  Similar total mass therefore does not imply
equivalent dynamics.

## Canonical contract

- Official joint names: 12 B2 leg joints, four `*_foot_joint` wheels, eight
  `arm_joint1..8` Piper joints.
- Official spawn for Task A: z = 0.78 m.
- Official actuator baseline: hip/thigh 160/5, calf 160/5, wheels 0/1, Piper
  80/4 stiffness/damping, with the official effort and velocity limits.
- Public-policy adapters may change only initial posture, actuator gains,
  action scaling/clipping, observation/action ordering, and control frequency.
- They may not change official mass, inertia, collision geometry, axes, or
  topology and may never be labelled as the canonical robot asset.

## Consequence for Task A

The 0--2 cm transfer success and 3 cm failure occur on the same official
asset, so the asset alone is not a complete explanation.  However, direct
public-checkpoint transfer is not an apples-to-apples baseline because its
source dynamics differ.  Continue with gradual PPO adaptation on the official
asset and deterministic promotion gates; do not train the final Task-A Skill
on a blended source-dynamics robot.

## 2026-08-24 interface and geometry gates

- The official wheel centre settles at about 0.116 m above flat ground; the
  public MJCF cylinder radius is 0.113 m.  The roughly 3 mm difference is not
  the observed 3 cm rough-terrain bottleneck.
- The public MJCF base frame and official USD root frame differ by about
  0.20 m.  Applying this only to the 242-D height-scan observation adapter
  increased deterministic 2.5 cm route progress from 1.142 m to 4.892 m.
  This adapter is therefore part of the policy ABI, not an asset edit.
- The official demo Piper pose `[0, 1.2, -1.5, 0, 1.2, 0, 0.035, -0.035]`
  changed 3 cm progress only from 1.683 m to 1.693 m.  It remains a diagnostic
  profile and is not the canonical default.
- The public rough checkpoint reached only 0.959 m from the flat-to-rough
  transition and 1.581 m when started inside rough terrain.  It is a useful
  initialization candidate for a dedicated learned RoughForward Skill, not a
  qualified drop-in replacement.

The resulting "new asset" is consequently a versioned asset package rather
than a fourth geometry file: official USD plus a strict invariant contract,
an official baseline actuator profile, and separately named source-policy
compatibility profiles whose non-geometric differences are testable and
reversible.
