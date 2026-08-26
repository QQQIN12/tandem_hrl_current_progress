# Phase 2 grasp asset inventory

Date: 2026-08-19

This inventory is the P2.0a recovery record. It establishes that the current
TANDEM workspace can run physical grasp event tests. It is not evidence of a
trained grasp-policy success rate or of the complete transport chain.

## Active current-workspace assets

| Item | Active source | Contract/status |
|---|---|---|
| Robot USD | `source/quadruped_arm/quadruped_arm/tasks/manager_based/robots/assets/quadruped_arm_V3_tandem_inertia.usd` | Current TANDEM private B2W + Piper + two-finger asset; shared source USD is not overwritten |
| Robot config | `source/quadruped_arm/quadruped_arm/tasks/manager_based/robots/robot_cfg.py` | Arm joints `joint1..joint6`; gripper joints `joint7/joint8`; finger bodies `link7/link8`; wrist body `link6` |
| Physical scene | `source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/scene_cfg.py` | Dynamic cuboid object, kinematic source/target platforms, filtered object-contact sensors |
| Physical contract | `source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/physics_contract.py` | Existing versioned contract; no values were changed for P2-07 |
| Reset/material events | `source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/event_cfg.py` | Natural object reset, collision-free base reset, fixed wheel/finger material events |
| Scene probe config | `source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/physical_scene_env_cfg.py` | Diagnostic environment; automatic arm IK disabled |
| Grasp-skill action variant | `source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/grasp_skill_env_cfg.py` | External base command plus gripper action; internal arm IK; separate from the 2-D navigation checkpoint layout |
| Gripper action | `source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/mdp/gripper_actions.py` | Normalized `-1=open`, `+1=close`; joint targets only; no object attachment or success inference |
| Physical event tracker | `source/quadruped_arm/quadruped_arm/tasks/manager_based/TANDEM_HRL/mdp/grasp_events.py` | Bilateral/secure/lift tracking is runtime-validated; downstream support events fail closed while platform contact is unavailable |

The current object contract is size `(0.092, 0.038, 0.078) m`, mass
`0.044 kg`, and dynamic rigid-body motion. Contact sensors for `link7`, `link8`,
and `link6` are filtered to `{ENV_REGEX_NS}/GraspObject`. The two finger sensors
use a `0.20 N` force threshold.

## Read-only reference source

The historical reference is present at
`reference_server_data/zyb_real_grasp_8417524/`. It provides
`README_REAL_GRASP.md`, the old configuration source, and
`scripts/zyb_real_grasp/probe_grasp_calibration.py`. The old package remains
read-only and was not copied over the active `source/` tree. No historical
checkpoint was loaded.

Only arm/gripper keyframes, the finger-pad convention, closed-loop Cartesian
alignment, contact retention state machine, and event measurements were reused.
The adapted probe is `scripts/phase2_tandem_grasp_reference_replay.py`. It
imports the active TANDEM scene and physical contract, fixes base command and
learned residual authority to zero, and offers no physical-parameter override.

## P2.0a decision

`PASS_FOR_EVENT_TESTING`, with these boundaries:

- P2-07 proves that the current asset can produce bilateral contact, retained
  grasp, and lift without adhesion, teleport, fixed joints, or hidden
  constraints.
- Release, target support, settled placement, drop, and complete event-schema
  positive/negative tests are blocked by `EVENT_SCHEMA_BLOCKER.md`.
- The simulation finger material is not a real-hardware calibration.
- No grasp-policy, navigation-plus-grasp, or full-chain success rate is yet
  established.
