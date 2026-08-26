# Phase 2 event-schema blocker

Date: 2026-08-19

## Blocked events

`target_support -> release -> settled -> placement_valid`, plus a direct
platform/finger collision assertion.

The bilateral-contact, secure-grasp, and lift events are not blocked. They run
on the existing finger-to-object filtered contact sensors and pass P2-08.

## Reproduction and repair cycles

| Run | Contact structure | Last valid marker | Result |
|---|---|---|---|
| `phase2_current_event_replay_20260819_1.log` | Added separate object-platform and finger-platform filtered sensors | `cfg_ready` | Environment did not construct; no Python traceback or physics rows |
| `phase2_current_event_replay_20260819_2.log` | Merged platform filters into the existing finger sensors; retained filtered object-platform sensor | `cfg_ready` | Same constructor-stage exit; status wrapper recorded 0 but no environment/result markers |
| `phase2_current_event_replay_20260819_3.log` | Replaced the filtered object sensor with one unfiltered net-contact sensor | `cfg_ready` | Same constructor-stage exit; no event data |
| `phase2_current_event_replay_20260819_4.log` | Removed the added object ContactSensor and kept the production secure/lift tracker | Complete 560-step replay | Status 0, environment constructed, fixed-basin pass 1/1 |

The controlled A/B isolates the added ContactSensor on the dynamic
`GraspObject` as causal within the tested scene configurations. The underlying
Isaac/PhysX mechanism is not yet proven; there is no Python exception to justify
a narrower root-cause claim.

No material, mass, inertia, actuator gain, force threshold, or PPO setting was
changed during these cycles.

## Safe current state

- The active scene has been restored to the last constructible sensor layout.
- `TANDEMGraspEventTracker` publishes `support_contact_available=false`.
- When support contact is unavailable, `target_support`, `release_event`,
  `settled`, and `placement_valid` remain false. They cannot become true from
  geometry alone.
- P2-08 proves that this guard does not break bilateral, secure, or lift events.

## Decision

`P2.1_DOWNSTREAM_EVENT_SCHEMA_BLOCKED`.

Large grasp/HRL training is prohibited while this blocker is active. The next
authorized structural routes are a platform-side contact view or a raw PhysX
pair-contact query that does not register a ContactSensor on the dynamic object.
Any resumed route must first run a one-environment constructor smoke, then
positive/negative support and release tests. Repeating the three layouts above
is prohibited.

This blocker does not invalidate the restricted chassis baseline or prevent
Phase 1 multi-seed/speed/load evaluation and read-only ATEC analysis.

