# Phase 2 event-schema resolution: platform-side contact route

Date: 2026-08-19

Status: the constructor blocker documented in `EVENT_SCHEMA_BLOCKER.md` is
resolved for source support, target support, release, settled, placement-valid,
and finger/platform collision events.

## Cause and selected route

Adding a ContactSensor directly to the dynamic `GraspObject` repeatedly stalled
scene construction. The runbook-approved alternative was implemented: fixed
source and target platform prims own filtered ContactSensors for
`GraspObject`, `Robot/link7`, and `Robot/link8`. No dynamic-object sensor was
reintroduced and no physical parameter was changed.

## Positive/negative contract test

The one-environment event unit test passed 11/11 checks:

1. source support positive;
2. source pose does not imply target support;
3. geometry above target without contact is negative;
4. release without target support is negative;
5. target support positive;
6. unarmed release is negative;
7. armed release positive;
8. settled positive;
9. placement-valid positive;
10. reset clears release;
11. reset clears placement-valid.

Evidence:
`reports/phase2/platform_side_event_unit_seed61_20260819_1/summary.json`.

The fixture writes object poses only to construct event positive and negative
states. Those writes are not policy actions and do not count as grasp or place
success. C1 still requires an actual rigid-body descend, release, support,
settle, and placement trajectory.

## Regression evidence

The learned C0 policy was rerun after platform-side sensors were enabled:

- seed 54: 32/32 secure, 32/32 lift, 32/32 retain, zero collision steps;
- seed 55: 32/32 secure, 32/32 lift, 31/32 retain, zero collision steps.

The sensor route therefore did not produce a visible C0 regression in the two
post-change confirmation seeds. Kit scene creation remained highly variable
(seed 55 retry: 165.704 s), which is recorded as infrastructure instability and
not converted into an algorithm result.

