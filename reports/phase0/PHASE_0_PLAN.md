# Phase 0 Plan

## Scope

Migration and evidence only: establish the data-disk workspace, restore only the core LFS assets, validate the runtime contract, reproduce the stable lower-body anchor, and spot-check HRL event fields. No new training and no yaw/PPO tuning.

## Executed checks

1. Core path, USD, checkpoint, LFS, editable-install, and runtime audit.
2. Headless Isaac Lab import smoke using the full experience so Kit registers `omni.replicator.core` normally.
3. `P0-SMOKE-BASE`: `ZYB-PhysicalSafeLower-v0`, 4 env, 300 steps, zero actions, low-speed command grid.
4. `P0-SMOKE-HRL-EVENT`: `TACTIC-HRL-Unified-v0`, 2 env, 30 reset/step iterations, field presence and finite-output check.

## Exit criteria

- Stable anchor reproducible without safety failure.
- Required wheel/torque/contact/termination fields present.
- HRL event fields present after path migration.
- Known weak yaw is preserved as a boundary, not misclassified as migration failure.
- All artifacts are on the data disk and no new model is trained.
