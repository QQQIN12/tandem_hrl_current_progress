# Phase 2 grasp frame and unit contract

Date: 2026-08-19

## Units

| Quantity | Unit |
|---|---|
| Position, size, lift, slip | metre |
| Joint angle and base yaw/tilt | radian |
| Linear/angular command | metre/second, radian/second |
| Contact force | newton |
| Joint torque | newton-metre |

No millimetre or degree values enter the current probe.

## Frames and initial state

- Isaac world positions are environment-local constants plus
  `env.scene.env_origins`.
- Source platform centre: `(-0.40, 0.00, 0.70) m`; size:
  `(0.16, 0.11, 0.06) m`.
- Object start centre: `(-0.40, 0.00, 0.769) m` before adding the environment
  origin. This is platform top plus half the object height.
- Fixed-basin robot root: `(-0.044, -0.034, 0.54) m`, yaw `-0.055 rad`, plus
  only the documented lateral environment jitter.
- The reference controller evaluates each finger pad at the corresponding
  `link7/link8` body pose plus the body-local point
  `(0.0, -0.03825, 0.01325) m`, rotated into world coordinates.
- Object-to-gripper slip is the change in world-frame
  `object_position - mean(finger_pad_positions)` after retention acquisition.

The object root pose is written once at reset to create the deterministic
calibration basin. After reset, the controller writes only robot joint targets;
the object remains a dynamic rigid body under contact and gravity.

## Joint and action directions

- Arm order is `joint1, joint2, joint3, joint4, joint5, joint6`, in radians.
- Open gripper targets are positive `joint7` and negative `joint8`, near
  `(+0.033, -0.033) rad`; closing moves both values toward zero.
- In `TANDEMGripperAction`, normalized `-1` means open and `+1` means close.
- P2-07 uses direct actuator-side joint targets and is a privileged fixed-basin
  teacher/calibration, not a deployable policy.
- Base command ranges and leg/wheel policy residual authority are zero during
  this isolated grasp test.

## Event measurements used by P2-07

| Measurement | Definition |
|---|---|
| Finger contact | Filtered object-contact force at least `0.20 N` |
| Bilateral contact | Both finger conditions true in the same step |
| First bilateral event | Bilateral contact for 3 consecutive steps |
| Retention acquisition | Bilateral streak at least 8, force balance at least `0.25`, alignment error at most `0.040 m` |
| Lift | Object centre at least `0.020 m` above reset height while bilateral contact is true |
| Calibration hold gate | Bilateral streak at least 12, final lift at least `0.020 m`, maximum slip at most `0.045 m`, tilt at most `0.45 rad`, at least two supports |

These are calibration measurements, not yet the complete production event
schema. Carry, target support, release, settled, placement-valid, drop, and
platform/finger-collision events still require explicit positive and negative
unit tests before training.

