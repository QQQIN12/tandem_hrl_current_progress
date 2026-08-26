#!/usr/bin/env python3
"""Report robot USD structure and authored physics metadata without modifying it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

_APP = AppLauncher(headless=True).app

from pxr import Usd, UsdGeom, UsdPhysics


def _value(attr):
    if not attr or not attr.HasAuthoredValueOpinion():
        return None
    value = attr.Get()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return [float(value[index]) for index in range(len(value))]
    except (TypeError, AttributeError):
        return str(value)


def audit(path: str) -> dict:
    stage = Usd.Stage.Open(path)
    if stage is None:
        raise RuntimeError(f"Unable to open USD: {path}")

    bodies = []
    joints = []
    collisions = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass_api = UsdPhysics.MassAPI(prim)
            bodies.append(
                {
                    "path": str(prim.GetPath()),
                    "mass": _value(mass_api.GetMassAttr()),
                    "center_of_mass": _value(mass_api.GetCenterOfMassAttr()),
                    "diagonal_inertia": _value(mass_api.GetDiagonalInertiaAttr()),
                }
            )
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            entry = {
                "name": prim.GetName(),
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
                "body0": [str(v) for v in joint.GetBody0Rel().GetTargets()],
                "body1": [str(v) for v in joint.GetBody1Rel().GetTargets()],
                "collision_enabled": _value(joint.GetCollisionEnabledAttr()),
            }
            if prim.IsA(UsdPhysics.RevoluteJoint):
                rev = UsdPhysics.RevoluteJoint(prim)
                entry.update(
                    axis=_value(rev.GetAxisAttr()),
                    lower_limit=_value(rev.GetLowerLimitAttr()),
                    upper_limit=_value(rev.GetUpperLimitAttr()),
                )
            joints.append(entry)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collision = UsdPhysics.CollisionAPI(prim)
            collisions.append(
                {
                    "path": str(prim.GetPath()),
                    "type": prim.GetTypeName(),
                    "enabled": _value(collision.GetCollisionEnabledAttr()),
                }
            )

    authored_masses = [b["mass"] for b in bodies if isinstance(b["mass"], (int, float))]
    return {
        "asset": str(Path(path).resolve()),
        "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None,
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "up_axis": UsdGeom.GetStageUpAxis(stage),
        "body_count": len(bodies),
        "joint_count": len(joints),
        "collision_count": len(collisions),
        "authored_mass_count": len(authored_masses),
        "authored_mass_sum": sum(authored_masses),
        "bodies": bodies,
        "joints": joints,
        "collisions": collisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", nargs="+")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = [audit(path) for path in args.assets]
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
    _APP.close()
