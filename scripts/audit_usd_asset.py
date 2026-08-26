#!/usr/bin/env python3
"""Emit a compact, deterministic structural audit of one USD robot asset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("asset", type=Path)
parser.add_argument("--out", type=Path)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app
print("AUDIT_STAGE app_ready", flush=True)

from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402
print("AUDIT_STAGE pxr_ready", flush=True)


def authored(attr):
    if not attr or not attr.HasAuthoredValueOpinion():
        return None
    value = attr.Get()
    if hasattr(value, "__iter__") and not isinstance(value, str):
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError):
            return str(value)
    return value


def main() -> None:
    print(f"AUDIT_STAGE opening={args.asset}", flush=True)
    stage = Usd.Stage.Open(str(args.asset.resolve()))
    if stage is None:
        raise RuntimeError(f"could not open USD: {args.asset}")

    bodies = []
    collisions = []
    joints = []
    articulation_roots = []
    authored_mass_sum = 0.0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots.append(path)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass_api = UsdPhysics.MassAPI(prim)
            mass = authored(mass_api.GetMassAttr())
            inertia = authored(mass_api.GetDiagonalInertiaAttr())
            center = authored(mass_api.GetCenterOfMassAttr())
            bodies.append({"path": path, "mass": mass, "inertia": inertia, "center_of_mass": center})
            if isinstance(mass, (int, float)):
                authored_mass_sum += float(mass)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collisions.append({"path": path, "type": prim.GetTypeName()})
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            item = {
                "path": path,
                "type": prim.GetTypeName(),
                "body0": [str(x) for x in joint.GetBody0Rel().GetTargets()],
                "body1": [str(x) for x in joint.GetBody1Rel().GetTargets()],
                "collision_enabled": authored(joint.GetCollisionEnabledAttr()),
            }
            if prim.IsA(UsdPhysics.RevoluteJoint):
                rev = UsdPhysics.RevoluteJoint(prim)
                item.update({
                    "axis": authored(rev.GetAxisAttr()),
                    "lower_limit": authored(rev.GetLowerLimitAttr()),
                    "upper_limit": authored(rev.GetUpperLimitAttr()),
                })
            joints.append(item)

    result = {
        "asset": str(args.asset.resolve()),
        "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None,
        "up_axis": UsdGeom.GetStageUpAxis(stage),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "articulation_roots": articulation_roots,
        "body_count": len(bodies),
        "joint_count": len(joints),
        "collision_prim_count": len(collisions),
        "authored_mass_sum_kg": authored_mass_sum,
        "bodies": bodies,
        "joints": joints,
        "collisions": collisions,
    }
    output = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
        print(f"AUDIT_STAGE wrote={args.out}", flush=True)
    else:
        print(output)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
