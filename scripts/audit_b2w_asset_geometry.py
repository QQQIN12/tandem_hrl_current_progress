"""Read-only geometry/joint audit for the official ATEC B2-W+Piper USD."""

from __future__ import annotations

import argparse
import json

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("usd")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

stage = Usd.Stage.Open(args.usd)
if stage is None:
    raise RuntimeError(f"cannot open {args.usd}")

report = {"wheel_geometry": [], "leg_joints": [], "wheel_joints": []}
for prim in stage.Traverse():
    path = str(prim.GetPath())
    name = prim.GetName()
    lower_path = path.lower()
    if "foot" in lower_path and prim.HasAPI(UsdPhysics.CollisionAPI):
        row = {"path": path, "type": prim.GetTypeName()}
        if prim.IsA(UsdGeom.Cylinder):
            geom = UsdGeom.Cylinder(prim)
            row.update(
                radius=geom.GetRadiusAttr().Get(),
                height=geom.GetHeightAttr().Get(),
                axis=geom.GetAxisAttr().Get(),
            )
        elif prim.IsA(UsdGeom.Sphere):
            row["radius"] = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        elif prim.IsA(UsdGeom.Capsule):
            geom = UsdGeom.Capsule(prim)
            row.update(
                radius=geom.GetRadiusAttr().Get(),
                height=geom.GetHeightAttr().Get(),
                axis=geom.GetAxisAttr().Get(),
            )
        report["wheel_geometry"].append(row)
    if prim.IsA(UsdPhysics.RevoluteJoint):
        joint = UsdPhysics.RevoluteJoint(prim)
        row = {
            "path": path,
            "axis": joint.GetAxisAttr().Get(),
            "lower_deg": joint.GetLowerLimitAttr().Get(),
            "upper_deg": joint.GetUpperLimitAttr().Get(),
            "body0": [str(x) for x in joint.GetBody0Rel().GetTargets()],
            "body1": [str(x) for x in joint.GetBody1Rel().GetTargets()],
        }
        if name.endswith("foot_joint"):
            report["wheel_joints"].append(row)
        elif any(token in name for token in ("hip_joint", "thigh_joint", "calf_joint")):
            report["leg_joints"].append(row)

print(json.dumps(report, indent=2, default=str))
app.close()
