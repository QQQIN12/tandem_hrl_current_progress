from isaaclab.app import AppLauncher


simulation_app = AppLauncher(headless=True).app

from pxr import Usd, UsdPhysics


path = (
    "/root/gpufree-data/tandem_hrl_workspace/external_references/external/"
    "atec_robot_model/robot/b2w/b2w_piper.usda"
)
stage = Usd.Stage.Open(path)
for prim in stage.Traverse():
    if not prim.IsA(UsdPhysics.RevoluteJoint):
        continue
    joint = UsdPhysics.RevoluteJoint(prim)
    name = prim.GetName()
    body0 = joint.GetBody0Rel().GetTargets()
    body1 = joint.GetBody1Rel().GetTargets()
    searchable = f"{prim.GetPath()} {body0} {body1}".lower()
    if "foot" not in searchable and "wheel" not in searchable:
        continue
    print(
        name,
        "axis=", joint.GetAxisAttr().Get(),
        "body0=", body0,
        "body1=", body1,
        "localRot0=", joint.GetLocalRot0Attr().Get(),
        "localRot1=", joint.GetLocalRot1Attr().Get(),
    )

simulation_app.close()
