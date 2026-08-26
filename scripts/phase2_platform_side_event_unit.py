"""Platform-side contact/event unit test; object poses are test fixtures only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("PHASE2_PLATFORM_EVENT_MARKER app_ready", flush=True)

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (  # noqa: E402
    TANDEMGraspEventTracker,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.scene_cfg import (  # noqa: E402
    MAIN_OBJECT_SIZE_M,
    SOURCE_PLATFORM_POSITION,
    SOURCE_PLATFORM_SIZE,
    TARGET_PLATFORM_POSITION,
    TARGET_PLATFORM_SIZE,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.stationary_grasp_env_cfg import (  # noqa: E402
    TANDEMResidualStationaryGraspEnvCfg,
)


def platform_object_pose(env, position, size, extra_z: float = 0.0):
    local = torch.tensor(position, device=env.device).view(1, 3)
    local[:, 2] += 0.5 * float(size[2]) + 0.5 * float(MAIN_OBJECT_SIZE_M[2])
    local[:, 2] += float(extra_z)
    world = env.scene.env_origins + local
    quat = world.new_tensor((1.0, 0.0, 0.0, 0.0)).view(1, 4)
    return torch.cat((world, quat), dim=1)


def set_object(env, pose):
    obj = env.scene["grasp_object"]
    obj.write_root_pose_to_sim(pose)
    obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device))


cfg = TANDEMResidualStationaryGraspEnvCfg()
cfg.scene.num_envs = 1
cfg.scene.env_spacing = 4.0
cfg.scene.replicate_physics = True
cfg.episode_length_s = 30.0
cfg.seed = 61
env = ManagerBasedRLEnv(cfg=cfg)
print("PHASE2_PLATFORM_EVENT_MARKER env_constructed", flush=True)

try:
    env.reset()
    actions = torch.zeros(1, 7, device=env.device)
    tracker = TANDEMGraspEventTracker(env)
    for _ in range(20):
        env.step(actions)
    tracker.reset()
    tracker.update()
    source_positive = bool(tracker.source_support[0].item())
    source_target_negative = not bool(tracker.target_support[0].item())

    # Geometry-only target fixture above the platform must not count as support.
    high_pose = platform_object_pose(
        env, TARGET_PLATFORM_POSITION, TARGET_PLATFORM_SIZE, extra_z=0.12
    )
    set_object(env, high_pose)
    env.step(actions)
    tracker.reset()
    tracker.release_armed.fill_(True)
    env.tandem_gripper_closure.zero_()
    tracker.update(release_requested=torch.ones(1, dtype=torch.bool, device=env.device))
    target_no_contact_negative = not bool(tracker.target_support[0].item())
    release_without_support_negative = not bool(tracker.release_event[0].item())

    # Place the dynamic object on the target as a unit-test fixture and let it settle.
    target_pose = platform_object_pose(
        env, TARGET_PLATFORM_POSITION, TARGET_PLATFORM_SIZE
    )
    set_object(env, target_pose)
    for _ in range(30):
        env.step(actions)
    tracker.reset()
    env.tandem_gripper_closure.zero_()
    tracker.update(release_requested=torch.ones(1, dtype=torch.bool, device=env.device))
    target_positive = bool(tracker.target_support[0].item())
    release_unarmed_negative = not bool(tracker.release_event[0].item())

    tracker.release_armed.fill_(True)
    env.tandem_gripper_closure.zero_()
    tracker.update(release_requested=torch.ones(1, dtype=torch.bool, device=env.device))
    release_positive = bool(tracker.release_event[0].item())
    for _ in range(20):
        env.step(actions)
        env.tandem_gripper_closure.zero_()
        tracker.update(
            release_requested=torch.ones(1, dtype=torch.bool, device=env.device)
        )
    settled_positive = bool(tracker.settled[0].item())
    placement_positive = bool(tracker.placement_valid[0].item())

    # Reset on the target cannot manufacture release or placement success.
    tracker.reset()
    env.tandem_gripper_closure.zero_()
    tracker.update(release_requested=torch.ones(1, dtype=torch.bool, device=env.device))
    reset_release_negative = not bool(tracker.release_event[0].item())
    reset_placement_negative = not bool(tracker.placement_valid[0].item())

    checks = {
        "source_support_positive": source_positive,
        "source_pose_target_support_negative": source_target_negative,
        "target_geometry_without_contact_negative": target_no_contact_negative,
        "release_without_support_negative": release_without_support_negative,
        "target_support_positive": target_positive,
        "release_unarmed_negative": release_unarmed_negative,
        "release_positive": release_positive,
        "settled_positive": settled_positive,
        "placement_valid_positive": placement_positive,
        "reset_release_negative": reset_release_negative,
        "reset_placement_negative": reset_placement_negative,
    }
    summary = {
        "status": "complete" if all(checks.values()) else "failed",
        "test_kind": "platform_side_contact_positive_negative_event_unit",
        "test_fixture_pose_writes": True,
        "pose_writes_are_policy_actions": False,
        "support_contact_available": bool(
            tracker.support_contact_available[0].item()
        ),
        "checks": checks,
        "physics_parameter_sweep": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "PHASE2_PLATFORM_EVENT status="
        f"{0 if all(checks.values()) else 1} checks={checks}",
        flush=True,
    )
    if not all(checks.values()):
        raise AssertionError(f"Platform-side event checks failed: {checks}")
finally:
    env.close()
    app.close()
