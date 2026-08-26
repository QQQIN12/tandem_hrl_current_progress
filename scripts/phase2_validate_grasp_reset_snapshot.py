"""Validate a C0-derived grasp-reset fixture for runbook P2-SO-C1.

The fixture is reconstructed from a snapshot recorded at a true secure/lift
handoff.  The object is written once at reset in the same robot-root-relative
pose; it remains a dynamic rigid body thereafter.  A hold phase must recreate
bilateral secure contact.  A subsequent physical open-gripper negative control
must release the object and let it descend, excluding hidden attachment or
adhesion as the explanation for the hold result.

This is reset-curriculum validation, not a learned-policy or placement result.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--hold_steps", type=int, default=90)
parser.add_argument("--open_steps", type=int, default=60)
parser.add_argument("--seed", type=int, default=81)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("PHASE2_GRASP_RESET_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (  # noqa: E402
    TANDEMGraspEventTracker,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.gripper_actions import (  # noqa: E402
    TANDEMGripperAction,
)


SNAPSHOT_ROOT = (
    -0.07504852861166,
    -0.029101470485329628,
    0.4648195207118988,
    0.9992600679397583,
    -0.0037987774703651667,
    0.02776569314301014,
    -0.02634468674659729,
)
SNAPSHOT_ARM = (
    0.18182969093322754,
    0.060447730123996735,
    -0.16221418976783752,
    -0.4481600224971771,
    0.47896885871887207,
    1.051141381263733,
)
SNAPSHOT_FINGERS = (0.021914713084697723, -0.01606983318924904)
SNAPSHOT_OBJECT_POSITION = (
    -0.4300658106803894,
    0.01216363999992609,
    0.7898164391517639,
)
SNAPSHOT_OBJECT_QUATERNION = (
    0.9514074921607971,
    -0.2943119704723358,
    0.005560349673032761,
    -0.09040530771017075,
)
ARM_SCALES = (0.8, 1.5, 0.8, 1.5, 1.6, 0.8)


class SnapshotGripperAction(TANDEMGripperAction):
    """Interpolate from open to the C0 retention actuator target."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        acquired = torch.tensor(SNAPSHOT_FINGERS, device=self.device)
        acquired_gap = acquired.abs().sum()
        acquired_closure = (
            1.0 - acquired_gap / (2.0 * float(self.cfg.open_aperture))
        ).clamp(0.0, 1.0)
        # This exactly mirrors TANDEMResidualGraspAction's existing retention
        # initialization: add 4 mm of closure after contact acquisition, while
        # preserving the 2 mm minimum aperture guard.
        retention_closure = (
            acquired_closure + 0.004 / float(self.cfg.open_aperture)
        ).clamp_max(1.0 - 0.002 / float(self.cfg.open_aperture))
        retention_aperture = float(self.cfg.open_aperture) * (
            1.0 - retention_closure
        )
        self._snapshot_target = torch.stack(
            (retention_aperture, -retention_aperture)
        ).view(1, 2).repeat(self.num_envs, 1)
        self._env.tandem_snapshot_retention_target = (
            self._snapshot_target.detach().clone()
        )

    def apply_actions(self) -> None:
        self._closure.copy_(self._processed_actions[:, 0].clamp(0.0, 1.0))
        open_target = self._snapshot_target.new_tensor(
            (self.cfg.open_aperture, -self.cfg.open_aperture)
        ).view(1, 2).expand(self.num_envs, 2)
        target = torch.lerp(
            open_target, self._snapshot_target, self._closure.unsqueeze(1)
        )
        limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids]
        target = torch.maximum(torch.minimum(target, limits[..., 1]), limits[..., 0])
        self._target.copy_(target)
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
        self._env.tandem_gripper_closure.copy_(self._closure.detach())
        self._env.tandem_gripper_target.copy_(self._target.detach())


def _tilt(robot) -> torch.Tensor:
    gravity = robot.data.projected_gravity_b
    return torch.asin(
        torch.linalg.vector_norm(gravity[:, :2], dim=1).clamp(0.0, 1.0)
    )


task_id = "TANDEM-HRL-StationaryGraspSkill-v0"
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.scene.replicate_physics = True
cfg.episode_length_s = max(
    12.0, float(args.hold_steps + args.open_steps) / 30.0 + 2.0
)
cfg.seed = int(args.seed)
cfg.log_dir = str(args.output)
cfg.actions.gripper.class_type = SnapshotGripperAction
for key in ("x", "y", "yaw"):
    cfg.events.reset_object.params["pose_range"][key] = (0.0, 0.0)

print("PHASE2_GRASP_RESET_MARKER env_make_enter", flush=True)
try:
    env = gym.make(task_id, cfg=cfg).unwrapped
except BaseException:
    print("PHASE2_GRASP_RESET_MARKER env_make_exception", flush=True)
    traceback.print_exc()
    app.close()
    raise
print("PHASE2_GRASP_RESET_MARKER env_make_done", flush=True)

robot = env.scene["robot"]
grasp_object = env.scene["grasp_object"]
arm_ids, _ = robot.find_joints(
    [f"joint{index}" for index in range(1, 7)], preserve_order=True
)
finger_ids, _ = robot.find_joints(["joint7", "joint8"], preserve_order=True)
arm_ids = torch.as_tensor(arm_ids, device=env.device, dtype=torch.long)
finger_ids = torch.as_tensor(finger_ids, device=env.device, dtype=torch.long)
output = args.output
output.mkdir(parents=True, exist_ok=True)

try:
    env.reset()
    print("PHASE2_GRASP_RESET_MARKER reset_done", flush=True)
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)

    snapshot_root = torch.tensor(SNAPSHOT_ROOT, device=env.device)
    snapshot_object_position = torch.tensor(
        SNAPSHOT_OBJECT_POSITION, device=env.device
    )
    snapshot_object_quaternion = torch.tensor(
        SNAPSHOT_OBJECT_QUATERNION, device=env.device
    )
    relative_position = math_utils.quat_apply_inverse(
        snapshot_root[3:7].view(1, 4),
        (snapshot_object_position - snapshot_root[:3]).view(1, 3),
    )[0]
    relative_quaternion = math_utils.quat_mul(
        math_utils.quat_inv(snapshot_root[3:7].view(1, 4)),
        snapshot_object_quaternion.view(1, 4),
    )[0]

    # Reconstruct the exact source-platform snapshot in each environment.  The
    # first cycle transformed it onto the nominal reset root and produced no
    # bilateral contact.  That changed the base attitude and therefore did not
    # strictly reproduce the recorded handoff state.  This cycle writes both
    # recorded root and object poses once at reset, translated only by env origin.
    current_root_position = (
        env.scene.env_origins + snapshot_root[:3].view(1, 3)
    )
    current_root_quaternion = snapshot_root[3:7].view(1, 4).repeat(
        env.num_envs, 1
    )
    object_position = (
        env.scene.env_origins + snapshot_object_position.view(1, 3)
    )
    object_quaternion = snapshot_object_quaternion.view(1, 4).repeat(
        env.num_envs, 1
    )

    robot.write_root_pose_to_sim(
        torch.cat((current_root_position, current_root_quaternion), dim=1),
        env_ids=env_ids,
    )
    robot.write_root_velocity_to_sim(
        torch.zeros(env.num_envs, 6, device=env.device), env_ids=env_ids
    )

    joint_position = robot.data.joint_pos.clone()
    joint_velocity = torch.zeros_like(joint_position)
    arm_snapshot = joint_position.new_tensor(SNAPSHOT_ARM).view(1, 6)
    finger_snapshot = joint_position.new_tensor(SNAPSHOT_FINGERS).view(1, 2)
    joint_position[:, arm_ids] = arm_snapshot
    joint_position[:, finger_ids] = finger_snapshot
    robot.write_joint_state_to_sim(joint_position, joint_velocity, env_ids=env_ids)
    robot.set_joint_position_target(joint_position)
    grasp_object.write_root_pose_to_sim(
        torch.cat((object_position, object_quaternion), dim=1), env_ids=env_ids
    )
    grasp_object.write_root_velocity_to_sim(
        torch.zeros(env.num_envs, 6, device=env.device), env_ids=env_ids
    )

    tracker = TANDEMGraspEventTracker(env)
    tracker.reset()
    initial_object_z = grasp_object.data.root_pos_w[:, 2].clone()
    initial_finger_positions = robot.data.body_pos_w[
        :, tracker.finger_body_ids
    ].clone()
    initial_object_to_finger_origin_m = torch.linalg.vector_norm(
        initial_finger_positions - grasp_object.data.root_pos_w.unsqueeze(1), dim=2
    )
    actions = torch.zeros(
        env.num_envs, env.action_manager.total_action_dim, device=env.device
    )
    default_arm = robot.data.default_joint_pos[:, arm_ids]
    scales = actions.new_tensor(ARM_SCALES).view(1, 6)
    actions[:, :6] = (arm_snapshot - default_arm) / scales
    actions[:, 6] = 1.0
    if float(actions[:, :6].abs().max().item()) > 1.0:
        raise RuntimeError("Snapshot arm pose is outside the stationary action envelope")

    bilateral_streak = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.long
    )
    max_bilateral_streak = torch.zeros_like(bilateral_streak)
    hold_bilateral_memory = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.bool
    )
    hold_secure_memory = torch.zeros_like(hold_bilateral_memory)
    hold_termination_rows = torch.zeros_like(bilateral_streak)
    max_hold_slip = torch.zeros(env.num_envs, device=env.device)
    max_tilt = torch.zeros_like(max_hold_slip)

    for _ in range(int(args.hold_steps)):
        _, _, terminated, truncated, _ = env.step(actions)
        tracker.update(release_requested=torch.zeros_like(hold_secure_memory))
        bilateral_streak = torch.where(
            tracker.bilateral_contact,
            bilateral_streak + 1,
            torch.zeros_like(bilateral_streak),
        )
        max_bilateral_streak = torch.maximum(
            max_bilateral_streak, bilateral_streak
        )
        hold_bilateral_memory |= tracker.bilateral_contact
        hold_secure_memory |= tracker.secure_memory
        hold_termination_rows += (terminated | truncated).long()
        max_hold_slip = torch.maximum(
            max_hold_slip, tracker.object_gripper_slip_m
        )
        max_tilt = torch.maximum(max_tilt, _tilt(robot))

    hold_end_object_z = grasp_object.data.root_pos_w[:, 2].clone()
    hold_end_bilateral = tracker.bilateral_contact.clone()
    hold_end_secure = tracker.secure_grasp.clone()

    actions[:, 6] = -1.0
    open_bilateral_memory = torch.zeros_like(hold_bilateral_memory)
    open_termination_rows = torch.zeros_like(bilateral_streak)
    min_open_object_z = hold_end_object_z.clone()
    for _ in range(int(args.open_steps)):
        _, _, terminated, truncated, _ = env.step(actions)
        tracker.update(
            release_requested=torch.ones_like(hold_secure_memory)
        )
        open_bilateral_memory |= tracker.bilateral_contact
        open_termination_rows += (terminated | truncated).long()
        min_open_object_z = torch.minimum(
            min_open_object_z, grasp_object.data.root_pos_w[:, 2]
        )
        max_tilt = torch.maximum(max_tilt, _tilt(robot))

    object_descent = hold_end_object_z - min_open_object_z
    final_bilateral = tracker.bilateral_contact.clone()
    final_secure = tracker.secure_grasp.clone()
    final_finger_error = torch.linalg.vector_norm(
        robot.data.joint_pos[:, finger_ids]
        - robot.data.joint_pos.new_tensor((0.034, -0.034)).view(1, 2),
        dim=1,
    )
    per_env_pass = (
        hold_bilateral_memory
        & hold_secure_memory
        & hold_end_bilateral
        & hold_end_secure
        & (max_bilateral_streak >= 8)
        & (hold_termination_rows == 0)
        & (~final_bilateral)
        & (~final_secure)
        & (object_descent >= 0.020)
        & (open_termination_rows == 0)
    )

    summary = {
        "status": "complete",
        "test_kind": "validated_c0_handoff_grasp_reset_with_open_negative_control",
        "counts_as_learned_policy_evaluation": False,
        "counts_as_placement_success": False,
        "curriculum_reset_assistance": True,
        "object_pose_writes_after_reset_initialization": 1,
        "object_pose_writes_during_hold_or_open": 0,
        "hidden_attachment_or_constraint": False,
        "physics_parameter_sweep": False,
        "snapshot_source": (
            "reports/phase2/static_place_handoff_current_physical_seed83/"
            "summary.json"
        ),
        "snapshot_source_was_true_secure_lift_handoff": True,
        "reconstruction_frame": "robot_root_relative",
        "reconstruction_mode": "exact_snapshot_root_and_object_plus_env_origin",
        "hold_gripper_target_source": (
            "existing_C0_retention_logic_from_acquired_finger_gap_plus_4mm_closure"
        ),
        "seed": int(args.seed),
        "num_envs": int(env.num_envs),
        "hold_steps": int(args.hold_steps),
        "open_steps": int(args.open_steps),
        "pass_criteria": {
            "hold_bilateral_seen": True,
            "hold_secure_seen": True,
            "hold_end_bilateral_and_secure": True,
            "minimum_bilateral_streak_steps": 8,
            "final_bilateral_and_secure_after_open": False,
            "minimum_object_descent_after_open_m": 0.020,
            "termination_rows": 0,
        },
        "passed_envs": int(per_env_pass.sum().item()),
        "pass_rate": float(per_env_pass.float().mean().item()),
        "per_env_pass": per_env_pass.detach().cpu().tolist(),
        "hold_bilateral_memory": hold_bilateral_memory.detach().cpu().tolist(),
        "hold_secure_memory": hold_secure_memory.detach().cpu().tolist(),
        "hold_end_bilateral": hold_end_bilateral.detach().cpu().tolist(),
        "hold_end_secure": hold_end_secure.detach().cpu().tolist(),
        "max_bilateral_streak": max_bilateral_streak.detach().cpu().tolist(),
        "max_hold_slip_m": max_hold_slip.detach().cpu().tolist(),
        "final_bilateral_after_open": final_bilateral.detach().cpu().tolist(),
        "final_secure_after_open": final_secure.detach().cpu().tolist(),
        "object_descent_after_open_m": object_descent.detach().cpu().tolist(),
        "initial_object_z_m": initial_object_z.detach().cpu().tolist(),
        "hold_end_object_z_m": hold_end_object_z.detach().cpu().tolist(),
        "initial_object_to_finger_origin_m": (
            initial_object_to_finger_origin_m.detach().cpu().tolist()
        ),
        "final_arm_target_error_rad": torch.linalg.vector_norm(
            robot.data.joint_pos[:, arm_ids] - arm_snapshot, dim=1
        ).detach().cpu().tolist(),
        "final_open_finger_target_error_m": final_finger_error.detach().cpu().tolist(),
        "hold_gripper_target_m": env.tandem_snapshot_retention_target[0]
        .detach().cpu().tolist(),
        "hold_termination_rows": hold_termination_rows.detach().cpu().tolist(),
        "open_termination_rows": open_termination_rows.detach().cpu().tolist(),
        "max_base_tilt_rad": max_tilt.detach().cpu().tolist(),
        "root_relative_object_position": relative_position.detach().cpu().tolist(),
        "root_relative_object_quaternion": relative_quaternion.detach().cpu().tolist(),
        "arm_action": actions[:, :6].detach().cpu().tolist()[0],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "PHASE2_GRASP_RESET "
        f"passed={summary['passed_envs']}/{env.num_envs} "
        f"hold_secure={int(hold_secure_memory.sum().item())}/{env.num_envs} "
        f"released={int((~final_bilateral).sum().item())}/{env.num_envs} "
        f"descent20mm={int((object_descent >= 0.020).sum().item())}/{env.num_envs}",
        flush=True,
    )
except BaseException as exc:
    print("PHASE2_GRASP_RESET_MARKER runtime_exception", flush=True)
    traceback.print_exc()
    (output / "exception.txt").write_text(
        f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
    )
    raise
finally:
    env.close()
    app.close()
