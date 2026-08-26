"""Physical event state for the Phase 2 single-object transport chain.

Every positive task event combines contact/history evidence with object motion.
No event writes the object pose and no placement event can be triggered by a
distance threshold alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import isaaclab.utils.math as math_utils
import torch

from ..scene_cfg import (
    MAIN_OBJECT_SIZE_M,
    SOURCE_PLATFORM_SIZE,
    TARGET_PLATFORM_SIZE,
)


FINGER_PAD_OFFSET_LOCAL = (0.0, -0.03825, 0.01325)


@dataclass(frozen=True)
class TANDEMGraspEventThresholds:
    contact_force_n: float = 0.20
    secure_contact_steps: int = 8
    secure_force_balance: float = 0.25
    secure_max_slip_m: float = 0.045
    lift_height_m: float = 0.020
    carry_distance_m: float = 0.10
    release_closure_max: float = 0.15
    support_force_n: float = 0.20
    settle_linear_speed_mps: float = 0.05
    settle_angular_speed_rps: float = 0.20
    settle_steps: int = 15
    placement_edge_margin_m: float = 0.010
    placement_height_tolerance_m: float = 0.020
    placement_max_tilt_rad: float = 0.35


def _filter_forces(sensor, expected_filters: int) -> torch.Tensor:
    forces = sensor.data.force_matrix_w
    if forces is None:
        raise RuntimeError(
            f"Filtered contact matrix is unavailable for {sensor.cfg.prim_path}"
        )
    magnitudes = torch.linalg.vector_norm(forces, dim=-1)
    if magnitudes.ndim == 3:
        magnitudes = magnitudes.amax(dim=1)
    elif magnitudes.ndim != 2:
        raise RuntimeError(
            f"Unexpected filtered contact shape: {tuple(forces.shape)}"
        )
    if magnitudes.shape[1] < expected_filters:
        raise RuntimeError(
            f"Expected {expected_filters} contact filters, got {magnitudes.shape[1]}"
        )
    return magnitudes[:, :expected_filters]


def _net_force(sensor) -> torch.Tensor:
    forces = sensor.data.net_forces_w
    if forces is None:
        raise RuntimeError(
            f"Net contact force is unavailable for {sensor.cfg.prim_path}"
        )
    return torch.linalg.vector_norm(
        forces.reshape(forces.shape[0], -1, 3), dim=-1
    ).amax(dim=1)


def _asset_position_w(env, name: str) -> torch.Tensor:
    asset = env.scene[name]
    data = getattr(asset, "data", None)
    position = getattr(data, "root_pos_w", None)
    if isinstance(position, torch.Tensor):
        return position
    cfg = getattr(env.scene.cfg, name)
    local = env.scene.env_origins.new_tensor(cfg.init_state.pos).view(1, 3)
    return env.scene.env_origins + local


class TANDEMGraspEventTracker:
    """Stateful physical-event observer for one object per environment."""

    def __init__(
        self,
        env,
        thresholds: TANDEMGraspEventThresholds = TANDEMGraspEventThresholds(),
    ) -> None:
        self.env = env
        self.cfg = thresholds
        self.device = env.device
        self.num_envs = env.num_envs
        self.robot = env.scene["robot"]
        self.object = env.scene["grasp_object"]
        finger_body_ids, _ = self.robot.find_bodies(
            ["link7", "link8"], preserve_order=True
        )
        finger_joint_ids, _ = self.robot.find_joints(
            ["joint7", "joint8"], preserve_order=True
        )
        if len(finger_body_ids) != 2 or len(finger_joint_ids) != 2:
            raise RuntimeError("TANDEM event tracker requires link7/link8 and joint7/joint8")
        self.finger_body_ids = torch.as_tensor(
            finger_body_ids, device=self.device, dtype=torch.long
        )
        self.finger_joint_ids = torch.as_tensor(
            finger_joint_ids, device=self.device, dtype=torch.long
        )

        shape = (self.num_envs,)
        self.initial_object_pos_w = torch.zeros(
            self.num_envs, 3, device=self.device
        )
        self.secure_relation = torch.zeros_like(self.initial_object_pos_w)
        self.secure_relation_valid = torch.zeros(
            shape, dtype=torch.bool, device=self.device
        )
        self.contact_streak = torch.zeros(
            shape, dtype=torch.long, device=self.device
        )
        self.settle_streak = torch.zeros_like(self.contact_streak)
        self.bilateral_contact = torch.zeros(
            shape, dtype=torch.bool, device=self.device
        )
        self.secure_grasp = torch.zeros_like(self.bilateral_contact)
        self.secure_memory = torch.zeros_like(self.bilateral_contact)
        self.lift = torch.zeros_like(self.bilateral_contact)
        self.lift_memory = torch.zeros_like(self.bilateral_contact)
        self.carry = torch.zeros_like(self.bilateral_contact)
        self.carry_memory = torch.zeros_like(self.bilateral_contact)
        self.source_support = torch.zeros_like(self.bilateral_contact)
        self.target_support = torch.zeros_like(self.bilateral_contact)
        self.support_contact_available = torch.full_like(
            self.bilateral_contact,
            getattr(env.scene.cfg, "source_platform_contact", None) is not None
            and getattr(env.scene.cfg, "target_platform_contact", None) is not None,
        )
        self.release_armed = torch.zeros_like(self.bilateral_contact)
        self.release_event = torch.zeros_like(self.bilateral_contact)
        self.release_memory = torch.zeros_like(self.bilateral_contact)
        self.settled = torch.zeros_like(self.bilateral_contact)
        self.settled_memory = torch.zeros_like(self.bilateral_contact)
        self.placement_valid = torch.zeros_like(self.bilateral_contact)
        self.drop_event = torch.zeros_like(self.bilateral_contact)
        self.finger_platform_collision = torch.zeros_like(
            self.bilateral_contact
        )
        self.force_balance = torch.zeros(shape, device=self.device)
        self.object_gripper_slip_m = torch.zeros(shape, device=self.device)
        self.object_lift_m = torch.zeros(shape, device=self.device)
        self.reset()

    def _ids(self, env_ids: Optional[Sequence[int]]) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(
                self.num_envs, device=self.device, dtype=torch.long
            )
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def reset(self, env_ids: Optional[Sequence[int]] = None) -> None:
        ids = self._ids(env_ids)
        self.initial_object_pos_w[ids] = self.object.data.root_pos_w[ids]
        self.secure_relation[ids] = 0.0
        self.secure_relation_valid[ids] = False
        for tensor in (
            self.contact_streak,
            self.settle_streak,
            self.bilateral_contact,
            self.secure_grasp,
            self.secure_memory,
            self.lift,
            self.lift_memory,
            self.carry,
            self.carry_memory,
            self.source_support,
            self.target_support,
            self.release_armed,
            self.release_event,
            self.release_memory,
            self.settled,
            self.settled_memory,
            self.placement_valid,
            self.drop_event,
            self.finger_platform_collision,
            self.force_balance,
            self.object_gripper_slip_m,
            self.object_lift_m,
        ):
            tensor[ids] = 0
        self._publish()

    def _finger_pad_center(self) -> torch.Tensor:
        position = self.robot.data.body_pos_w[:, self.finger_body_ids]
        rotation = self.robot.data.body_quat_w[:, self.finger_body_ids]
        local = position.new_tensor(FINGER_PAD_OFFSET_LOCAL).view(1, 1, 3)
        local = local.expand(self.num_envs, 2, 3)
        offset = math_utils.quat_apply(
            rotation.reshape(-1, 4), local.reshape(-1, 3)
        ).reshape_as(local)
        return (position + offset).mean(dim=1)

    def _closure(self) -> torch.Tensor:
        closure = getattr(self.env, "tandem_gripper_closure", None)
        if isinstance(closure, torch.Tensor):
            return closure
        q = self.robot.data.joint_pos[:, self.finger_joint_ids]
        gap = q.abs().sum(dim=1)
        return (1.0 - gap / 0.068).clamp(0.0, 1.0)

    def update(
        self,
        release_requested: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        left_sensor = self.env.scene["left_finger_object_contact"]
        right_sensor = self.env.scene["right_finger_object_contact"]
        left_filters = _filter_forces(left_sensor, 1)
        right_filters = _filter_forces(right_sensor, 1)
        left = left_filters[:, 0]
        right = right_filters[:, 0]
        threshold = float(self.cfg.contact_force_n)
        bilateral = (left >= threshold) & (right >= threshold)
        self.bilateral_contact[:] = bilateral
        self.contact_streak[:] = torch.where(
            bilateral,
            self.contact_streak + 1,
            torch.zeros_like(self.contact_streak),
        )
        self.force_balance[:] = torch.minimum(left, right) / torch.maximum(
            torch.maximum(left, right), torch.full_like(left, 1.0e-6)
        )

        object_pos = self.object.data.root_pos_w
        source = _asset_position_w(self.env, "source_platform")
        target = _asset_position_w(self.env, "target_platform")

        def support_region(
            platform: torch.Tensor, size: tuple[float, float, float]
        ) -> torch.Tensor:
            half_xy = object_pos.new_tensor(size[:2]) * 0.5
            inside_xy = (
                (object_pos[:, :2] - platform[:, :2]).abs() <= half_xy
            ).all(dim=1)
            expected_z = (
                platform[:, 2]
                + 0.5 * float(size[2])
                + 0.5 * float(MAIN_OBJECT_SIZE_M[2])
            )
            near_top = (object_pos[:, 2] - expected_z).abs() <= 0.025
            return inside_xy & near_top

        if bool(self.support_contact_available[0].item()):
            source_platform_forces = _filter_forces(
                self.env.scene["source_platform_contact"], 3
            )
            target_platform_forces = _filter_forces(
                self.env.scene["target_platform_contact"], 3
            )
            self.source_support[:] = (
                source_platform_forces[:, 0] >= float(self.cfg.support_force_n)
            ) & support_region(
                source, SOURCE_PLATFORM_SIZE
            )
            self.target_support[:] = (
                target_platform_forces[:, 0] >= float(self.cfg.support_force_n)
            ) & support_region(
                target, TARGET_PLATFORM_SIZE
            )
            self.finger_platform_collision[:] = (
                (source_platform_forces[:, 1:3] >= threshold).any(dim=1)
                | (target_platform_forces[:, 1:3] >= threshold).any(dim=1)
            )
        else:
            self.source_support.zero_()
            self.target_support.zero_()
            self.finger_platform_collision[:] = (
                (_net_force(left_sensor) > left + threshold)
                | (_net_force(right_sensor) > right + threshold)
            )

        closure = self._closure()
        if release_requested is None:
            release_requested = closure <= float(
                self.cfg.release_closure_max
            )
        else:
            release_requested = release_requested.to(
                device=self.device, dtype=torch.bool
            )

        relation = object_pos - self._finger_pad_center()
        entering = (
            (self.contact_streak >= int(self.cfg.secure_contact_steps))
            & (self.force_balance >= float(self.cfg.secure_force_balance))
            & (~release_requested)
            & (~self.secure_grasp)
        )
        self.secure_relation[entering] = relation[entering]
        self.secure_relation_valid |= entering
        slip = torch.linalg.vector_norm(
            relation - self.secure_relation, dim=1
        )
        self.object_gripper_slip_m[:] = torch.where(
            self.secure_relation_valid, slip, torch.zeros_like(slip)
        )

        was_secure = self.secure_grasp.clone()
        keep = (
            was_secure
            & bilateral
            & (self.object_gripper_slip_m <= float(self.cfg.secure_max_slip_m))
            & (~release_requested)
        )
        self.secure_grasp[:] = entering | keep
        self.secure_memory |= self.secure_grasp
        self.release_armed |= was_secure & release_requested

        self.object_lift_m[:] = object_pos[:, 2] - self.initial_object_pos_w[:, 2]
        self.lift[:] = (
            self.secure_grasp
            & (self.object_lift_m >= float(self.cfg.lift_height_m))
        )
        self.lift_memory |= self.lift
        displacement = torch.linalg.vector_norm(
            object_pos[:, :2] - self.initial_object_pos_w[:, :2], dim=1
        )
        self.carry[:] = (
            self.secure_grasp
            & self.lift_memory
            & (displacement >= float(self.cfg.carry_distance_m))
        )
        self.carry_memory |= self.carry

        self.release_event[:] = (
            self.release_armed
            & self.target_support
            & (~bilateral)
            & (closure <= float(self.cfg.release_closure_max))
        )
        self.release_memory |= self.release_event

        object_linear_speed = torch.linalg.vector_norm(
            self.object.data.root_lin_vel_w, dim=1
        )
        object_angular_speed = torch.linalg.vector_norm(
            self.object.data.root_ang_vel_w, dim=1
        )
        settled_now = (
            self.target_support
            & self.release_memory
            & (~bilateral)
            & (object_linear_speed <= float(self.cfg.settle_linear_speed_mps))
            & (object_angular_speed <= float(self.cfg.settle_angular_speed_rps))
        )
        self.settle_streak[:] = torch.where(
            settled_now,
            self.settle_streak + 1,
            torch.zeros_like(self.settle_streak),
        )
        self.settled[:] = self.settle_streak >= int(self.cfg.settle_steps)
        self.settled_memory |= self.settled

        object_half = object_pos.new_tensor(MAIN_OBJECT_SIZE_M[:2]) * 0.5
        target_half = object_pos.new_tensor(TARGET_PLATFORM_SIZE[:2]) * 0.5
        clearance = (
            target_half
            - object_half
            - float(self.cfg.placement_edge_margin_m)
        ).clamp_min(0.0)
        inside = ((object_pos[:, :2] - target[:, :2]).abs() <= clearance).all(
            dim=1
        )
        expected_center_z = (
            target[:, 2]
            + 0.5 * float(TARGET_PLATFORM_SIZE[2])
            + 0.5 * float(MAIN_OBJECT_SIZE_M[2])
        )
        height_valid = (
            (object_pos[:, 2] - expected_center_z).abs()
            <= float(self.cfg.placement_height_tolerance_m)
        )
        object_up = math_utils.quat_apply(
            self.object.data.root_quat_w,
            object_pos.new_tensor((0.0, 0.0, 1.0)).view(1, 3).expand(
                self.num_envs, 3
            ),
        )
        upright = object_up[:, 2] >= torch.cos(
            object_pos.new_tensor(float(self.cfg.placement_max_tilt_rad))
        )
        self.placement_valid[:] = (
            self.settled
            & self.release_memory
            & self.target_support
            & inside
            & height_valid
            & upright
        )

        lost_now = was_secure & (~self.secure_grasp) & self.lift_memory
        self.drop_event[:] = lost_now & (~self.target_support) & (
            (~self.release_armed) | (~inside)
        )
        self._publish()
        return self.env.tandem_grasp_events

    def _publish(self) -> None:
        self.env.tandem_grasp_events = {
            "bilateral_contact": self.bilateral_contact,
            "secure_grasp": self.secure_grasp,
            "secure_memory": self.secure_memory,
            "lift": self.lift,
            "lift_memory": self.lift_memory,
            "carry": self.carry,
            "carry_memory": self.carry_memory,
            "source_support": self.source_support,
            "target_support": self.target_support,
            "support_contact_available": self.support_contact_available,
            "release_event": self.release_event,
            "release_memory": self.release_memory,
            "settled": self.settled,
            "settled_memory": self.settled_memory,
            "placement_valid": self.placement_valid,
            "drop_event": self.drop_event,
            "finger_platform_collision": self.finger_platform_collision,
            "force_balance": self.force_balance,
            "object_gripper_slip_m": self.object_gripper_slip_m,
            "object_lift_m": self.object_lift_m,
        }
