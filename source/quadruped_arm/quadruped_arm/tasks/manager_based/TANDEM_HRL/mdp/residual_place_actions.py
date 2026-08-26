"""Atomic-release static-place teacher with bounded learned residuals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import Optional

import torch

from isaaclab.managers import ActionTermCfg
from isaaclab.utils import configclass

from .grasp_events import _asset_position_w, _filter_forces
from .residual_grasp_actions import TANDEMResidualGraspAction, _skew


@configclass
class TANDEMResidualPlaceActionCfg(ActionTermCfg):
    class_type: Optional[type] = None
    asset_name: str = "robot"
    arm_joint_names: list[str] = MISSING  # type: ignore[assignment]
    finger_joint_names: list[str] = MISSING  # type: ignore[assignment]
    finger_body_names: list[str] = MISSING  # type: ignore[assignment]
    arm_action_scales: tuple[float, ...] = (0.8, 1.5, 0.8, 1.5, 1.6, 0.8)
    arm_residual_scale: float = 0.08
    gripper_residual_scale: float = 0.08
    open_aperture: float = 0.034
    contact_force_n: float = 0.20
    retention_force_n: float = 0.24
    retention_steps: int = 8
    retention_balance: float = 0.25
    trajectory_end_step: int = 260
    start_from_validated_grasp_reset: bool = False
    validated_retention_closure: float = 0.559050837
    release_on_target_support: bool = False
    validated_contact_hold_steps: int = 0
    release_support_streak_steps: int = 1
    gate_descent_on_xy: bool = False
    descent_xy_tolerance_m: float = 0.04
    target_command_offset_xy: tuple[float, float] = (0.0, 0.0)
    release_xy_tolerance_m: float = 0.0
    offcenter_retry_enabled: bool = False
    retry_lift_steps: int = 50
    retry_hold_steps: int = 50
    retry_descend_steps: int = 100

    def __post_init__(self):
        if self.class_type is None:
            self.class_type = TANDEMResidualPlaceAction


class TANDEMResidualPlaceAction(TANDEMResidualGraspAction):
    """Preserve C0 nominal grasp, then learn a small C1 place correction."""

    cfg: TANDEMResidualPlaceActionCfg

    def __init__(self, cfg: TANDEMResidualPlaceActionCfg, env) -> None:
        super().__init__(cfg, env)
        self._place_started = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._place_step = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._place_anchor_object = torch.zeros(
            self.num_envs, 3, device=self.device
        )
        self._place_anchor_closure = torch.zeros(
            self.num_envs, device=self.device
        )
        self._reset_handoff_pending = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._support_release_latched = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._support_streak = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._support_release_step = torch.zeros_like(self._support_streak)
        self._support_arm_anchor = torch.zeros(
            self.num_envs, 6, device=self.device
        )
        self._descent_started = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._descent_step = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._retry_active = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._retry_used = torch.zeros_like(self._retry_active)
        self._retry_step = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._retry_anchor_object = torch.zeros(
            self.num_envs, 3, device=self.device
        )

    @staticmethod
    def _blend(start: torch.Tensor, end: torch.Tensor, alpha: torch.Tensor):
        return torch.lerp(start, end, alpha.clamp(0.0, 1.0).unsqueeze(1))

    def process_actions(self, actions: torch.Tensor) -> None:
        # C0 is a frozen nominal acquisition route for this conditional C1
        # Skill. The learned residual becomes active only after a real secure
        # grasp reaches the C1 handoff.
        if self.cfg.start_from_validated_grasp_reset:
            new = self._reset_handoff_pending
            if torch.any(new):
                pad_position, _ = self._pad_geometry()
                center = pad_position.mean(dim=1)
                object_position = self._env.scene["grasp_object"].data.root_pos_w
                self._retention_latched[new] = True
                self._retention_relation[new] = (
                    object_position[new] - center[new]
                )
                self._retention_closure[new] = float(
                    self.cfg.validated_retention_closure
                )
                self._reference_step[new] = int(self.cfg.trajectory_end_step)
                self._place_started[new] = True
                self._place_anchor_object[new] = object_position[new]
                self._place_anchor_closure[new] = self._retention_closure[new]
                self._reset_handoff_pending[new] = False
            ready = self._place_started
            self._raw_actions.copy_(torch.nan_to_num(actions).clamp(-1.0, 1.0))
        else:
            c1_actions = torch.where(
                self._place_started.unsqueeze(1), actions, torch.zeros_like(actions)
            )
            super().process_actions(c1_actions)
            ready = self._retention_latched & (
                self._reference_step >= int(self.cfg.trajectory_end_step)
            )
            new = ready & (~self._place_started)
            if torch.any(new):
                self._place_started[new] = True
                self._place_anchor_object[new] = self._env.scene[
                    "grasp_object"
                ].data.root_pos_w[new]
                self._place_anchor_closure[new] = self._retention_closure[new]
        self._place_step[:] = torch.where(
            ready, self._place_step + 1, self._place_step
        )
        if not torch.any(ready):
            self._publish_place()
            return

        # A validated pose reset is not necessarily a settled force state.
        # Preserve the anchor while bilateral contact converges, then start the
        # place trajectory.  This is reset-curriculum timing, not actor input.
        step = (
            self._place_step - int(self.cfg.validated_contact_hold_steps)
        ).clamp_min(0).float()
        target_root = _asset_position_w(self._env, "target_platform")
        target_root_command = target_root.clone()
        target_root_command[:, :2] += target_root.new_tensor(
            self.cfg.target_command_offset_xy
        ).view(1, 2)
        support_object = target_root_command + target_root.new_tensor(
            (0.0, 0.0, 0.030 + 0.039 + 0.002)
        )
        release_object = support_object + support_object.new_tensor(
            (0.0, 0.0, 0.018)
        )
        hover_object = support_object + support_object.new_tensor(
            (0.0, 0.0, 0.105)
        )
        object_position = self._env.scene["grasp_object"].data.root_pos_w
        if self.cfg.gate_descent_on_xy:
            hover_xy_error = torch.linalg.vector_norm(
                object_position[:, :2] - hover_object[:, :2], dim=1
            )
            self._descent_started |= (
                ready
                & (step >= 150.0)
                & (
                    hover_xy_error
                    <= float(self.cfg.descent_xy_tolerance_m)
                )
            )
            self._descent_step[:] = torch.where(
                self._descent_started,
                self._descent_step + 1,
                self._descent_step,
            )
            descent_active = self._descent_started
            descent_alpha = self._descent_step.float() / 100.0
        else:
            descent_active = step >= 150.0
            descent_alpha = (step - 150.0) / 100.0
        desired_object = self._blend(
            self._place_anchor_object, hover_object, step / 150.0
        )
        desired_object = torch.where(
            descent_active.unsqueeze(1),
            self._blend(hover_object, release_object, descent_alpha),
            desired_object,
        )

        if self.cfg.offcenter_retry_enabled:
            target_forces_now = _filter_forces(
                self._env.scene["target_platform_contact"], 3
            )
            actual_xy_error = torch.linalg.vector_norm(
                object_position[:, :2] - target_root[:, :2], dim=1
            )
            new_retry = (
                ready
                & (~self._retry_used)
                & (~self._support_release_latched)
                & (target_forces_now[:, 0] >= 0.20)
                & (
                    actual_xy_error
                    > float(self.cfg.release_xy_tolerance_m)
                )
            )
            self._retry_active |= new_retry
            self._retry_used |= new_retry
            self._retry_anchor_object[new_retry] = object_position[new_retry]
            self._retry_step[:] = torch.where(
                self._retry_active,
                self._retry_step + 1,
                self._retry_step,
            )
            retry_step = self._retry_step.float()
            lift_end = float(self.cfg.retry_lift_steps)
            hold_end = lift_end + float(self.cfg.retry_hold_steps)
            retry_end = hold_end + float(self.cfg.retry_descend_steps)
            retry_hover = hover_object
            retry_desired = self._blend(
                self._retry_anchor_object, retry_hover, retry_step / lift_end
            )
            retry_desired = torch.where(
                (retry_step >= lift_end).unsqueeze(1),
                retry_hover,
                retry_desired,
            )
            retry_desired = torch.where(
                (retry_step >= hold_end).unsqueeze(1),
                self._blend(
                    retry_hover,
                    release_object,
                    (retry_step - hold_end)
                    / float(self.cfg.retry_descend_steps),
                ),
                retry_desired,
            )
            retry_was_active = self._retry_active.clone()
            desired_object = torch.where(
                retry_was_active.unsqueeze(1), retry_desired, desired_object
            )
            self._retry_active &= retry_step < retry_end

        pad_position, pad_offset = self._pad_geometry()
        center = pad_position.mean(dim=1)
        current_arm = self._asset.data.joint_pos[:, self._arm_ids]
        if self.cfg.release_on_target_support:
            target_forces = _filter_forces(
                self._env.scene["target_platform_contact"], 3
            )
            support_now = (
                ready
                & (step >= 180.0)
                & (target_forces[:, 0] >= 0.20)
                & (~self._retry_active)
            )
            if float(self.cfg.release_xy_tolerance_m) > 0.0:
                placement_xy_error = torch.linalg.vector_norm(
                    object_position[:, :2] - target_root[:, :2], dim=1
                )
                support_now &= (
                    placement_xy_error
                    <= float(self.cfg.release_xy_tolerance_m)
                )
            new_support = support_now & (self._support_streak == 0)
            self._support_arm_anchor[new_support] = current_arm[new_support]
            self._support_streak[:] = torch.where(
                support_now,
                self._support_streak + 1,
                torch.zeros_like(self._support_streak),
            )
            new_release = (
                (~self._support_release_latched)
                & (
                    self._support_streak
                    >= int(self.cfg.release_support_streak_steps)
                )
            )
            self._support_release_latched |= new_release
            self._support_release_step[new_release] = step[new_release].long()
            release_now = self._support_release_latched
            retract_alpha = torch.where(
                release_now,
                (
                    (step - self._support_release_step.float()) / 80.0
                ).clamp(0.0, 1.0),
                torch.zeros_like(step),
            )
        else:
            release_now = step >= 280.0
            retract_alpha = ((step - 295.0) / 80.0).clamp(0.0, 1.0)
        desired_center = desired_object - self._retention_relation
        desired_center = desired_center + torch.stack(
            (
                torch.zeros_like(retract_alpha),
                -0.025 * retract_alpha,
                0.105 * retract_alpha,
            ),
            dim=1,
        )
        error = desired_center - center

        jacobians = self._asset.root_physx_view.get_jacobians()
        pad_jacobians = []
        for side in range(2):
            body_jacobian = jacobians[
                :,
                int(self._jacobian_body_ids[side].item()),
                :6,
                self._arm_ids + self._joint_offset,
            ]
            linear = body_jacobian[:, :3]
            angular = body_jacobian[:, 3:6]
            pad_jacobians.append(
                linear - torch.bmm(_skew(pad_offset[:, side]), angular)
            )
        center_jacobian = 0.5 * (pad_jacobians[0] + pad_jacobians[1])
        transpose = center_jacobian.transpose(1, 2)
        system = torch.bmm(center_jacobian, transpose) + (0.035**2) * self._I3
        joint_delta = torch.bmm(
            transpose,
            torch.linalg.solve(system, 0.75 * error.unsqueeze(-1)),
        ).squeeze(-1).clamp(-0.10, 0.10)
        nominal_arm = current_arm + 0.38 * joint_delta
        limits = self._asset.data.soft_joint_pos_limits[:, self._arm_ids]
        nominal_arm = torch.maximum(
            torch.minimum(nominal_arm, limits[:, :, 1]), limits[:, :, 0]
        )
        default_arm = self._asset.data.default_joint_pos[:, self._arm_ids]
        teacher_arm = ((nominal_arm - default_arm) / self._arm_scale).clamp(
            -1.0, 1.0
        )
        if self.cfg.release_on_target_support:
            support_wait = (self._support_streak > 0) & (~release_now)
            support_hold_action = (
                (self._support_arm_anchor - default_arm) / self._arm_scale
            ).clamp(-1.0, 1.0)
            teacher_arm = torch.where(
                support_wait.unsqueeze(1), support_hold_action, teacher_arm
            )
        nominal_closure = torch.where(
            release_now,
            torch.zeros_like(self._place_anchor_closure),
            self._place_anchor_closure,
        )
        residual = torch.nan_to_num(actions).clamp(-1.0, 1.0)
        place_processed = torch.zeros_like(self._processed_actions)
        place_processed[:, :6] = (
            teacher_arm + float(self.cfg.arm_residual_scale) * residual[:, :6]
        ).clamp(-1.0, 1.0)
        place_processed[:, 6] = (
            2.0 * nominal_closure
            - 1.0
            + float(self.cfg.gripper_residual_scale) * residual[:, 6]
        ).clamp(-1.0, 1.0)
        self._teacher_actions[:, :6] = teacher_arm
        self._teacher_actions[:, 6] = 2.0 * nominal_closure - 1.0
        self._processed_actions[:] = torch.where(
            ready.unsqueeze(1), place_processed, self._processed_actions
        )
        self._publish_place()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._place_started[ids] = False
        self._place_step[ids] = 0
        self._place_anchor_object[ids] = 0.0
        self._place_anchor_closure[ids] = 0.0
        self._reset_handoff_pending[ids] = bool(
            self.cfg.start_from_validated_grasp_reset
        )
        self._support_release_latched[ids] = False
        self._support_streak[ids] = 0
        self._support_release_step[ids] = 0
        self._support_arm_anchor[ids] = 0.0
        self._descent_started[ids] = False
        self._descent_step[ids] = 0
        self._retry_active[ids] = False
        self._retry_used[ids] = False
        self._retry_step[ids] = 0
        self._retry_anchor_object[ids] = 0.0
        self._publish_place()

    def _publish_place(self) -> None:
        self._env.tandem_place_started = self._place_started.clone()
        self._env.tandem_place_step = self._place_step.clone()
        self._env.tandem_place_descent_started = self._descent_started.clone()
        self._env.tandem_place_descent_step = self._descent_step.clone()
        self._env.tandem_place_retry_active = self._retry_active.clone()
        self._env.tandem_place_retry_used = self._retry_used.clone()
        self._env.tandem_place_retry_step = self._retry_step.clone()
