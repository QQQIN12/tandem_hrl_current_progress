"""Nominal closed-loop grasp controller with a bounded learned residual."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import Optional

import torch
import isaaclab.utils.math as math_utils

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


GRASP_KEYFRAMES = (
    (0, (0.358049, 1.173483, -0.613057, 0.428305, -0.658628, 0.785306), (0.032451, -0.032904)),
    (15, (0.195950, 1.052133, -0.446526, 0.285876, -0.521030, 0.636299), (0.032809, -0.032809)),
    (30, (-0.085208, 0.773258, -0.427586, 0.001521, -0.230384, 0.567965), (0.032809, -0.032809)),
    (45, (0.188893, 0.482610, -0.563295, -0.283208, 0.059578, 0.230685), (0.032809, -0.032809)),
    (60, (0.264110, 0.120850, -0.571126, -0.413335, 0.351163, 0.417860), (0.032809, -0.032809)),
    (75, (0.422696, 0.045708, -0.461975, -0.705514, 0.497940, 0.628272), (0.030000, -0.030000)),
    (90, (0.472057, -0.064977, -0.304683, -0.844953, 0.512806, 0.746718), (0.030000, -0.030000)),
    (97, (0.484445, -0.149806, -0.205038, -0.861699, 0.551943, 0.767549), (0.030000, -0.030000)),
    (105, (0.631325, 0.002058, -0.215192, -0.931578, 0.599941, 0.862618), (0.021352, -0.021490)),
    (110, (0.653598, -0.063942, -0.181062, -0.933823, 0.698944, 0.859237), (0.015840, -0.014708)),
    (114, (0.684148, -0.059492, -0.187704, -0.897509, 0.774987, 0.862973), (0.014407, -0.015591)),
    (118, (0.702812, -0.128006, -0.191466, -0.903738, 0.835156, 0.833571), (0.006545, -0.023588)),
    (122, (0.678814, -0.197720, -0.216181, -0.809995, 0.790065, 0.746326), (0.005006, -0.024950)),
    (125, (0.665944, -0.152574, -0.258763, -0.821988, 0.787530, 0.800560), (0.005209, -0.024741)),
    (130, (0.635533, -0.133642, -0.281626, -0.811893, 0.788408, 0.853977), (0.005518, -0.024432)),
    (135, (0.588267, -0.090650, -0.308669, -0.748677, 0.720347, 0.889471), (0.006324, -0.023631)),
    (140, (0.545395, -0.061183, -0.332968, -0.689371, 0.666104, 0.922353), (0.007419, -0.022535)),
    (145, (0.507221, -0.101340, -0.326396, -0.658472, 0.621370, 0.981730), (0.008954, -0.021000)),
    (150, (0.466247, -0.087589, -0.308804, -0.605808, 0.595605, 1.017436), (0.010667, -0.019286)),
    (160, (0.367449, -0.084065, -0.268394, -0.591322, 0.590778, 0.998517), (0.014239, -0.015791)),
    (170, (0.260849, -0.021508, -0.246961, -0.657556, 0.551068, 1.076688), (0.018087, -0.011878)),
    (180, (0.217211, 0.040637, -0.227466, -0.492309, 0.482978, 1.091360), (0.022620, -0.007344)),
    (260, (-0.053631, 0.277952, -0.316573, 0.281573, 0.288019, 0.735165), (0.031000, -0.002000)),
)
RELATION_KEYFRAMES = (
    (60, (0.011475, 0.030548, -0.163833)),
    (75, (-0.005671, 0.009999, -0.118296)),
    (90, (-0.000887, -0.000193, -0.083486)),
    (97, (-0.005044, -0.000121, -0.068926)),
    (105, (-0.007000, -0.001794, -0.041859)),
    (110, (-0.013436, 0.000363, -0.037400)),
    (114, (-0.014319, -0.000991, -0.023585)),
    (118, (-0.014914, 0.001526, 0.001095)),
    (122, (-0.012368, -0.001224, 0.003161)),
    (125, (-0.013179, -0.000678, 0.005932)),
    (130, (-0.013606, 0.000441, 0.004061)),
    (140, (-0.013558, -0.000598, 0.004803)),
    (160, (-0.012183, -0.002412, 0.002446)),
    (180, (-0.011027, 0.005768, 0.001435)),
    (260, (-0.011533, 0.003296, 0.001081)),
)
FINGER_PAD_OFFSET_LOCAL = (0.0, -0.03825, 0.01325)


def _interpolate(table, step: int, device: str):
    if step <= table[0][0]:
        left = right = table[0]
        alpha = 0.0
    elif step >= table[-1][0]:
        left = right = table[-1]
        alpha = 0.0
    else:
        for index in range(len(table) - 1):
            left = table[index]
            right = table[index + 1]
            if left[0] <= step <= right[0]:
                alpha = (step - left[0]) / float(right[0] - left[0])
                break
    values = []
    for value_index in range(1, len(left)):
        values.append(
            torch.lerp(
                torch.tensor(left[value_index], device=device),
                torch.tensor(right[value_index], device=device),
                alpha,
            )
        )
    return values


def _force(sensor) -> torch.Tensor:
    forces = sensor.data.force_matrix_w
    if forces is None:
        forces = sensor.data.net_forces_w
    return torch.linalg.vector_norm(
        forces.reshape(forces.shape[0], -1, 3), dim=-1
    ).amax(dim=1)


def _skew(vector: torch.Tensor) -> torch.Tensor:
    matrix = torch.zeros(
        vector.shape[0], 3, 3, device=vector.device, dtype=vector.dtype
    )
    matrix[:, 0, 1] = -vector[:, 2]
    matrix[:, 0, 2] = vector[:, 1]
    matrix[:, 1, 0] = vector[:, 2]
    matrix[:, 1, 2] = -vector[:, 0]
    matrix[:, 2, 0] = -vector[:, 1]
    matrix[:, 2, 1] = vector[:, 0]
    return matrix


@configclass
class TANDEMResidualGraspActionCfg(ActionTermCfg):
    """Seven normalized residuals around the validated grasp controller."""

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

    def __post_init__(self):
        if self.class_type is None:
            self.class_type = TANDEMResidualGraspAction


class TANDEMResidualGraspAction(ActionTerm):
    """Apply nominal closed-loop grasp targets plus bounded PPO residuals."""

    cfg: TANDEMResidualGraspActionCfg

    def __init__(self, cfg: TANDEMResidualGraspActionCfg, env) -> None:
        super().__init__(cfg, env)
        arm_ids, _ = self._asset.find_joints(
            cfg.arm_joint_names, preserve_order=True
        )
        finger_ids, _ = self._asset.find_joints(
            cfg.finger_joint_names, preserve_order=True
        )
        body_ids, _ = self._asset.find_bodies(
            cfg.finger_body_names, preserve_order=True
        )
        if len(arm_ids) != 6 or len(finger_ids) != 2 or len(body_ids) != 2:
            raise RuntimeError("Residual grasp joint/body contract mismatch")
        self._arm_ids = torch.as_tensor(
            arm_ids, device=self.device, dtype=torch.long
        )
        self._finger_ids = torch.as_tensor(
            finger_ids, device=self.device, dtype=torch.long
        )
        self._body_ids = torch.as_tensor(
            body_ids, device=self.device, dtype=torch.long
        )
        self._jacobian_body_ids = self._body_ids.clone()
        jacobians = self._asset.root_physx_view.get_jacobians()
        if self._asset.is_fixed_base:
            self._joint_offset = 0
            self._jacobian_body_ids -= 1
        else:
            self._joint_offset = 6
        self._I3 = torch.eye(3, device=self.device).unsqueeze(0)
        self._arm_scale = torch.tensor(
            cfg.arm_action_scales, device=self.device
        ).view(1, 6)
        self._raw_actions = torch.zeros(self.num_envs, 7, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._teacher_actions = torch.zeros_like(self._raw_actions)
        self._arm_target = self._asset.data.default_joint_pos[
            :, self._arm_ids
        ].clone()
        self._finger_target = self._asset.data.default_joint_pos[
            :, self._finger_ids
        ].clone()
        self._reference_step = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._contact_streak = torch.zeros_like(self._reference_step)
        self._retention_latched = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._retention_relation = torch.zeros(
            self.num_envs, 3, device=self.device
        )
        self._retention_arm_anchor = self._arm_target.clone()
        self._retention_reference_anchor = self._arm_target.clone()
        self._retention_reference_step = torch.zeros_like(
            self._reference_step
        )
        self._retention_closure = torch.zeros(
            self.num_envs, device=self.device
        )
        self._publish()

    @property
    def action_dim(self) -> int:
        return 7

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def _pad_geometry(self):
        position = self._asset.data.body_pos_w[:, self._body_ids]
        rotation = self._asset.data.body_quat_w[:, self._body_ids]
        local = position.new_tensor(FINGER_PAD_OFFSET_LOCAL).view(1, 1, 3)
        local = local.expand(self.num_envs, 2, 3)
        offset = math_utils.quat_apply(
            rotation.reshape(-1, 4), local.reshape(-1, 3)
        ).reshape_as(local)
        return position + offset, offset

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != (self.num_envs, 7):
            raise ValueError(f"Expected residual shape (N,7), got {actions.shape}")
        residual = torch.nan_to_num(actions).clamp(-1.0, 1.0)
        self._raw_actions.copy_(residual)
        trajectory_steps = self._reference_step.detach().cpu().tolist()
        references = [
            _interpolate(GRASP_KEYFRAMES, int(step), self.device)
            for step in trajectory_steps
        ]
        reference_arm = torch.stack([value[0] for value in references])
        reference_fingers = torch.stack([value[1] for value in references])
        pad_position, pad_offset = self._pad_geometry()
        center = pad_position.mean(dim=1)
        left = _force(self._env.scene["left_finger_object_contact"])
        right = _force(self._env.scene["right_finger_object_contact"])
        bilateral = (
            (left >= self.cfg.contact_force_n)
            & (right >= self.cfg.contact_force_n)
        )
        self._contact_streak[:] = torch.where(
            bilateral,
            self._contact_streak + 1,
            torch.zeros_like(self._contact_streak),
        )
        balance = torch.minimum(left, right) / torch.maximum(
            torch.maximum(left, right), torch.full_like(left, 1.0e-6)
        )
        new_retention = (
            (self._contact_streak >= self.cfg.retention_steps)
            & (balance >= self.cfg.retention_balance)
            & (self._reference_step >= 118)
            & (~self._retention_latched)
        )
        if torch.any(new_retention):
            self._retention_latched |= new_retention
            object_position = self._env.scene["grasp_object"].data.root_pos_w
            self._retention_relation[new_retention] = (
                object_position[new_retention] - center[new_retention]
            )
            self._retention_arm_anchor[new_retention] = (
                self._asset.data.joint_pos[new_retention][:, self._arm_ids]
            )
            self._retention_reference_anchor[new_retention] = (
                reference_arm[new_retention]
            )
            self._retention_reference_step[new_retention] = (
                self._reference_step[new_retention]
            )
            gap = self._asset.data.joint_pos[
                new_retention
            ][:, self._finger_ids].abs().sum(dim=1)
            closure = (1.0 - gap / (2.0 * self.cfg.open_aperture)).clamp(
                0.0, 1.0
            )
            self._retention_closure[new_retention] = (
                closure + 0.004 / self.cfg.open_aperture
            ).clamp_max(1.0 - 0.002 / self.cfg.open_aperture)

        transfer_elapsed = (
            self._reference_step - self._retention_reference_step
        ).clamp_min(0).float()
        transfer_blend = (1.0 - transfer_elapsed / 100.0).clamp(0.0, 1.0)
        acquisition_bias = (
            self._retention_arm_anchor - self._retention_reference_anchor
        )
        nominal_arm = torch.where(
            self._retention_latched.unsqueeze(1),
            reference_arm + transfer_blend.unsqueeze(1) * acquisition_bias,
            reference_arm,
        )
        relation_reference = torch.stack(
            [
                _interpolate(RELATION_KEYFRAMES, int(step), self.device)[0]
                for step in trajectory_steps
            ]
        )
        desired_relation = torch.where(
            self._retention_latched.unsqueeze(1),
            self._retention_relation,
            relation_reference,
        )
        position_error = (
            self._env.scene["grasp_object"].data.root_pos_w
            - desired_relation
            - center
        )
        active = self._reference_step >= RELATION_KEYFRAMES[0][0]
        position_error = torch.where(
            active.unsqueeze(1), position_error, torch.zeros_like(position_error)
        )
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
            torch.linalg.solve(system, 0.70 * position_error.unsqueeze(-1)),
        ).squeeze(-1).clamp(-0.10, 0.10)
        iterative = (
            (self._reference_step >= 124) & (~self._retention_latched)
        )
        corrected = nominal_arm + 0.55 * joint_delta
        ingress = self._asset.data.joint_pos[:, self._arm_ids] + 0.35 * joint_delta
        nominal_arm = torch.where(iterative.unsqueeze(1), ingress, corrected)
        limits = self._asset.data.soft_joint_pos_limits[:, self._arm_ids]
        nominal_arm = torch.maximum(
            torch.minimum(nominal_arm, limits[:, :, 1]), limits[:, :, 0]
        )

        aperture = 0.5 * (
            reference_fingers[:, 0] - reference_fingers[:, 1]
        )
        nominal_closure = (1.0 - aperture / self.cfg.open_aperture).clamp(
            0.0, 1.0
        )
        tighten = self._retention_latched & (
            (left < self.cfg.retention_force_n)
            | (right < self.cfg.retention_force_n)
        )
        self._retention_closure[:] = torch.where(
            tighten,
            (
                self._retention_closure
                + 0.00025 / self.cfg.open_aperture
            ).clamp_max(1.0 - 0.002 / self.cfg.open_aperture),
            self._retention_closure,
        )
        nominal_closure = torch.where(
            self._retention_latched,
            self._retention_closure,
            nominal_closure,
        )
        default_arm = self._asset.data.default_joint_pos[:, self._arm_ids]
        teacher_arm = ((nominal_arm - default_arm) / self._arm_scale).clamp(
            -1.0, 1.0
        )
        self._teacher_actions[:, :6] = teacher_arm
        self._teacher_actions[:, 6] = 2.0 * nominal_closure - 1.0
        self._processed_actions[:, :6] = (
            teacher_arm + self.cfg.arm_residual_scale * residual[:, :6]
        ).clamp(-1.0, 1.0)
        self._processed_actions[:, 6] = (
            self._teacher_actions[:, 6]
            + self.cfg.gripper_residual_scale * residual[:, 6]
        ).clamp(-1.0, 1.0)
        can_advance = (
            (self._reference_step < 124) | self._retention_latched
        )
        self._reference_step[:] = torch.where(
            can_advance,
            (self._reference_step + 1).clamp_max(
                self.cfg.trajectory_end_step
            ),
            self._reference_step,
        )
        self._publish()

    def apply_actions(self) -> None:
        default_arm = self._asset.data.default_joint_pos[:, self._arm_ids]
        arm_target = default_arm + self._processed_actions[:, :6] * self._arm_scale
        limits = self._asset.data.soft_joint_pos_limits[:, self._arm_ids]
        self._arm_target[:] = torch.maximum(
            torch.minimum(arm_target, limits[:, :, 1]), limits[:, :, 0]
        )
        closure = 0.5 * (self._processed_actions[:, 6] + 1.0)
        aperture = self.cfg.open_aperture * (1.0 - closure)
        finger_target = torch.stack((aperture, -aperture), dim=1)
        finger_limits = self._asset.data.soft_joint_pos_limits[
            :, self._finger_ids
        ]
        self._finger_target[:] = torch.maximum(
            torch.minimum(finger_target, finger_limits[:, :, 1]),
            finger_limits[:, :, 0],
        )
        self._asset.set_joint_position_target(
            self._arm_target, joint_ids=self._arm_ids
        )
        self._asset.set_joint_position_target(
            self._finger_target, joint_ids=self._finger_ids
        )
        self._env.tandem_gripper_closure = closure.detach().clone()
        self._env.tandem_gripper_target = self._finger_target.detach().clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(
                self.num_envs, device=self.device, dtype=torch.long
            )
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._teacher_actions[ids] = 0.0
        self._reference_step[ids] = 0
        self._contact_streak[ids] = 0
        self._retention_latched[ids] = False
        self._retention_relation[ids] = 0.0
        self._retention_reference_step[ids] = 0
        self._retention_closure[ids] = 0.0
        self._arm_target[ids] = self._asset.data.default_joint_pos[ids][
            :, self._arm_ids
        ]
        self._finger_target[ids] = self._asset.data.default_joint_pos[ids][
            :, self._finger_ids
        ]
        self._retention_arm_anchor[ids] = self._arm_target[ids]
        self._retention_reference_anchor[ids] = self._arm_target[ids]
        self._publish()

    def _publish(self) -> None:
        self._env.tandem_grasp_reference_step = self._reference_step.clone()
        self._env.tandem_grasp_retention_latched = (
            self._retention_latched.clone()
        )
        self._env.tandem_grasp_teacher_action = (
            self._teacher_actions.detach().clone()
        )
        self._env.tandem_grasp_residual_action = (
            self._raw_actions.detach().clone()
        )
