"""Runbook P2-SO-C1 deterministic physical feasibility probe.

The probe starts from the validated C0 natural grasp trajectory, carries the
same dynamic rigid object to a nearby curriculum platform, descends, opens the
physical gripper, retracts, and waits for contact-conditioned settle events.
It is a scripted Skill teacher/feasibility test, not a learned-policy result.
No object pose is written after reset.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=760)
parser.add_argument("--seed", type=int, default=71)
parser.add_argument("--target_y", type=float, default=0.24)
parser.add_argument(
    "--release_mode", choices=("atomic", "readiness"), default="atomic"
)
parser.add_argument(
    "--pose_mode", choices=("position3d", "pose6d"), default="position3d"
)
parser.add_argument(
    "--handoff_gate",
    choices=("legacy_latched_end", "current_physical"),
    default="legacy_latched_end",
)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (  # noqa: E402
    TANDEMGraspEventTracker,
    _asset_position_w,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.residual_grasp_actions import (  # noqa: E402
    TANDEMResidualGraspAction,
    _force,
    _skew,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.scene_cfg import (  # noqa: E402
    OBJECT_START_POSITION,
)


class TANDEMStaticPlaceFeasibilityAction(TANDEMResidualGraspAction):
    """C0 grasp followed by a Cartesian DLS place teacher."""

    def __init__(self, cfg, env) -> None:
        print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER action_init_enter", flush=True)
        super().__init__(cfg, env)
        print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER action_parent_ready", flush=True)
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
        self._release_triggered = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._release_step = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._place_anchor_quat = torch.zeros(
            self.num_envs, 4, device=self.device
        )
        self._place_anchor_quat[:, 0] = 1.0
        self._place_anchor_arm = torch.zeros(
            self.num_envs, 6, device=self.device
        )
        self._place_anchor_fingers = torch.zeros(
            self.num_envs, 2, device=self.device
        )
        self._place_anchor_object_quat = torch.zeros(
            self.num_envs, 4, device=self.device
        )
        self._place_anchor_object_quat[:, 0] = 1.0
        self._place_anchor_robot_root = torch.zeros(
            self.num_envs, 7, device=self.device
        )
        self._handoff_current_bilateral = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._handoff_current_secure = torch.zeros_like(
            self._handoff_current_bilateral
        )
        self._handoff_current_lift = torch.zeros_like(
            self._handoff_current_bilateral
        )
        self._handoff_force = torch.zeros(
            self.num_envs, 2, device=self.device
        )
        self._handoff_slip = torch.zeros(self.num_envs, device=self.device)
        self._I6 = torch.eye(6, device=self.device).unsqueeze(0)
        print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER action_init_done", flush=True)

    @staticmethod
    def _blend(start: torch.Tensor, end: torch.Tensor, alpha: torch.Tensor):
        return torch.lerp(start, end, alpha.clamp(0.0, 1.0).unsqueeze(1))

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        pad_position, _ = self._pad_geometry()
        pad_center = pad_position.mean(dim=1)
        object_position_now = self._env.scene["grasp_object"].data.root_pos_w
        left_force = _force(self._env.scene["left_finger_object_contact"])
        right_force = _force(self._env.scene["right_finger_object_contact"])
        bilateral_now = (
            (left_force >= float(self.cfg.contact_force_n))
            & (right_force >= float(self.cfg.contact_force_n))
        )
        force_balance = torch.minimum(left_force, right_force) / torch.maximum(
            torch.maximum(left_force, right_force),
            torch.full_like(left_force, 1.0e-6),
        )
        relation_now = object_position_now - pad_center
        relation_slip = torch.linalg.vector_norm(
            relation_now - self._retention_relation, dim=1
        )
        lift_now = (
            object_position_now[:, 2]
            - (
                self._env.scene.env_origins[:, 2]
                + float(OBJECT_START_POSITION[2])
            )
        ) >= 0.020
        secure_now = (
            self._retention_latched
            & bilateral_now
            & (force_balance >= float(self.cfg.retention_balance))
            & (relation_slip <= 0.045)
        )
        if args.handoff_gate == "current_physical":
            ready = (
                secure_now
                & lift_now
                & (self._reference_step >= 180)
            )
        else:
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
            self._place_anchor_quat[new] = self._asset.data.body_quat_w[
                new, int(self._body_ids[0].item())
            ]
            self._place_anchor_arm[new] = self._asset.data.joint_pos[
                new
            ][:, self._arm_ids]
            self._place_anchor_fingers[new] = self._asset.data.joint_pos[
                new
            ][:, self._finger_ids]
            self._place_anchor_object_quat[new] = self._env.scene[
                "grasp_object"
            ].data.root_quat_w[new]
            self._place_anchor_robot_root[new, :3] = self._asset.data.root_pos_w[
                new
            ]
            self._place_anchor_robot_root[new, 3:7] = self._asset.data.root_quat_w[
                new
            ]
            self._handoff_current_bilateral[new] = bilateral_now[new]
            self._handoff_current_secure[new] = secure_now[new]
            self._handoff_current_lift[new] = lift_now[new]
            self._handoff_force[new, 0] = left_force[new]
            self._handoff_force[new, 1] = right_force[new]
            self._handoff_slip[new] = relation_slip[new]
        self._place_step[:] = torch.where(
            ready, self._place_step + 1, self._place_step
        )
        if not torch.any(ready):
            self._publish_place()
            return

        step = self._place_step.float()
        target_root = _asset_position_w(self._env, "target_platform")
        support_object = target_root + target_root.new_tensor(
            (0.0, 0.0, 0.030 + 0.039 + 0.002)
        )
        release_object = support_object + support_object.new_tensor(
            (0.0, 0.0, 0.018)
        )
        hover_object = support_object + support_object.new_tensor((0.0, 0.0, 0.105))

        carry_alpha = (step / 150.0).clamp(0.0, 1.0)
        descend_alpha = ((step - 150.0) / 100.0).clamp(0.0, 1.0)
        desired_object = self._blend(
            self._place_anchor_object, hover_object, carry_alpha
        )
        desired_object = torch.where(
            (step >= 150.0).unsqueeze(1),
            self._blend(hover_object, release_object, descend_alpha),
            desired_object,
        )

        object_position = self._env.scene["grasp_object"].data.root_pos_w
        object_speed = torch.linalg.vector_norm(
            self._env.scene["grasp_object"].data.root_lin_vel_w, dim=1
        )
        release_pose_error = torch.linalg.vector_norm(
            object_position - release_object, dim=1
        )
        if args.release_mode == "atomic":
            release_ready = ready & (step >= 280.0)
        else:
            release_ready = (
                ready
                & (step >= 250.0)
                & (release_pose_error <= 0.030)
                & (object_speed <= 0.040)
            )
        new_release = release_ready & (~self._release_triggered)
        self._release_triggered |= new_release
        self._release_step[new_release] = self._place_step[new_release]

        pad_position, pad_offset = self._pad_geometry()
        center = pad_position.mean(dim=1)
        desired_center = desired_object - self._retention_relation
        release_elapsed = (
            self._place_step - self._release_step
        ).clamp_min(0).float()
        retract_alpha = ((release_elapsed - 15.0) / 80.0).clamp(0.0, 1.0)
        retract_alpha = torch.where(
            self._release_triggered,
            retract_alpha,
            torch.zeros_like(retract_alpha),
        )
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
        if args.pose_mode == "pose6d":
            current_quat = self._asset.data.body_quat_w[
                :, int(self._body_ids[0].item())
            ]
            quat_error = math_utils.quat_mul(
                self._place_anchor_quat, math_utils.quat_inv(current_quat)
            )
            quat_error = torch.where(
                (quat_error[:, :1] < 0.0), -quat_error, quat_error
            )
            orientation_error = math_utils.axis_angle_from_quat(quat_error)
            angular_jacobian = 0.5 * (
                jacobians[
                    :,
                    int(self._jacobian_body_ids[0].item()),
                    3:6,
                    self._arm_ids + self._joint_offset,
                ]
                + jacobians[
                    :,
                    int(self._jacobian_body_ids[1].item()),
                    3:6,
                    self._arm_ids + self._joint_offset,
                ]
            )
            pose_jacobian = torch.cat(
                (center_jacobian, angular_jacobian), dim=1
            )
            pose_error = torch.cat((0.75 * error, 0.35 * orientation_error), dim=1)
            transpose = pose_jacobian.transpose(1, 2)
            system = torch.bmm(pose_jacobian, transpose) + (0.050**2) * self._I6
            joint_delta = torch.bmm(
                transpose,
                torch.linalg.solve(system, pose_error.unsqueeze(-1)),
            ).squeeze(-1).clamp(-0.10, 0.10)
        else:
            transpose = center_jacobian.transpose(1, 2)
            system = (
                torch.bmm(center_jacobian, transpose)
                + (0.035**2) * self._I3
            )
            joint_delta = torch.bmm(
                transpose,
                torch.linalg.solve(system, 0.75 * error.unsqueeze(-1)),
            ).squeeze(-1).clamp(-0.10, 0.10)
        current_arm = self._asset.data.joint_pos[:, self._arm_ids]
        nominal_arm = current_arm + 0.38 * joint_delta
        limits = self._asset.data.soft_joint_pos_limits[:, self._arm_ids]
        nominal_arm = torch.maximum(
            torch.minimum(nominal_arm, limits[:, :, 1]), limits[:, :, 0]
        )
        default_arm = self._asset.data.default_joint_pos[:, self._arm_ids]
        teacher_arm = ((nominal_arm - default_arm) / self._arm_scale).clamp(
            -1.0, 1.0
        )

        nominal_closure = torch.where(
            self._release_triggered,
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

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        ids = self._ids_for_place(env_ids)
        self._place_started[ids] = False
        self._place_step[ids] = 0
        self._place_anchor_object[ids] = 0.0
        self._place_anchor_closure[ids] = 0.0
        self._release_triggered[ids] = False
        self._release_step[ids] = 0
        self._place_anchor_quat[ids] = 0.0
        self._place_anchor_quat[ids, 0] = 1.0
        self._place_anchor_arm[ids] = 0.0
        self._place_anchor_fingers[ids] = 0.0
        self._place_anchor_object_quat[ids] = 0.0
        self._place_anchor_object_quat[ids, 0] = 1.0
        self._place_anchor_robot_root[ids] = 0.0
        self._handoff_current_bilateral[ids] = False
        self._handoff_current_secure[ids] = False
        self._handoff_current_lift[ids] = False
        self._handoff_force[ids] = 0.0
        self._handoff_slip[ids] = 0.0
        self._publish_place()

    def _ids_for_place(self, env_ids):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def _publish_place(self) -> None:
        self._env.tandem_place_started = self._place_started.clone()
        self._env.tandem_place_step = self._place_step.clone()
        self._env.tandem_place_release_triggered = self._release_triggered.clone()


task_id = "TANDEM-HRL-ResidualStationaryGraspSkill-v0"
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.scene.replicate_physics = True
cfg.episode_length_s = max(35.0, float(args.steps) / 30.0 + 2.0)
cfg.seed = int(args.seed)
cfg.log_dir = str(args.output)
cfg.actions.grasp_residual.class_type = TANDEMStaticPlaceFeasibilityAction
cfg.scene.target_platform.init_state.pos = (-0.40, float(args.target_y), 0.70)
for key in ("x", "y", "yaw"):
    cfg.events.reset_object.params["pose_range"][key] = (0.0, 0.0)

print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER env_make_enter", flush=True)
try:
    env = gym.make(task_id, cfg=cfg).unwrapped
except BaseException:
    print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER env_make_exception", flush=True)
    traceback.print_exc()
    app.close()
    raise
print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER env_make_done", flush=True)
print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER tracker_init_enter", flush=True)
tracker = TANDEMGraspEventTracker(env)
print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER tracker_init_done", flush=True)
robot = env.scene["robot"]
grasp_object = env.scene["grasp_object"]
action_term = env.action_manager._terms["grasp_residual"]
output = args.output
output.mkdir(parents=True, exist_ok=True)
print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER runtime_enter", flush=True)

try:
    env.reset()
    print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER reset_done", flush=True)
    tracker.reset()
    actions = torch.zeros(env.num_envs, 7, device=env.device)
    memories = {
        name: torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        for name in (
            "bilateral",
            "secure",
            "lift",
            "target_support",
            "release",
            "settled",
            "placement",
            "drop",
        )
    }
    collision_steps = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.long
    )
    termination_rows = torch.zeros_like(collision_steps)
    max_place_error = torch.zeros(env.num_envs, device=env.device)

    for _ in range(int(args.steps)):
        _, _, terminated, truncated, _ = env.step(actions)
        tracker.update()
        memories["bilateral"] |= tracker.bilateral_contact
        memories["secure"] |= tracker.secure_memory
        memories["lift"] |= tracker.lift_memory
        memories["target_support"] |= tracker.target_support
        memories["release"] |= tracker.release_memory
        memories["settled"] |= tracker.settled_memory
        memories["placement"] |= tracker.placement_valid
        memories["drop"] |= tracker.drop_event
        collision_steps += tracker.finger_platform_collision.long()
        termination_rows += (terminated | truncated).long()
        target_xy = _asset_position_w(env, "target_platform")[:, :2]
        place_error = torch.linalg.vector_norm(
            grasp_object.data.root_pos_w[:, :2] - target_xy, dim=1
        )
        max_place_error = torch.maximum(max_place_error, place_error)

    final_target_xy = _asset_position_w(env, "target_platform")[:, :2]
    final_xy_error = torch.linalg.vector_norm(
        grasp_object.data.root_pos_w[:, :2] - final_target_xy, dim=1
    )
    summary = {
        "status": "complete",
        "test_kind": "scripted_natural_grasp_to_physical_static_place_feasibility",
        "counts_as_learned_policy_evaluation": False,
        "object_pose_writes_after_reset": False,
        "physics_parameter_sweep": False,
        "seed": int(args.seed),
        "num_envs": int(env.num_envs),
        "steps": int(args.steps),
        "local_target_position": [-0.40, float(args.target_y), 0.70],
        "release_mode": args.release_mode,
        "pose_mode": args.pose_mode,
        "handoff_gate": args.handoff_gate,
        "far_mainline_target_unchanged_in_source": [0.65, 0.45, 0.82],
        "place_started_count": int(action_term._place_started.sum().item()),
        "max_place_step": int(action_term._place_step.max().item()),
        "release_triggered_count": int(
            action_term._release_triggered.sum().item()
        ),
        "handoff_snapshot": {
            "robot_root_pos_quat_w": action_term._place_anchor_robot_root
            .detach()
            .cpu()
            .tolist(),
            "arm_joint_pos": action_term._place_anchor_arm.detach()
            .cpu()
            .tolist(),
            "finger_joint_pos": action_term._place_anchor_fingers.detach()
            .cpu()
            .tolist(),
            "object_pos_w": action_term._place_anchor_object.detach()
            .cpu()
            .tolist(),
            "object_quat_w": action_term._place_anchor_object_quat.detach()
            .cpu()
            .tolist(),
            "current_bilateral": action_term._handoff_current_bilateral.detach()
            .cpu()
            .tolist(),
            "current_secure": action_term._handoff_current_secure.detach()
            .cpu()
            .tolist(),
            "current_lift": action_term._handoff_current_lift.detach()
            .cpu()
            .tolist(),
            "finger_object_force_n": action_term._handoff_force.detach()
            .cpu()
            .tolist(),
            "object_gripper_slip_m": action_term._handoff_slip.detach()
            .cpu()
            .tolist(),
        },
        "event_counts": {
            key: int(value.sum().item()) for key, value in memories.items()
        },
        "event_per_env": {
            key: value.detach().cpu().tolist() for key, value in memories.items()
        },
        "final_xy_error_m": final_xy_error.detach().cpu().tolist(),
        "final_object_z_m": grasp_object.data.root_pos_w[:, 2]
        .detach()
        .cpu()
        .tolist(),
        "final_object_linear_speed_mps": torch.linalg.vector_norm(
            grasp_object.data.root_lin_vel_w, dim=1
        )
        .detach()
        .cpu()
        .tolist(),
        "final_object_angular_speed_rps": torch.linalg.vector_norm(
            grasp_object.data.root_ang_vel_w, dim=1
        )
        .detach()
        .cpu()
        .tolist(),
        "finger_platform_collision_steps": collision_steps.detach()
        .cpu()
        .tolist(),
        "termination_rows": int(termination_rows.sum().item()),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "PHASE2_STATIC_PLACE_FEASIBILITY "
        f"started={summary['place_started_count']}/{env.num_envs} "
        f"target_support={summary['event_counts']['target_support']}/{env.num_envs} "
        f"release={summary['event_counts']['release']}/{env.num_envs} "
        f"settled={summary['event_counts']['settled']}/{env.num_envs} "
        f"placement={summary['event_counts']['placement']}/{env.num_envs}",
        flush=True,
    )
except BaseException as exc:
    print("PHASE2_STATIC_PLACE_FEASIBILITY_MARKER runtime_exception", flush=True)
    traceback.print_exc()
    output.mkdir(parents=True, exist_ok=True)
    (output / "exception.txt").write_text(
        f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
    )
    raise
finally:
    env.close()
    app.close()
