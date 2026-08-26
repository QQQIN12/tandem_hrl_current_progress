"""Replay the validated grasp keyframes through the seven policy actions.

This is an action-contract diagnostic, not a trained policy result.  The
reference's asymmetric two-finger targets are projected to the deployable
one-dimensional aperture command, and that projection is reported explicitly.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--hold_steps", type=int, default=180)
parser.add_argument("--trajectory_end_step", type=int, default=180)
parser.add_argument("--randomized_basin", action="store_true")
parser.add_argument("--retention_servo", action="store_true")
parser.add_argument("--closed_loop_alignment", action="store_true")
parser.add_argument("--event_gated_progress", action="store_true")
parser.add_argument("--iterative_ingress", action="store_true")
parser.add_argument("--save_dataset", action="store_true")
parser.add_argument("--student_checkpoint", type=Path)
parser.add_argument("--student_blend", type=float, default=0.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
simulation_app = launcher.app

import torch
import isaaclab.utils.math as math_utils
from torch import nn
from isaaclab.envs import ManagerBasedRLEnv

from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (
    TANDEMGraspEventTracker,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.stationary_grasp_env_cfg import (
    TANDEMStationaryGraspEnvCfg,
)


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
ARM_SCALES = (0.8, 1.5, 0.8, 1.5, 1.6, 0.8)
OPEN_APERTURE = 0.034
RETENTION_APERTURE_STEP_M = 0.00025
RETENTION_INITIAL_TIGHTEN_M = 0.004
RETENTION_FORCE_TARGET_N = 0.24
RETENTION_TRANSFER_STEPS = 100
FINGER_PAD_OFFSET_LOCAL = (0.0, -0.03825, 0.01325)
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


def _interpolate(step: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    if step <= GRASP_KEYFRAMES[0][0]:
        left = right = GRASP_KEYFRAMES[0]
        alpha = 0.0
    elif step >= GRASP_KEYFRAMES[-1][0]:
        left = right = GRASP_KEYFRAMES[-1]
        alpha = 0.0
    else:
        for index in range(len(GRASP_KEYFRAMES) - 1):
            left = GRASP_KEYFRAMES[index]
            right = GRASP_KEYFRAMES[index + 1]
            if left[0] <= step <= right[0]:
                alpha = (step - left[0]) / float(right[0] - left[0])
                break
    arm = torch.lerp(
        torch.tensor(left[1], device=device),
        torch.tensor(right[1], device=device),
        alpha,
    )
    fingers = torch.lerp(
        torch.tensor(left[2], device=device),
        torch.tensor(right[2], device=device),
        alpha,
    )
    return arm, fingers


def _interpolate_relation(step: int, device: str) -> torch.Tensor:
    if step <= RELATION_KEYFRAMES[0][0]:
        left = right = RELATION_KEYFRAMES[0]
        alpha = 0.0
    elif step >= RELATION_KEYFRAMES[-1][0]:
        left = right = RELATION_KEYFRAMES[-1]
        alpha = 0.0
    else:
        for index in range(len(RELATION_KEYFRAMES) - 1):
            left = RELATION_KEYFRAMES[index]
            right = RELATION_KEYFRAMES[index + 1]
            if left[0] <= step <= right[0]:
                alpha = (step - left[0]) / float(right[0] - left[0])
                break
    return torch.lerp(
        torch.tensor(left[1], device=device),
        torch.tensor(right[1], device=device),
        alpha,
    )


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


def _finger_pad_geometry(
    robot, finger_body_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    position = robot.data.body_pos_w[:, finger_body_ids]
    rotation = robot.data.body_quat_w[:, finger_body_ids]
    local = position.new_tensor(FINGER_PAD_OFFSET_LOCAL).view(1, 1, 3)
    local = local.expand(position.shape[0], 2, 3)
    offset = math_utils.quat_apply(
        rotation.reshape(-1, 4), local.reshape(-1, 3)
    ).reshape_as(local)
    return position + offset, offset


def _wilson95(successes: int, trials: int) -> list[float]:
    if trials <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(
        p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _contact_force(sensor) -> torch.Tensor:
    forces = sensor.data.force_matrix_w
    if forces is None:
        forces = sensor.data.net_forces_w
    return torch.linalg.vector_norm(
        forces.reshape(forces.shape[0], -1, 3), dim=-1
    ).amax(dim=1)


def _load_student(path: Path, device: str):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    actor = nn.Sequential(
        nn.Linear(int(checkpoint["observation_dim"]), 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, int(checkpoint["action_dim"])),
    ).to(device)
    actor.load_state_dict(checkpoint["actor"], strict=True)
    actor.eval()
    return (
        actor,
        checkpoint["observation_mean"].to(device),
        checkpoint["observation_std"].to(device),
    )


def main() -> None:
    cfg = TANDEMStationaryGraspEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.scene.env_spacing = 4.0
    cfg.scene.replicate_physics = True
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.episode_length_s = 30.0
    if not args.randomized_basin:
        for key in ("x", "y", "yaw"):
            cfg.events.reset_object.params["pose_range"][key] = (0.0, 0.0)
    print("TANDEM_STATIONARY_REFERENCE_MARKER cfg_ready", flush=True)
    env = ManagerBasedRLEnv(cfg=cfg)
    print("TANDEM_STATIONARY_REFERENCE_MARKER env_constructed", flush=True)
    observation, _ = env.reset()
    print("TANDEM_STATIONARY_REFERENCE_MARKER reset_complete", flush=True)

    robot = env.scene["robot"]
    arm_ids, _ = robot.find_joints(
        [f"joint{index}" for index in range(1, 7)], preserve_order=True
    )
    finger_body_ids, _ = robot.find_bodies(
        ["link7", "link8"], preserve_order=True
    )
    arm_ids = torch.as_tensor(arm_ids, device=env.device, dtype=torch.long)
    finger_body_ids = torch.as_tensor(
        finger_body_ids, device=env.device, dtype=torch.long
    )
    jacobian_body_ids = finger_body_ids.clone()
    jacobians = robot.root_physx_view.get_jacobians()
    if robot.is_fixed_base:
        jacobian_joint_offset = 0
        jacobian_body_ids -= 1
    else:
        jacobian_joint_offset = 6
    dls_identity = torch.eye(3, device=env.device).unsqueeze(0)
    default_arm = robot.data.default_joint_pos[:, arm_ids]
    scales = torch.tensor(ARM_SCALES, device=env.device).view(1, 6)
    tracker = TANDEMGraspEventTracker(env)
    tracker.reset()
    if not 0.0 <= args.student_blend <= 1.0:
        raise ValueError("student_blend must be in [0, 1]")
    student = None
    if args.student_checkpoint is not None:
        student = _load_student(args.student_checkpoint, env.device)
    if args.student_blend > 0.0 and student is None:
        raise ValueError("student_blend requires student_checkpoint")
    first_secure = torch.full(
        (env.num_envs,), -1, device=env.device, dtype=torch.long
    )
    first_lift = torch.full_like(first_secure, -1)
    max_lift = torch.zeros(env.num_envs, device=env.device)
    max_tilt = torch.zeros_like(max_lift)
    max_finger_center_projection = 0.0
    terminated_count = 0
    truncated_count = 0
    retention_latched = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.bool
    )
    retention_closure = torch.zeros(env.num_envs, device=env.device)
    reference_step = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.long
    )
    retention_relation = torch.zeros(env.num_envs, 3, device=env.device)
    retention_arm_anchor = default_arm.clone()
    retention_reference_anchor = default_arm.clone()
    retention_reference_step = torch.zeros_like(reference_step)
    dataset_observations: list[torch.Tensor] = []
    dataset_actions: list[torch.Tensor] = []
    dataset_executed_actions: list[torch.Tensor] = []
    dataset_reference_steps: list[torch.Tensor] = []
    trajectory_end_step = min(
        max(args.trajectory_end_step, 0), GRASP_KEYFRAMES[-1][0]
    )
    total_steps = (
        trajectory_end_step
        + args.hold_steps
        + (120 if args.event_gated_progress else 0)
    )

    for step in range(total_steps):
        if args.event_gated_progress:
            trajectory_steps = reference_step.detach().cpu().tolist()
        else:
            reference_step.fill_(min(step, trajectory_end_step))
            trajectory_steps = reference_step.detach().cpu().tolist()
        references = [
            _interpolate(int(index), env.device)
            for index in trajectory_steps
        ]
        arm_target = torch.stack([item[0] for item in references])
        reference_arm_target = arm_target.clone()
        finger_target = torch.stack([item[1] for item in references])
        if args.retention_servo:
            transfer_elapsed = (
                reference_step - retention_reference_step
            ).clamp_min(0).float()
            transfer_blend = (
                1.0 - transfer_elapsed / float(RETENTION_TRANSFER_STEPS)
            ).clamp(0.0, 1.0)
            acquisition_bias = (
                retention_arm_anchor - retention_reference_anchor
            )
            continuous_target = reference_arm_target + (
                transfer_blend.unsqueeze(1) * acquisition_bias
            )
            arm_target = torch.where(
                retention_latched.unsqueeze(1),
                continuous_target,
                arm_target,
            )
        if args.closed_loop_alignment:
            grasp_object = env.scene["grasp_object"]
            pad_position, pad_offset = _finger_pad_geometry(
                robot, finger_body_ids
            )
            gripper_center = pad_position.mean(dim=1)
            relation_reference = torch.stack(
                [
                    _interpolate_relation(int(index), env.device)
                    for index in trajectory_steps
                ]
            )
            desired_relation = torch.where(
                retention_latched.unsqueeze(1),
                retention_relation,
                relation_reference,
            )
            position_error = (
                grasp_object.data.root_pos_w
                - desired_relation
                - gripper_center
            )
            alignment_active = reference_step >= RELATION_KEYFRAMES[0][0]
            position_error = torch.where(
                alignment_active.unsqueeze(1),
                position_error,
                torch.zeros_like(position_error),
            )
            jacobians = robot.root_physx_view.get_jacobians()
            pad_jacobians = []
            for side in range(2):
                body_jacobian = jacobians[
                    :,
                    int(jacobian_body_ids[side].item()),
                    :6,
                    arm_ids + jacobian_joint_offset,
                ]
                linear = body_jacobian[:, :3]
                angular = body_jacobian[:, 3:6]
                pad_jacobians.append(
                    linear - torch.bmm(_skew(pad_offset[:, side]), angular)
                )
            center_jacobian = 0.5 * (
                pad_jacobians[0] + pad_jacobians[1]
            )
            transpose = center_jacobian.transpose(1, 2)
            system = torch.bmm(center_jacobian, transpose) + (
                0.035**2
            ) * dls_identity
            joint_delta = torch.bmm(
                transpose,
                torch.linalg.solve(
                    system, 0.70 * position_error.unsqueeze(-1)
                ),
            ).squeeze(-1)
            joint_delta.clamp_(-0.10, 0.10)
            iterative = (
                args.iterative_ingress
                & args.event_gated_progress
                & (reference_step >= 124)
                & (~retention_latched)
            )
            corrected_reference = arm_target + 0.55 * joint_delta
            ingress_target = (
                robot.data.joint_pos[:, arm_ids] + 0.35 * joint_delta
            )
            arm_target = torch.where(
                iterative.unsqueeze(1), ingress_target, corrected_reference
            )
            limits = robot.data.soft_joint_pos_limits[:, arm_ids]
            arm_target = torch.maximum(
                torch.minimum(arm_target, limits[:, :, 1]),
                limits[:, :, 0],
            )
        action = torch.zeros(env.num_envs, 7, device=env.device)
        action[:, :6] = ((arm_target - default_arm) / scales).clamp(-1.0, 1.0)
        aperture = 0.5 * (finger_target[:, 0] - finger_target[:, 1])
        closure = (1.0 - aperture / OPEN_APERTURE).clamp(0.0, 1.0)
        if args.retention_servo:
            left_force = _contact_force(
                env.scene["left_finger_object_contact"]
            )
            right_force = _contact_force(
                env.scene["right_finger_object_contact"]
            )
            tighten = retention_latched & (
                (left_force < RETENTION_FORCE_TARGET_N)
                | (right_force < RETENTION_FORCE_TARGET_N)
            )
            retention_closure[:] = torch.where(
                tighten,
                (
                    retention_closure
                    + RETENTION_APERTURE_STEP_M / OPEN_APERTURE
                ).clamp_max(1.0 - 0.002 / OPEN_APERTURE),
                retention_closure,
            )
            closure = torch.where(
                retention_latched, retention_closure, closure
            )
        action[:, 6] = 2.0 * closure - 1.0
        teacher_action = action.clone()
        if student is not None:
            actor, student_mean, student_std = student
            with torch.inference_mode():
                student_action = actor(
                    (observation["policy"] - student_mean) / student_std
                ).clamp(-1.0, 1.0)
            action = (
                (1.0 - args.student_blend) * teacher_action
                + args.student_blend * student_action
            ).clamp(-1.0, 1.0)
        if args.save_dataset:
            dataset_observations.append(
                observation["policy"].detach().clone()
            )
            dataset_actions.append(teacher_action.detach().clone())
            dataset_executed_actions.append(action.detach().clone())
            dataset_reference_steps.append(reference_step.detach().clone())
        finger_center = 0.5 * (finger_target[:, 0] + finger_target[:, 1])
        max_finger_center_projection = max(
            max_finger_center_projection,
            float(finger_center.abs().max().item()),
        )
        observation, _, terminated, truncated, _ = env.step(action)
        terminated_count += int(terminated.sum().item())
        truncated_count += int(truncated.sum().item())
        tracker.update()
        new_retention = tracker.secure_grasp & (~retention_latched)
        if args.retention_servo and torch.any(new_retention):
            retention_latched |= new_retention
            pad_position, _ = _finger_pad_geometry(robot, finger_body_ids)
            retention_relation[new_retention] = (
                env.scene["grasp_object"].data.root_pos_w[new_retention]
                - pad_position.mean(dim=1)[new_retention]
            )
            retention_arm_anchor[new_retention] = robot.data.joint_pos[
                new_retention
            ][:, arm_ids]
            retention_reference_anchor[new_retention] = (
                reference_arm_target[new_retention]
            )
            retention_reference_step[new_retention] = reference_step[
                new_retention
            ]
            retention_closure[new_retention] = (
                closure[new_retention]
                + RETENTION_INITIAL_TIGHTEN_M / OPEN_APERTURE
            ).clamp_max(1.0 - 0.002 / OPEN_APERTURE)
        new_secure = (first_secure < 0) & tracker.secure_grasp
        first_secure[new_secure] = step
        new_lift = (first_lift < 0) & tracker.lift
        first_lift[new_lift] = step
        max_lift = torch.maximum(max_lift, tracker.object_lift_m)
        gravity = robot.data.projected_gravity_b
        tilt = torch.asin(
            torch.linalg.vector_norm(gravity[:, :2], dim=1).clamp(0.0, 1.0)
        )
        max_tilt = torch.maximum(max_tilt, tilt)
        if args.event_gated_progress:
            can_advance = (reference_step < 124) | retention_latched
            reference_step[:] = torch.where(
                can_advance,
                (reference_step + 1).clamp_max(trajectory_end_step),
                reference_step,
            )

    final_lift = tracker.object_lift_m
    retained = (
        tracker.secure_memory
        & tracker.lift_memory
        & tracker.secure_grasp
        & (final_lift >= 0.02)
    )
    secure_count = int(tracker.secure_memory.sum().item())
    lift_count = int(tracker.lift_memory.sum().item())
    retained_count = int(retained.sum().item())
    summary = {
        "status": "complete",
        "test_kind": "reference_keyframes_through_seven_policy_actions",
        "seed": args.seed,
        "num_envs": env.num_envs,
        "steps": total_steps,
        "trajectory_end_step": trajectory_end_step,
        "randomized_basin": bool(args.randomized_basin),
        "retention_servo": bool(args.retention_servo),
        "retention_latched_count": int(retention_latched.sum().item()),
        "closed_loop_alignment": bool(args.closed_loop_alignment),
        "event_gated_progress": bool(args.event_gated_progress),
        "iterative_ingress": bool(args.iterative_ingress),
        "student_checkpoint": (
            None
            if args.student_checkpoint is None
            else str(args.student_checkpoint)
        ),
        "student_blend": args.student_blend,
        "final_reference_step": reference_step.cpu().tolist(),
        "action_dim": env.action_manager.total_action_dim,
        "base_policy_action_dim": 0,
        "wheel_target_abs_max": float(
            env.tandem_stationary_wheel_target.abs().max().item()
        ),
        "asymmetric_finger_center_projection_max_m": (
            max_finger_center_projection
        ),
        "first_secure_step": first_secure.cpu().tolist(),
        "first_lift_step": first_lift.cpu().tolist(),
        "secure_memory": tracker.secure_memory.cpu().tolist(),
        "lift_memory": tracker.lift_memory.cpu().tolist(),
        "final_secure": tracker.secure_grasp.cpu().tolist(),
        "final_lift_m": final_lift.cpu().tolist(),
        "retained_success": retained.cpu().tolist(),
        "secure_count": secure_count,
        "lift_count": lift_count,
        "retained_count": retained_count,
        "secure_rate": secure_count / env.num_envs,
        "lift_rate": lift_count / env.num_envs,
        "retained_rate": retained_count / env.num_envs,
        "secure_wilson95": _wilson95(secure_count, env.num_envs),
        "lift_wilson95": _wilson95(lift_count, env.num_envs),
        "retained_wilson95": _wilson95(retained_count, env.num_envs),
        "max_lift_m": max_lift.cpu().tolist(),
        "max_tilt_rad": max_tilt.cpu().tolist(),
        "terminated_count": terminated_count,
        "truncated_count": truncated_count,
        "physics_parameter_sweep": False,
        "claim": "action-interface diagnostic only; not a learned policy",
    }
    if args.save_dataset:
        summary["dataset_observation_shape"] = [
            env.num_envs,
            total_steps,
            int(dataset_observations[0].shape[1]),
        ]
        summary["dataset_action_shape"] = [
            env.num_envs,
            total_steps,
            7,
        ]
        summary["dataset_successful_trajectories"] = retained_count
    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_dataset:
        torch.save(
            {
                "observations": torch.stack(
                    dataset_observations, dim=1
                ).cpu(),
                "actions": torch.stack(dataset_actions, dim=1).cpu(),
                "executed_actions": torch.stack(
                    dataset_executed_actions, dim=1
                ).cpu(),
                "reference_steps": torch.stack(
                    dataset_reference_steps, dim=1
                ).cpu(),
                "retained_success": retained.cpu(),
                "seed": args.seed,
                "randomized_basin": bool(args.randomized_basin),
                "policy_action_layout": [
                    "arm_joint_target_6",
                    "gripper_closure_1",
                ],
                "counts_as_policy_evaluation": False,
                "label_kind": "teacher_action_at_visited_state",
                "student_blend": args.student_blend,
            },
            args.output / "teacher_dataset.pt",
        )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "TANDEM_STATIONARY_REFERENCE_MARKER complete "
        f"secure={tracker.secure_memory.tolist()} "
        f"lift={tracker.lift_memory.tolist()} "
        f"max_lift={max_lift.tolist()}",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
