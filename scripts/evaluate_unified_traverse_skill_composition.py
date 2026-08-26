"""Fixed-seed full-column gate for one unified perceptive Traverse actor."""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--turn_checkpoint",
    type=Path,
    required=True,
    help="243D->16D learned Turn actor used only by the diagnostic oracle.",
)
parser.add_argument("--oracle_minimum_ahead_rise", type=float, default=0.13)
parser.add_argument("--oracle_activation_height_gain", type=float, default=0.04)
parser.add_argument("--oracle_cross_track_gain", type=float, default=0.30)
parser.add_argument("--oracle_maximum_target_yaw", type=float, default=0.35)
parser.add_argument("--oracle_turn_enter_error", type=float, default=0.10)
parser.add_argument("--oracle_turn_kp", type=float, default=1.5)
parser.add_argument("--oracle_maximum_turn_rate", type=float, default=0.40)
parser.add_argument("--envs_per_level", type=int, default=16)
parser.add_argument("--num_levels", type=int, default=4)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--step_height_min", type=float, default=0.02)
parser.add_argument("--step_height_max", type=float, default=0.08)
parser.add_argument("--out_json", type=Path, required=True)
parser.add_argument(
    "--stochastic_policy",
    action="store_true",
    help="Sample the actor distribution for diagnosis; never an acceptance gate.",
)
parser.add_argument(
    "--keep_domain_randomization",
    action="store_true",
    help="Retain configured material, dynamics, reset-wrench, gain and push randomization.",
)
parser.add_argument(
    "--disable_dr_event",
    action="append",
    default=[],
    help="Disable one named DR event while retaining the rest; repeatable.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


if int(args.num_levels) < 1:
    raise ValueError("num_levels must be positive")
LEVELS = tuple(range(int(args.num_levels)))


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = len(LEVELS) * int(args.envs_per_level)
cfg.scene.terrain.max_init_terrain_level = max(LEVELS)
cfg.curriculum.terrain_levels = None
if hasattr(cfg.curriculum, "last_riser_success"):
    cfg.curriculum.last_riser_success = None
if hasattr(cfg.curriculum, "last_riser_illegal_contact"):
    cfg.curriculum.last_riser_illegal_contact = None
cfg.seed = int(args.seed)
configured_x_range = tuple(
    cfg.events.logic_reset_base.params["pose_range"]["x"]
)
evaluation_reset_x = 0.5 * (
    float(configured_x_range[0]) + float(configured_x_range[1])
)
success_params = dict(
    cfg.terminations.terrain_first_riser_success.params
)
illegal_params = dict(cfg.terminations.logic_illegal_contact.params)
# Keep success under evaluator control so the terminal state is measured
# before ManagerBasedRLEnv automatically resets it.
cfg.terminations.terrain_first_riser_success = None
cfg.terminations.logic_illegal_contact = None
if not args.keep_domain_randomization:
    for event_name in (
        "logic_randomize_material",
        "logic_randomize_base_mass",
        "logic_randomize_other_mass",
        "logic_randomize_com",
        "logic_external_wrench",
        "logic_randomize_gains",
        "logic_push",
    ):
        setattr(cfg.events, event_name, None)
else:
    for event_name in args.disable_dr_event:
        if not hasattr(cfg.events, event_name):
            raise ValueError(f"Unknown DR event: {event_name}")
        setattr(cfg.events, event_name, None)
cfg.events.logic_reset_base.params["pose_range"] = {
    "x": (evaluation_reset_x, evaluation_reset_x),
    "y": (0.0, 0.0), "z": (0.0, 0.0),
    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
}
cfg.events.logic_reset_base.params["velocity_range"] = {
    axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
}
cfg.episode_length_s = max(
    float(cfg.episode_length_s),
    float(args.steps) * float(cfg.decimation) * float(cfg.sim.dt) + 1.0,
)

raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
runner.load(str(args.checkpoint.resolve()), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
turn_policy_nn = copy.deepcopy(policy_nn)
turn_payload = torch.load(
    args.turn_checkpoint.resolve(), map_location="cpu", weights_only=False
)
turn_state = turn_payload.get("model_state_dict", turn_payload)
turn_target = turn_policy_nn.state_dict()
turn_missing = sorted(set(turn_target) - set(turn_state))
turn_extra = sorted(set(turn_state) - set(turn_target))
turn_mismatched = sorted(
    key
    for key in set(turn_target) & set(turn_state)
    if turn_target[key].shape != turn_state[key].shape
)
if turn_missing or turn_extra or turn_mismatched:
    raise RuntimeError(
        "Turn checkpoint contract mismatch: "
        f"missing={turn_missing}, extra={turn_extra}, "
        f"mismatched={turn_mismatched}"
    )
turn_policy_nn.load_state_dict(turn_state, strict=True)
turn_policy_nn.eval()
base = env.unwrapped
robot = base.scene["robot"]


def center_terrain_height() -> torch.Tensor:
    hits = base.scene["height_scanner"].data.ray_hits_w[..., 2]
    scan = hits.reshape(base.num_envs, 11, 17)
    center = torch.nanmedian(
        scan[:, :, 7:10].reshape(base.num_envs, -1), dim=1
    ).values
    return torch.nan_to_num(center, nan=0.0, posinf=0.0, neginf=0.0)


try:
    terrain = base.scene.terrain
    terrain_type_count = int(terrain.terrain_origins.shape[1])
    if int(args.envs_per_level) != terrain_type_count:
        raise ValueError(
            "Full-column gate requires envs_per_level to equal terrain columns: "
            f"got {args.envs_per_level}, expected {terrain_type_count}"
        )
    assigned = torch.tensor(
        [level for level in LEVELS for _ in range(int(args.envs_per_level))],
        dtype=terrain.terrain_levels.dtype,
        device=base.device,
    )
    assigned_types = torch.tensor(
        [terrain_type for _ in LEVELS for terrain_type in range(terrain_type_count)],
        dtype=terrain.terrain_types.dtype,
        device=base.device,
    )
    terrain.terrain_levels[:] = assigned
    terrain.terrain_types[:] = assigned_types
    terrain.env_origins[:] = terrain.terrain_origins[assigned, assigned_types]
    obs, _ = env.reset()
    initial_x = robot.data.root_pos_w[:, 0].clone()
    initial_y = robot.data.root_pos_w[:, 1].clone()
    initial_root_z = robot.data.root_pos_w[:, 2].clone()
    initial_terrain_z = center_terrain_height().clone()
    initial_scan_hits = base.scene["height_scanner"].data.ray_hits_w[..., 2]
    initial_height_profile = torch.nan_to_num(
        initial_root_z[:, None, None]
        - initial_scan_hits.reshape(base.num_envs, 11, 17),
        nan=0.0,
        posinf=2.0,
        neginf=-2.0,
    ).median(dim=1).values
    initial_height_gradient = torch.diff(initial_height_profile, dim=1)
    initial_local_root = (
        robot.data.root_pos_w - terrain.env_origins
    ).clone()
    front_body_ids, _ = robot.find_bodies(
        ["FL_foot", "FR_foot"], preserve_order=True
    )
    wheel_joint_ids, wheel_joint_names = robot.find_joints(
        list(cfg.actions.wheel_vel.joint_names), preserve_order=True
    )
    if len(wheel_joint_ids) != 4:
        raise RuntimeError(
            f"Expected four wheel joints, got {wheel_joint_names}"
        )
    initial_front_relative_z = (
        robot.data.body_pos_w[:, front_body_ids, 2]
        - robot.data.root_pos_w[:, 2:3]
    ).clone()
    command_term = base.command_manager.get_term("locomotion")
    command_tensor = getattr(command_term, "vel_command_b", None)
    if not torch.is_tensor(command_tensor) or command_tensor.shape != (
        base.num_envs, 3
    ):
        raise RuntimeError("locomotion command tensor is unavailable")
    forward_command = command_tensor.clone()
    forward_command[:, 1:] = 0.0
    contact_sensor = base.scene[illegal_params["sensor_cfg"].name]
    contact_body_names = list(contact_sensor.body_names)
    bad_body_patterns = illegal_params["sensor_cfg"].body_names
    bad_body_ids = [
        index for index, name in enumerate(contact_body_names)
        if any(re.fullmatch(pattern, name) for pattern in bad_body_patterns)
    ]
    if not bad_body_ids:
        raise RuntimeError(
            f"No illegal-contact bodies resolved from {contact_body_names}"
        )
    illegal_threshold = float(illegal_params["threshold"])
    active = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    success = torch.zeros_like(active)
    failed = torch.zeros_like(active)
    illegal_contact = torch.zeros_like(active)
    terrain_out_of_bounds = torch.zeros_like(active)
    max_progress = torch.zeros(base.num_envs, device=base.device)
    max_lateral = torch.zeros_like(max_progress)
    max_tilt = torch.zeros_like(max_progress)
    max_abs_yaw = torch.zeros_like(max_progress)
    max_abs_wheel_speed = torch.zeros_like(max_progress)
    max_terrain_gain = torch.zeros_like(max_progress)
    min_front_clearance = torch.full_like(max_progress, torch.inf)
    max_root_height_gain = torch.zeros_like(max_progress)
    max_front_wheel_relative_lift = torch.zeros_like(max_progress)
    failure_step = torch.full(
        (base.num_envs,), -1, dtype=torch.long, device=base.device
    )
    failure_body = torch.full_like(failure_step, -1)
    failure_force = torch.zeros_like(max_progress)
    success_step = torch.full_like(failure_step, -1)
    oracle_seen_tall_riser = torch.zeros_like(active)
    oracle_post_lift_active = torch.zeros_like(active)
    oracle_turn_steps = torch.zeros_like(failure_step)
    oracle_switch_count = torch.zeros_like(failure_step)
    oracle_previous_turn = torch.zeros_like(active)
    oracle_max_abs_heading_error = torch.zeros_like(max_progress)

    for step in range(int(args.steps)):
        tracked = active.clone()
        local_x = robot.data.root_pos_w[:, 0] - base.scene.env_origins[:, 0]
        local_y = robot.data.root_pos_w[:, 1] - base.scene.env_origins[:, 1]
        progress = robot.data.root_pos_w[:, 0] - initial_x
        lateral = (robot.data.root_pos_w[:, 1] - initial_y).abs()
        tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1)
        quat = robot.data.root_quat_w
        yaw = torch.atan2(
            2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
        ).abs()
        wheel_speed = robot.data.joint_vel[:, wheel_joint_ids].abs().amax(dim=1)
        terrain_gain = center_terrain_height() - initial_terrain_z
        hits = base.scene["height_scanner"].data.ray_hits_w[..., 2]
        clearance_profile = torch.nanmedian(
            (
                robot.data.root_pos_w[:, 2, None, None]
                - hits.reshape(base.num_envs, 11, 17)
            ),
            dim=1,
        ).values
        # Source x order is reversed; indices 9:17 are in front of travel.
        front_clearance = torch.nan_to_num(
            clearance_profile[:, 9:17].amin(dim=1),
            nan=-1.0,
            posinf=2.0,
            neginf=-1.0,
        )
        root_height_gain = robot.data.root_pos_w[:, 2] - initial_root_z
        front_relative_lift = (
            robot.data.body_pos_w[:, front_body_ids, 2]
            - robot.data.root_pos_w[:, 2:3]
            - initial_front_relative_z
        ).amax(dim=1)
        max_progress[tracked] = torch.maximum(max_progress[tracked], progress[tracked])
        max_lateral[tracked] = torch.maximum(max_lateral[tracked], lateral[tracked])
        max_tilt[tracked] = torch.maximum(max_tilt[tracked], tilt[tracked])
        max_abs_yaw[tracked] = torch.maximum(max_abs_yaw[tracked], yaw[tracked])
        max_abs_wheel_speed[tracked] = torch.maximum(
            max_abs_wheel_speed[tracked], wheel_speed[tracked]
        )
        max_terrain_gain[tracked] = torch.maximum(
            max_terrain_gain[tracked], terrain_gain[tracked]
        )
        min_front_clearance[tracked] = torch.minimum(
            min_front_clearance[tracked], front_clearance[tracked]
        )
        max_root_height_gain[tracked] = torch.maximum(
            max_root_height_gain[tracked], root_height_gain[tracked]
        )
        max_front_wheel_relative_lift[tracked] = torch.maximum(
            max_front_wheel_relative_lift[tracked], front_relative_lift[tracked]
        )
        front_terrain_height = torch.nan_to_num(
            hits.reshape(base.num_envs, 11, 17)[:, 3:8, 9:17],
            nan=-10.0,
            posinf=-10.0,
            neginf=-10.0,
        ).amax(dim=(1, 2))
        ahead_rise = (front_terrain_height - initial_terrain_z).clamp_min(0.0)
        oracle_seen_tall_riser |= (
            ahead_rise >= float(args.oracle_minimum_ahead_rise)
        )
        oracle_post_lift_active |= oracle_seen_tall_riser & (
            root_height_gain >= float(args.oracle_activation_height_gain)
        )
        signed_yaw = torch.atan2(
            2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
        )
        target_yaw = (
            -float(args.oracle_cross_track_gain) * local_y
        ).clamp(
            -float(args.oracle_maximum_target_yaw),
            float(args.oracle_maximum_target_yaw),
        )
        heading_error = torch.atan2(
            torch.sin(target_yaw - signed_yaw),
            torch.cos(target_yaw - signed_yaw),
        )
        oracle_max_abs_heading_error[tracked] = torch.maximum(
            oracle_max_abs_heading_error[tracked], heading_error[tracked].abs()
        )
        oracle_turn = (
            active
            & oracle_post_lift_active
            & (heading_error.abs() >= float(args.oracle_turn_enter_error))
        )
        oracle_turn_steps += oracle_turn.to(torch.long)
        oracle_switch_count += (oracle_turn != oracle_previous_turn).to(torch.long)
        oracle_previous_turn.copy_(oracle_turn)
        turn_rate = (float(args.oracle_turn_kp) * heading_error).clamp(
            -float(args.oracle_maximum_turn_rate),
            float(args.oracle_maximum_turn_rate),
        )
        command_tensor.copy_(forward_command)
        command_tensor[oracle_turn, 0] = 0.0
        command_tensor[oracle_turn, 2] = turn_rate[oracle_turn]
        command_tensor[~active] = 0.0
        standing_mask = getattr(command_term, "is_standing_env", None)
        if torch.is_tensor(standing_mask):
            standing_mask[:] = False
        force_norm = torch.linalg.vector_norm(
            contact_sensor.data.net_forces_w_history, dim=-1
        )
        if force_norm.ndim == 3:
            force_norm = force_norm.amax(dim=1)
        bad_force_by_body = force_norm[:, bad_body_ids]
        max_bad_force, max_bad_index = bad_force_by_body.max(dim=1)
        newly_illegal = tracked & (max_bad_force > illegal_threshold)
        illegal_contact |= newly_illegal
        failed |= newly_illegal
        failure_step[newly_illegal] = step
        failure_body[newly_illegal] = max_bad_index[newly_illegal]
        failure_force[newly_illegal] = max_bad_force[newly_illegal]
        active &= ~newly_illegal
        reached = (
            (local_x >= float(success_params["boundary_x"]))
            & (local_y.abs() <= float(success_params["maximum_lateral_offset"]))
            & (terrain_gain >= float(success_params["minimum_terrain_gain"]))
            & (
                root_height_gain
                >= float(success_params.get("minimum_root_height_gain", 0.0))
            )
            & (
                root_height_gain
                >= float(
                    success_params.get(
                        "minimum_root_to_terrain_gain_ratio", 0.0
                    )
                ) * terrain_gain
            )
            & (tilt <= float(success_params["maximum_tilt"]))
        )
        newly_successful = active & reached
        success |= newly_successful
        success_step[newly_successful] = step
        active &= ~newly_successful
        if not bool(active.any().item()):
            break
        before = active.clone()
        with torch.inference_mode():
            obs = env.get_observations()
            traverse_action = (
                policy_nn.act(obs) if args.stochastic_policy else policy(obs)
            )
            turn_action = (
                turn_policy_nn.act(obs)
                if args.stochastic_policy
                else turn_policy_nn.act_inference(obs)
            )
            action = torch.where(oracle_turn[:, None], turn_action, traverse_action)
            obs, _, dones, _ = env.step(action)
            policy_nn.reset(dones)
            turn_policy_nn.reset(dones)
        newly_done = before & dones.bool()
        out_now = base.termination_manager.get_term("terrain_out_of_bounds")
        terrain_out_of_bounds |= newly_done & out_now
        failed |= newly_done
        failure_step[newly_done] = step + 1
        active &= ~newly_done
        if not bool(active.any().item()):
            break

    per_level = {}
    for level in LEVELS:
        mask = assigned == level
        if len(LEVELS) == 1:
            nominal_height = float(args.step_height_min)
        else:
            nominal_height = float(args.step_height_min) + level * (
                float(args.step_height_max) - float(args.step_height_min)
            ) / (len(LEVELS) - 1)
        per_level[str(level)] = {
            "step_height_nominal_m": nominal_height,
            "success": int(success[mask].sum().item()),
            "failures": int(failed[mask].sum().item()),
            "illegal_contact": int(illegal_contact[mask].sum().item()),
            "terrain_out_of_bounds": int(terrain_out_of_bounds[mask].sum().item()),
            "unfinished": int(active[mask].sum().item()),
            "total": int(mask.sum().item()),
            "progress_median_m": float(max_progress[mask].median().item()),
            "terrain_gain_median_m": float(max_terrain_gain[mask].median().item()),
            "lateral_max_m": float(max_lateral[mask].max().item()),
            "tilt_max_norm": float(max_tilt[mask].max().item()),
            "abs_yaw_max_rad": float(max_abs_yaw[mask].max().item()),
            "abs_wheel_speed_max_radps": float(
                max_abs_wheel_speed[mask].max().item()
            ),
        }
    gain_partition = None
    gain_mask = getattr(base, "tandem_gain_randomized_mask", None)
    if torch.is_tensor(gain_mask):
        gain_partition = {
            "randomized_env_ids": torch.nonzero(gain_mask).flatten().tolist(),
            "nominal_env_ids": torch.nonzero(~gain_mask).flatten().tolist(),
            "stiffness_ratio_min": getattr(
                base, "tandem_gain_stiffness_ratio_min"
            ).tolist(),
            "stiffness_ratio_max": getattr(
                base, "tandem_gain_stiffness_ratio_max"
            ).tolist(),
            "damping_ratio_min": getattr(
                base, "tandem_gain_damping_ratio_min"
            ).tolist(),
            "damping_ratio_max": getattr(
                base, "tandem_gain_damping_ratio_max"
            ).tolist(),
        }
    result = {
        "checkpoint": str(args.checkpoint),
        "turn_checkpoint": str(args.turn_checkpoint),
        "controller_scope": "diagnostic_geometry_oracle_not_learned_upper",
        "oracle_config": {
            "minimum_ahead_rise_m": float(args.oracle_minimum_ahead_rise),
            "activation_height_gain_m": float(args.oracle_activation_height_gain),
            "cross_track_gain_rad_per_m": float(args.oracle_cross_track_gain),
            "maximum_target_yaw_rad": float(args.oracle_maximum_target_yaw),
            "turn_enter_error_rad": float(args.oracle_turn_enter_error),
            "turn_kp_per_s": float(args.oracle_turn_kp),
            "maximum_turn_rate_rad_s": float(args.oracle_maximum_turn_rate),
            "terrain_row_or_label_used": False,
        },
        "seed": int(args.seed),
        "domain_randomization_enabled": bool(args.keep_domain_randomization),
        "disabled_dr_events": list(args.disable_dr_event),
        "steps": int(args.steps),
        "stochastic_policy": bool(args.stochastic_policy),
        "configured_reset_x_range_m": configured_x_range,
        "evaluation_reset_x_m": evaluation_reset_x,
        "success_total": int(success.sum().item()),
        "failure_total": int(failed.sum().item()),
        "illegal_contact_total": int(illegal_contact.sum().item()),
        "terrain_out_of_bounds_total": int(terrain_out_of_bounds.sum().item()),
        "unfinished_total": int(active.sum().item()),
        "total": int(base.num_envs),
        "terrain_type_count": terrain_type_count,
        "full_column_coverage": True,
        "wheel_joint_names": wheel_joint_names,
        "gain_partition": gain_partition,
        "per_level": per_level,
        "outcome_records": [
            {
                "env_id": env_id,
                "terrain_level": int(assigned[env_id].item()),
                "terrain_type": int(assigned_types[env_id].item()),
                "outcome": (
                    "success" if bool(success[env_id].item())
                    else "failure" if bool(failed[env_id].item())
                    else "unfinished"
                ),
                "gain_randomized": (
                    bool(gain_mask[env_id].item())
                    if torch.is_tensor(gain_mask) else None
                ),
                "initial_local_root_xyz_m": [
                    float(value) for value in initial_local_root[env_id].tolist()
                ],
                "initial_height_profile_m": [
                    float(value) for value in initial_height_profile[env_id].tolist()
                ],
                "initial_height_gradient_m": [
                    float(value) for value in initial_height_gradient[env_id].tolist()
                ],
                "max_progress_m": float(max_progress[env_id].item()),
                "max_lateral_m": float(max_lateral[env_id].item()),
                "max_tilt_norm": float(max_tilt[env_id].item()),
                "max_abs_yaw_rad": float(max_abs_yaw[env_id].item()),
                "max_abs_wheel_speed_radps": float(
                    max_abs_wheel_speed[env_id].item()
                ),
                "max_terrain_gain_m": float(max_terrain_gain[env_id].item()),
                "min_front_clearance_m": float(min_front_clearance[env_id].item()),
                "max_root_height_gain_m": float(max_root_height_gain[env_id].item()),
                "max_tilt_norm": float(max_tilt[env_id].item()),
                "max_abs_yaw_rad": float(max_abs_yaw[env_id].item()),
                "max_abs_wheel_speed_radps": float(
                    max_abs_wheel_speed[env_id].item()
                ),
                "max_front_wheel_relative_lift_m": float(
                    max_front_wheel_relative_lift[env_id].item()
                ),
                "oracle_post_lift_activated": bool(
                    oracle_post_lift_active[env_id].item()
                ),
                "oracle_turn_steps": int(oracle_turn_steps[env_id].item()),
                "oracle_switch_count": int(oracle_switch_count[env_id].item()),
                "oracle_max_abs_heading_error_rad": float(
                    oracle_max_abs_heading_error[env_id].item()
                ),
            }
            for env_id in range(base.num_envs)
        ],
        "failure_records": [
            {
                "env_id": env_id,
                "terrain_level": int(assigned[env_id].item()),
                "terrain_type": int(assigned_types[env_id].item()),
                "step": int(failure_step[env_id].item()),
                "body": (
                    contact_body_names[
                        bad_body_ids[int(failure_body[env_id].item())]
                    ]
                    if int(failure_body[env_id].item()) >= 0
                    else "terrain_out_of_bounds"
                ),
                "force_n": float(failure_force[env_id].item()),
                "max_progress_m": float(max_progress[env_id].item()),
                "max_terrain_gain_m": float(max_terrain_gain[env_id].item()),
                "min_front_clearance_m": float(min_front_clearance[env_id].item()),
                "max_root_height_gain_m": float(max_root_height_gain[env_id].item()),
                "max_front_wheel_relative_lift_m": float(
                    max_front_wheel_relative_lift[env_id].item()
                ),
            }
            for env_id in range(base.num_envs)
            if bool(failed[env_id].item())
        ],
        "success_steps": [
            int(success_step[env_id].item())
            for env_id in range(base.num_envs)
            if bool(success[env_id].item())
        ],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
except BaseException as exc:
    import traceback

    print(
        f"EVALUATOR_EXCEPTION {type(exc).__name__}: {exc}",
        flush=True,
    )
    traceback.print_exc()
    raise
finally:
    env.close()
    app.close()
