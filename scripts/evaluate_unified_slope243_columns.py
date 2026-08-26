"""Deterministic fixed-seed, per-column gate for unified SlopeTraversal."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlope243Skill-v0",
)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--envs_per_column", type=int, default=4)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--terrain_seed", type=int, default=5)
parser.add_argument(
    "--family", choices=("all", "slope_regular", "slope_down"), default="all"
)
parser.add_argument(
    "--command_wz",
    type=float,
    default=0.0,
    help="Fixed yaw-rate command for continuous-tracking diagnostics.",
)
parser.add_argument(
    "--keep_reset_perturbations",
    action="store_true",
    help="Keep the task config's bounded reset pose and velocity ranges.",
)
parser.add_argument(
    "--fixed_yaw",
    type=float,
    default=None,
    help="With deterministic resets, set an exact initial route-yaw offset.",
)
parser.add_argument(
    "--fixed_lateral",
    type=float,
    default=None,
    help="With deterministic resets, set an exact initial route lateral offset.",
)
parser.add_argument("--out_csv", type=Path, required=True)
parser.add_argument("--out_json", type=Path, required=True)
parser.add_argument(
    "--trace_env_ids",
    default="",
    help="Comma-separated evaluator env ids to record at every policy step.",
)
parser.add_argument(
    "--trace_csv",
    type=Path,
    default=None,
    help="Optional per-step diagnostic CSV for --trace_env_ids.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import rsl_rl.runners.on_policy_runner as runner_module  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.anchored_ppo import TANDEMAnchoredPPO  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.temporal_residual_actor_critic import TANDEMTemporalResidualActorCritic  # noqa: E402

runner_module.TANDEMAnchoredPPO = TANDEMAnchoredPPO
runner_module.TANDEMTemporalResidualActorCritic = TANDEMTemporalResidualActorCritic


NUM_COLUMNS = 20
SLOPE_DOWN_COLUMNS: frozenset[int]


def terrain_family(column: int) -> str:
    return "slope_down" if column in SLOPE_DOWN_COLUMNS else "slope_regular"


def yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    return torch.atan2(
        2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
        1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
    )


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
terrain_generator_cfg = cfg.scene.terrain.terrain_generator
if terrain_generator_cfg.curriculum or terrain_generator_cfg.num_rows != 1 or terrain_generator_cfg.num_cols != NUM_COLUMNS:
    raise RuntimeError("expected exact noncurriculum 1x20 bidirectional slope terrain")
names = tuple(terrain_generator_cfg.sub_terrains)
if names != ("slope_down", "slope_regular"):
    raise RuntimeError(f"unexpected slope sub-terrain order: {names}")
proportions = np.asarray(
    [terrain_generator_cfg.sub_terrains[name].proportion for name in names], dtype=float
)
proportions /= proportions.sum()
rng = np.random.default_rng(int(args.terrain_seed))
down_columns = set()
for column in range(NUM_COLUMNS):
    sub_index = int(rng.choice(len(names), p=proportions))
    rng.uniform(*terrain_generator_cfg.difficulty_range)
    if names[sub_index] == "slope_down":
        down_columns.add(column)
SLOPE_DOWN_COLUMNS = frozenset(down_columns)
terrain_generator_cfg.seed = int(args.terrain_seed)
if args.family == "slope_regular":
    EVAL_COLUMNS = tuple(sorted(set(range(NUM_COLUMNS)) - SLOPE_DOWN_COLUMNS))
elif args.family == "slope_down":
    EVAL_COLUMNS = tuple(sorted(SLOPE_DOWN_COLUMNS))
else:
    EVAL_COLUMNS = tuple(range(NUM_COLUMNS))
cfg.scene.num_envs = len(EVAL_COLUMNS) * int(args.envs_per_column)
cfg.scene.terrain.max_init_terrain_level = 0
cfg.curriculum.terrain_levels = None
cfg.seed = int(args.seed)
cfg.commands.locomotion.minimum_linear_speed = 0.40
cfg.commands.locomotion.minimum_yaw_speed = 0.0
cfg.commands.locomotion.ranges.lin_vel_x = (0.40, 0.40)
cfg.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
cfg.commands.locomotion.ranges.ang_vel_z = (
    float(args.command_wz), float(args.command_wz)
)
if abs(float(args.command_wz)) > 0.0:
    # SkillVelocityCommand's straight mode explicitly zeros yaw after uniform
    # sampling.  Disable categorical overrides so this diagnostic actually
    # supplies the requested simultaneous vx/wz command.
    cfg.commands.locomotion.stationary_fraction = 0.0
    cfg.commands.locomotion.yaw_only_fraction = 0.0
    cfg.commands.locomotion.straight_fraction = 0.0
    cfg.commands.locomotion.paired_yaw_signs = False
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
if not args.keep_reset_perturbations:
    fixed_yaw = 0.0 if args.fixed_yaw is None else float(args.fixed_yaw)
    fixed_lateral = (
        0.0 if args.fixed_lateral is None else float(args.fixed_lateral)
    )
    cfg.events.logic_reset_base.params["pose_range"] = {
        "x": (1.0, 1.0),
        "y": (fixed_lateral, fixed_lateral),
        "z": (0.0, 0.0),
        "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (fixed_yaw, fixed_yaw),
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
base = env.unwrapped
robot = base.scene["robot"]

try:
    terrain = base.scene.terrain
    assigned_levels = torch.zeros(
        base.num_envs,
        dtype=terrain.terrain_levels.dtype,
        device=base.device,
    )
    assigned_columns = torch.tensor(
        [column for column in EVAL_COLUMNS for _ in range(int(args.envs_per_column))],
        dtype=terrain.terrain_types.dtype,
        device=base.device,
    )
    terrain.terrain_levels[:] = assigned_levels
    terrain.terrain_types[:] = assigned_columns
    terrain.env_origins[:] = terrain.terrain_origins[assigned_levels, assigned_columns]
    obs, _ = env.reset()
    initial_command = base.command_manager.get_command("locomotion").clone()
    expected_command = initial_command.new_tensor(
        (0.40, 0.0, float(args.command_wz))
    ).view(1, 3)
    command_contract_error = float(
        (initial_command[:, :3] - expected_command).abs().max().item()
    )
    if command_contract_error > 1.0e-6:
        raise RuntimeError(
            "fixed command contract was not applied: "
            f"max error={command_contract_error}"
        )
    initial_x = robot.data.root_pos_w[:, 0].clone()
    initial_y = robot.data.root_pos_w[:, 1].clone()
    initial_yaw = yaw_from_quat_wxyz(robot.data.root_quat_w).clone()
    initial_lin_vel = robot.data.root_lin_vel_w.clone()
    initial_ang_vel = robot.data.root_ang_vel_w.clone()
    initial_signature = torch.cat(
        (
            (robot.data.root_pos_w[:, :3] - terrain.env_origins[:, :3]),
            initial_yaw.unsqueeze(1),
            initial_lin_vel,
            initial_ang_vel,
        ),
        dim=1,
    )
    max_progress = torch.zeros(base.num_envs, device=base.device)
    max_abs_y = torch.zeros_like(max_progress)
    max_abs_yaw = torch.zeros_like(max_progress)
    max_abs_route_y = torch.zeros_like(max_progress)
    max_abs_route_yaw = torch.zeros_like(max_progress)
    max_tilt = torch.zeros_like(max_progress)
    max_ang_vel_xy = torch.zeros_like(max_progress)
    peak_tilt_step = torch.full((base.num_envs,), -1, dtype=torch.long, device=base.device)
    peak_tilt_progress = torch.zeros_like(max_progress)
    peak_yaw_step = torch.full((base.num_envs,), -1, dtype=torch.long, device=base.device)
    peak_yaw_progress = torch.zeros_like(max_progress)
    first_tilt_over_gate_step = torch.full((base.num_envs,), -1, dtype=torch.long, device=base.device)
    first_yaw_over_gate_step = torch.full((base.num_envs,), -1, dtype=torch.long, device=base.device)
    sum_vx = torch.zeros_like(max_progress)
    sum_wz = torch.zeros_like(max_progress)
    samples = torch.zeros_like(max_progress)
    first_done = torch.full(
        (base.num_envs,), int(args.steps), dtype=torch.long, device=base.device
    )
    failed = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    active = torch.ones_like(failed)
    wheel_ids, _ = robot.find_joints(
        ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
        preserve_order=True,
    )
    leg_ids, _ = robot.find_joints(
        [
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        ],
        preserve_order=True,
    )
    wheel_samples = torch.full(
        (base.num_envs, int(args.steps), 4), torch.nan, device=base.device
    )
    trace_env_ids = tuple(
        int(token) for token in str(args.trace_env_ids).split(",") if token.strip()
    )
    if trace_env_ids and args.trace_csv is None:
        raise ValueError("--trace_csv is required with --trace_env_ids")
    if any(env_id < 0 or env_id >= base.num_envs for env_id in trace_env_ids):
        raise ValueError(
            f"trace env ids {trace_env_ids} outside [0, {base.num_envs})"
        )
    trace_rows = []
    contact_sensor = base.scene["contact_forces"]
    contact_body_names = tuple(contact_sensor.body_names)
    foot_body_ids = tuple(
        index for index, name in enumerate(contact_body_names) if "foot" in name.lower()
    )
    nonfoot_body_ids = tuple(
        index for index in range(len(contact_body_names)) if index not in foot_body_ids
    )
    foot_body_names = tuple(contact_body_names[index] for index in foot_body_ids)
    foot_robot_body_ids, _ = robot.find_bodies(
        list(foot_body_names), preserve_order=True
    ) if foot_body_names else ([], [])
    front_foot_indices = tuple(
        index for index, name in enumerate(foot_body_names)
        if name in ("FL_foot", "FR_foot")
    )
    previous_foot_vz_w = robot.data.body_lin_vel_w[:, foot_robot_body_ids, 2].clone()
    tilt_impact_front_peak = torch.zeros(base.num_envs, device=base.device)
    tilt_impact_front_peak_step = torch.full(
        (base.num_envs,), -1, dtype=torch.long, device=base.device
    )
    front_precontact_descent_peak = torch.zeros(base.num_envs, device=base.device)
    front_precontact_descent_peak_step = torch.full(
        (base.num_envs,), -1, dtype=torch.long, device=base.device
    )
    front_descent_tilt_peak = torch.zeros(base.num_envs, device=base.device)
    front_descent_tilt_peak_step = torch.full(
        (base.num_envs,), -1, dtype=torch.long, device=base.device
    )
    height_scanner = base.scene["height_scanner"]
    prev_root_lin_vel_b = robot.data.root_lin_vel_b.clone()
    prev_root_ang_vel_b = robot.data.root_ang_vel_b.clone()
    prev_action = torch.zeros((base.num_envs, 16), device=base.device)
    step_dt = float(cfg.decimation) * float(cfg.sim.dt)

    for step in range(int(args.steps)):
        before = active.clone()
        with torch.inference_mode():
            action = policy(obs)
            obs, _, dones, _ = env.step(action)
            policy_nn.reset(dones)
        progress = robot.data.root_pos_w[:, 0] - initial_x
        lateral = (robot.data.root_pos_w[:, 1] - initial_y).abs()
        yaw_delta = torch.atan2(
            torch.sin(yaw_from_quat_wxyz(robot.data.root_quat_w) - initial_yaw),
            torch.cos(yaw_from_quat_wxyz(robot.data.root_quat_w) - initial_yaw),
        ).abs()
        route_y = robot.data.root_pos_w[:, 1] - terrain.env_origins[:, 1]
        route_yaw = torch.atan2(
            torch.sin(yaw_from_quat_wxyz(robot.data.root_quat_w)),
            torch.cos(yaw_from_quat_wxyz(robot.data.root_quat_w)),
        )
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        ang_vel_xy = torch.linalg.vector_norm(robot.data.root_ang_vel_b[:, :2], dim=1)
        better_tilt = before & (tilt > max_tilt)
        peak_tilt_step[better_tilt] = step + 1
        peak_tilt_progress[better_tilt] = progress[better_tilt]
        better_yaw = before & (yaw_delta > max_abs_yaw)
        peak_yaw_step[better_yaw] = step + 1
        peak_yaw_progress[better_yaw] = progress[better_yaw]
        first_tilt_cross = before & (tilt > 0.60) & (first_tilt_over_gate_step < 0)
        first_tilt_over_gate_step[first_tilt_cross] = step + 1
        first_yaw_cross = before & (yaw_delta > 0.60) & (first_yaw_over_gate_step < 0)
        first_yaw_over_gate_step[first_yaw_cross] = step + 1
        max_progress[before] = torch.maximum(max_progress[before], progress[before])
        max_abs_y[before] = torch.maximum(max_abs_y[before], lateral[before])
        max_abs_yaw[before] = torch.maximum(max_abs_yaw[before], yaw_delta[before])
        max_abs_route_y[before] = torch.maximum(max_abs_route_y[before], route_y[before].abs())
        max_abs_route_yaw[before] = torch.maximum(max_abs_route_yaw[before], route_yaw[before].abs())
        max_tilt[before] = torch.maximum(max_tilt[before], tilt[before])
        max_ang_vel_xy[before] = torch.maximum(max_ang_vel_xy[before], ang_vel_xy[before])
        sum_vx[before] += robot.data.root_lin_vel_b[before, 0]
        sum_wz[before] += robot.data.root_ang_vel_b[before, 2]
        samples[before] += 1.0
        wheel_samples[before, step] = robot.data.joint_vel[before][:, wheel_ids].abs()
        force_history = getattr(contact_sensor.data, "net_forces_w_history", None)
        if force_history is None:
            force_vector = contact_sensor.data.net_forces_w
            force_norm = torch.linalg.vector_norm(force_vector, dim=-1)
        else:
            force_history_norm = torch.linalg.vector_norm(force_history, dim=-1)
            force_history_index = force_history_norm.argmax(dim=1)
            force_norm = force_history_norm.amax(dim=1)
            force_vector = force_history.gather(
                1,
                force_history_index[:, None, :, None].expand(
                    -1, 1, -1, force_history.shape[-1]
                ),
            ).squeeze(1)
        downward = (
            (-previous_foot_vz_w - 0.20) / (0.45 - 0.20)
        ).clamp(0.0, 1.0)
        foot_force = force_norm[:, list(foot_body_ids)]
        force_excess = ((foot_force - 250.0) / (450.0 - 250.0)).clamp(0.0, 1.0)
        foot_impact = downward.square() * force_excess
        tilt_scale = ((tilt - 0.35) / (0.75 - 0.35)).clamp(0.0, 1.0)
        tilt_impact_front = (
            foot_impact[:, list(front_foot_indices)].amax(dim=1) * tilt_scale
        )
        valid_impact = before & ~dones.bool()
        better_impact = valid_impact & (tilt_impact_front > tilt_impact_front_peak)
        tilt_impact_front_peak[better_impact] = tilt_impact_front[better_impact]
        tilt_impact_front_peak_step[better_impact] = step + 1
        front_robot_ids = [foot_robot_body_ids[index] for index in front_foot_indices]
        front_positions = robot.data.body_pos_w[:, front_robot_ids]
        front_velocities_z = robot.data.body_lin_vel_w[:, front_robot_ids, 2]
        ray_hits = height_scanner.data.ray_hits_w.reshape(base.num_envs, -1, 3)
        ray_xy_distance_sq = torch.sum(
            (
                front_positions[:, :, None, :2]
                - ray_hits[:, None, :, :2]
            ).square(),
            dim=-1,
        )
        nearest_ray = ray_xy_distance_sq.argmin(dim=2)
        nearest_terrain_z = torch.gather(
            ray_hits[:, :, 2], 1, nearest_ray
        )
        clearance = front_positions[:, :, 2] - nearest_terrain_z
        descent = ((-front_velocities_z - 0.20) / (0.45 - 0.20)).clamp(0.0, 1.0)
        proximity = ((0.14 - clearance) / (0.14 - 0.02)).clamp(0.0, 1.0)
        tilt_context = ((tilt - 0.15) / (0.45 - 0.15)).clamp(0.0, 1.0)
        front_force = foot_force[:, list(front_foot_indices)]
        precontact_risk = (
            descent.square() * proximity * (front_force < 50.0).float()
        ).amax(dim=1) * tilt_context
        valid_precontact = before & ~dones.bool()
        better_precontact = valid_precontact & (
            precontact_risk > front_precontact_descent_peak
        )
        front_precontact_descent_peak[better_precontact] = precontact_risk[
            better_precontact
        ]
        front_precontact_descent_peak_step[better_precontact] = step + 1
        descent_tilt_risk = descent.square().amax(dim=1) * tilt_context
        better_descent_tilt = valid_precontact & (
            descent_tilt_risk > front_descent_tilt_peak
        )
        front_descent_tilt_peak[better_descent_tilt] = descent_tilt_risk[
            better_descent_tilt
        ]
        front_descent_tilt_peak_step[better_descent_tilt] = step + 1
        previous_foot_vz_w.copy_(
            robot.data.body_lin_vel_w[:, foot_robot_body_ids, 2]
        )
        if trace_env_ids:
            root_lin_acc_b = (
                robot.data.root_lin_vel_b - prev_root_lin_vel_b
            ) / step_dt
            root_ang_acc_b = (
                robot.data.root_ang_vel_b - prev_root_ang_vel_b
            ) / step_dt
            action_delta = action - prev_action
            for env_id in trace_env_ids:
                if not bool(before[env_id].item()):
                    continue
                if foot_body_ids:
                    foot_values = force_norm[env_id, list(foot_body_ids)]
                    foot_max_force = float(foot_values.max().item())
                else:
                    foot_values = force_norm.new_zeros((0,))
                    foot_max_force = 0.0
                if nonfoot_body_ids:
                    nonfoot_values = force_norm[env_id, list(nonfoot_body_ids)]
                    nonfoot_max_value, nonfoot_local_index = nonfoot_values.max(dim=0)
                    nonfoot_max_force = float(nonfoot_max_value.item())
                    nonfoot_max_body = contact_body_names[
                        nonfoot_body_ids[int(nonfoot_local_index.item())]
                    ]
                else:
                    nonfoot_max_force = 0.0
                    nonfoot_max_body = ""
                trace_row = {
                    "seed": int(args.seed),
                    "terrain_seed": int(args.terrain_seed),
                    "env_id": env_id,
                    "terrain_column": int(assigned_columns[env_id].item()),
                    "step": step + 1,
                    "time_s": (step + 1) * step_dt,
                    "progress_m": float(progress[env_id].item()),
                    "route_lateral_m": float(route_y[env_id].item()),
                    "route_yaw_rad": float(route_yaw[env_id].item()),
                    "tilt_rad": float(tilt[env_id].item()),
                    "root_vx_b_mps": float(robot.data.root_lin_vel_b[env_id, 0].item()),
                    "root_vy_b_mps": float(robot.data.root_lin_vel_b[env_id, 1].item()),
                    "root_vz_b_mps": float(robot.data.root_lin_vel_b[env_id, 2].item()),
                    "root_wx_b_radps": float(robot.data.root_ang_vel_b[env_id, 0].item()),
                    "root_wy_b_radps": float(robot.data.root_ang_vel_b[env_id, 1].item()),
                    "root_wz_b_radps": float(robot.data.root_ang_vel_b[env_id, 2].item()),
                    "root_lin_acc_b_max_mps2": float(root_lin_acc_b[env_id].abs().max().item()),
                    "root_ang_acc_b_max_radps2": float(root_ang_acc_b[env_id].abs().max().item()),
                    "action_delta_l2": float(torch.linalg.vector_norm(action_delta[env_id]).item()),
                    "leg_torque_abs_max_nm": float(
                        robot.data.applied_torque[env_id, leg_ids].abs().max().item()
                    ),
                    "foot_contact_abs_max_n": foot_max_force,
                    "nonfoot_contact_abs_max_n": nonfoot_max_force,
                    "nonfoot_contact_max_body": nonfoot_max_body,
                    "done": int(dones[env_id].item()),
                }
                for action_id in range(16):
                    trace_row[f"action_{action_id}"] = float(action[env_id, action_id].item())
                for foot_index, body_id in enumerate(foot_body_ids):
                    trace_row[f"foot_force_{foot_index}_n"] = float(
                        force_norm[env_id, body_id].item()
                    )
                    for axis, axis_name in enumerate(("x", "y", "z")):
                        trace_row[f"foot_force_{foot_index}_{axis_name}_n"] = float(
                            force_vector[env_id, body_id, axis].item()
                        )
                    robot_body_id = foot_robot_body_ids[foot_index]
                    trace_row[f"foot_pos_{foot_index}_z_w_m"] = float(
                        robot.data.body_pos_w[env_id, robot_body_id, 2].item()
                    )
                    trace_row[f"foot_vel_{foot_index}_x_w_mps"] = float(
                        robot.data.body_lin_vel_w[env_id, robot_body_id, 0].item()
                    )
                    trace_row[f"foot_vel_{foot_index}_y_w_mps"] = float(
                        robot.data.body_lin_vel_w[env_id, robot_body_id, 1].item()
                    )
                    trace_row[f"foot_vel_{foot_index}_z_w_mps"] = float(
                        robot.data.body_lin_vel_w[env_id, robot_body_id, 2].item()
                    )
                for leg_index, joint_id in enumerate(leg_ids):
                    trace_row[f"leg_pos_{leg_index}_rad"] = float(
                        robot.data.joint_pos[env_id, joint_id].item()
                    )
                    trace_row[f"leg_vel_{leg_index}_radps"] = float(
                        robot.data.joint_vel[env_id, joint_id].item()
                    )
                    trace_row[f"leg_torque_{leg_index}_nm"] = float(
                        robot.data.applied_torque[env_id, joint_id].item()
                    )
                for wheel_index, joint_id in enumerate(wheel_ids):
                    trace_row[f"wheel_vel_{wheel_index}_radps"] = float(
                        robot.data.joint_vel[env_id, joint_id].item()
                    )
                    trace_row[f"wheel_torque_{wheel_index}_nm"] = float(
                        robot.data.applied_torque[env_id, joint_id].item()
                    )
                trace_rows.append(trace_row)
            prev_root_lin_vel_b.copy_(robot.data.root_lin_vel_b)
            prev_root_ang_vel_b.copy_(robot.data.root_ang_vel_b)
            prev_action.copy_(action)
        newly_done = before & dones.bool()
        failed |= newly_done & ~base.termination_manager.time_outs.bool()
        first_done[newly_done] = step + 1
        active &= ~newly_done
        if not bool(active.any().item()):
            break

    wheel_flat = wheel_samples.reshape(base.num_envs, -1)
    wheel_p99 = torch.nanquantile(wheel_flat, 0.99, dim=1)
    wheel_peak = torch.nan_to_num(wheel_flat, nan=0.0).amax(dim=1)
    if trace_env_ids:
        args.trace_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.trace_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trace_rows[0]))
            writer.writeheader()
            writer.writerows(trace_rows)
    rows = []
    for env_id, column in enumerate(assigned_columns.tolist()):
        family = terrain_family(int(column))
        tilt_limit = 0.60
        mean_vx = float((sum_vx[env_id] / samples[env_id].clamp_min(1.0)).item())
        mean_wz = float((sum_wz[env_id] / samples[env_id].clamp_min(1.0)).item())
        row = {
            "seed": int(args.seed),
            "env_id": env_id,
            "terrain_level": 0,
            "terrain_column": int(column),
            "terrain_type": int(column),
            "terrain_family": family,
            "initial_local_x_m": float(initial_signature[env_id, 0].item()),
            "initial_local_y_m": float(initial_signature[env_id, 1].item()),
            "initial_local_z_m": float(initial_signature[env_id, 2].item()),
            "initial_yaw_rad": float(initial_signature[env_id, 3].item()),
            "initial_vx_mps": float(initial_signature[env_id, 4].item()),
            "initial_vy_mps": float(initial_signature[env_id, 5].item()),
            "initial_vz_mps": float(initial_signature[env_id, 6].item()),
            "initial_roll_rate_radps": float(initial_signature[env_id, 7].item()),
            "initial_pitch_rate_radps": float(initial_signature[env_id, 8].item()),
            "initial_yaw_rate_radps": float(initial_signature[env_id, 9].item()),
            "steps_survived": int(first_done[env_id].item()),
            "failed": int(failed[env_id].item()),
            "max_progress_m": float(max_progress[env_id].item()),
            "mean_vx_mps": mean_vx,
            "command_wz_radps": float(args.command_wz),
            "observed_initial_command_wz_radps": float(
                initial_command[env_id, 2].item()
            ),
            "mean_wz_radps": mean_wz,
            "mean_wz_abs_error_radps": abs(mean_wz - float(args.command_wz)),
            "max_abs_lateral_m": float(max_abs_y[env_id].item()),
            "max_abs_yaw_rad": float(max_abs_yaw[env_id].item()),
            "max_abs_route_lateral_m": float(max_abs_route_y[env_id].item()),
            "max_abs_route_yaw_rad": float(max_abs_route_yaw[env_id].item()),
            "final_route_lateral_m": float(
                (robot.data.root_pos_w[env_id, 1] - terrain.env_origins[env_id, 1]).item()
            ),
            "final_route_yaw_rad": float(
                torch.atan2(
                    torch.sin(yaw_from_quat_wxyz(robot.data.root_quat_w)[env_id]),
                    torch.cos(yaw_from_quat_wxyz(robot.data.root_quat_w)[env_id]),
                ).item()
            ),
            "max_tilt_rad": float(max_tilt[env_id].item()),
            "peak_tilt_step": int(peak_tilt_step[env_id].item()),
            "peak_tilt_time_s": float(peak_tilt_step[env_id].item()) / 50.0,
            "peak_tilt_progress_m": float(peak_tilt_progress[env_id].item()),
            "first_tilt_over_0p60_step": int(first_tilt_over_gate_step[env_id].item()),
            "peak_yaw_step": int(peak_yaw_step[env_id].item()),
            "peak_yaw_time_s": float(peak_yaw_step[env_id].item()) / 50.0,
            "peak_yaw_progress_m": float(peak_yaw_progress[env_id].item()),
            "first_yaw_over_0p60_step": int(first_yaw_over_gate_step[env_id].item()),
            "max_root_ang_vel_xy_radps": float(max_ang_vel_xy[env_id].item()),
            "final_tilt_rad": float(
                torch.asin(
                    torch.linalg.vector_norm(
                        robot.data.projected_gravity_b[env_id, :2], dim=0
                    ).clamp(0.0, 1.0)
                ).item()
            ),
            "wheel_p99_radps": float(wheel_p99[env_id].item()),
            "wheel_peak_radps": float(wheel_peak[env_id].item()),
            "tilt_impact_front_peak_risk": float(
                tilt_impact_front_peak[env_id].item()
            ),
            "tilt_impact_front_peak_step": int(
                tilt_impact_front_peak_step[env_id].item()
            ),
            "front_precontact_descent_peak_risk": float(
                front_precontact_descent_peak[env_id].item()
            ),
            "front_precontact_descent_peak_step": int(
                front_precontact_descent_peak_step[env_id].item()
            ),
            "front_descent_tilt_peak_risk": float(
                front_descent_tilt_peak[env_id].item()
            ),
            "front_descent_tilt_peak_step": int(
                front_descent_tilt_peak_step[env_id].item()
            ),
        }
        row["completed_segment"] = int(
            not row["failed"]
            and (
                row["steps_survived"] == int(args.steps)
                or row["max_progress_m"] >= 5.0
            )
        )
        row["pass"] = int(
            not row["failed"]
            and row["completed_segment"]
            and row["max_progress_m"] >= 1.0
            and row["mean_vx_mps"] >= 0.08
            and row["max_abs_lateral_m"] <= 1.0
            and row["max_abs_yaw_rad"] <= 0.60
            and row["max_tilt_rad"] <= tilt_limit
        )
        row["safe_pass"] = int(row["pass"] and row["wheel_p99_radps"] <= 12.0)
        rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    per_column = {}
    for column in EVAL_COLUMNS:
        selected = [row for row in rows if row["terrain_column"] == column]
        signature_fields = (
            "initial_local_x_m", "initial_local_y_m", "initial_local_z_m",
            "initial_yaw_rad", "initial_vx_mps", "initial_vy_mps",
            "initial_vz_mps", "initial_roll_rate_radps",
            "initial_pitch_rate_radps", "initial_yaw_rate_radps",
        )
        unique_initial_signatures = len(
            {
                tuple(round(float(row[field]), 6) for field in signature_fields)
                for row in selected
            }
        )
        per_column[str(column)] = {
            "family": terrain_family(column),
            "pass": sum(row["pass"] for row in selected),
            "safe_pass": sum(row["safe_pass"] for row in selected),
            "total": len(selected),
            "failures": sum(row["failed"] for row in selected),
            "unique_initial_signatures": unique_initial_signatures,
            "progress_median_m": sorted(row["max_progress_m"] for row in selected)[len(selected) // 2],
            "wheel_p99_max_radps": max(row["wheel_p99_radps"] for row in selected),
        }
    per_family = {}
    for family in sorted({terrain_family(column) for column in EVAL_COLUMNS}):
        selected = [row for row in rows if row["terrain_family"] == family]
        per_family[family] = {
            "pass": sum(row["pass"] for row in selected),
            "safe_pass": sum(row["safe_pass"] for row in selected),
            "total": len(selected),
            "failures": sum(row["failed"] for row in selected),
            "wheel_p99_max_radps": max(row["wheel_p99_radps"] for row in selected),
        }
    summary = {
        "checkpoint": args.checkpoint.name,
        "seed": int(args.seed),
        "terrain_seed": int(args.terrain_seed),
        "requested_family": args.family,
        "command_wz_radps": float(args.command_wz),
        "observed_initial_command_wz_min_radps": float(
            initial_command[:, 2].min().item()
        ),
        "observed_initial_command_wz_max_radps": float(
            initial_command[:, 2].max().item()
        ),
        "command_contract_max_error": command_contract_error,
        "steps": int(args.steps),
        "terrain_level": 0,
        "num_columns": len(EVAL_COLUMNS),
        "evaluated_columns": list(EVAL_COLUMNS),
        "envs_per_column": int(args.envs_per_column),
        "family_assignment": {
            "method": "IsaacLab_random_terrain_generator_replay",
            "terrain_generator_seed": int(args.terrain_seed),
            "slope_down_columns": sorted(SLOPE_DOWN_COLUMNS),
            "slope_regular_columns": sorted(set(range(NUM_COLUMNS)) - SLOPE_DOWN_COLUMNS),
        },
        "keep_reset_perturbations": bool(args.keep_reset_perturbations),
        "fixed_yaw": args.fixed_yaw,
        "fixed_lateral": args.fixed_lateral,
        "trace_env_ids": list(trace_env_ids),
        "trace_contact_body_names": list(contact_body_names),
        "trace_foot_body_ids": list(foot_body_ids),
        "trace_foot_body_names": list(foot_body_names),
        "trace_leg_joint_names": [robot.joint_names[index] for index in leg_ids],
        "pass": sum(row["pass"] for row in rows),
        "safe_pass": sum(row["safe_pass"] for row in rows),
        "total": len(rows),
        "failures": sum(row["failed"] for row in rows),
        "max_lateral_m": max(row["max_abs_lateral_m"] for row in rows),
        "max_yaw_rad": max(row["max_abs_yaw_rad"] for row in rows),
        "max_tilt_rad": max(row["max_tilt_rad"] for row in rows),
        "wheel_p99_max_radps": max(row["wheel_p99_radps"] for row in rows),
        "wheel_peak_radps": max(row["wheel_peak_radps"] for row in rows),
        "per_family": per_family,
        "per_column": per_column,
        "out_csv": str(args.out_csv),
        "out_json": str(args.out_json),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("UNIFIED_SLOPE243_COLUMNS " + json.dumps(summary), flush=True)
finally:
    env.close()
    app.close()
