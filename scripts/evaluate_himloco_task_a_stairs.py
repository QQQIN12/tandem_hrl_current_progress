"""Outcome-based deterministic evaluation for the learned B2-W HIM terrain Skill."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-HIMLocoStairsTransferSkill-v0",
)
parser.add_argument(
    "--route_task",
    default=None,
    help="Optional task whose terrain replaces the evaluation task terrain.",
)
parser.add_argument(
    "--start_x_offset",
    type=float,
    default=None,
    help="Optional deterministic root x reset offset for continuous-route tests.",
)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--actor_only",
    action="store_true",
    help="Load exact actor tensors while keeping the evaluation critic fresh.",
)
parser.add_argument("--dreamwaq_teacher_checkpoint", type=Path)
parser.add_argument(
    "--teacher_leg_blend",
    type=float,
    default=0.0,
    help="Training/probe-only M20 leg blend; zero is the deployable baseline.",
)
parser.add_argument(
    "--teacher_wheel_blend",
    type=float,
    default=0.0,
    help="Training/probe-only M20 wheel blend; zero retains B2-W locomotion.",
)
parser.add_argument(
    "--teacher_action_clip",
    type=float,
    default=1.5,
    help="Absolute source-policy coordinate limit before blending.",
)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out_csv", type=Path, required=True)
parser.add_argument("--minimum_traversal_progress_m", type=float, default=3.0)
parser.add_argument(
    "--minimum_traversal_local_x_m",
    type=float,
    default=None,
    help=(
        "Optional terrain-local completion boundary. When set, this takes "
        "precedence over relative progress and avoids conflating a reset "
        "origin jump with physical stair traversal."
    ),
)
parser.add_argument("--maximum_traversal_tilt_rad", type=float, default=0.65)
parser.add_argument(
    "--post_traversal_grace_steps",
    type=int,
    default=50,
    help="Require collision-free control steps after geometric traversal.",
)
parser.add_argument(
    "--maximum_wheel_p99_radps",
    type=float,
    default=12.0,
    help=(
        "Conservative diagnostic line from the accepted flat B2-W reference; "
        "this is not a physical failure gate for stair traversal."
    ),
)
parser.add_argument(
    "--maximum_wheel_velocity_radps",
    type=float,
    default=50.0,
    help=(
        "Public B2-W Isaac actuator simulation ceiling. The 50 rad/s default "
        "is not a verified real-robot deployment or safety limit."
    ),
)
parser.add_argument(
    "--wheel_action_clip",
    type=float,
    default=None,
    help="Optional symmetric policy-coordinate safety clip for wheel actions.",
)
parser.add_argument(
    "--wheel_action_override",
    type=float,
    default=None,
    help="Diagnostic constant wheel target in source-policy coordinates.",
)
parser.add_argument(
    "--wheel_action_override_values",
    type=float,
    nargs=4,
    default=None,
    metavar=("W0", "W1", "W2", "W3"),
    help="Diagnostic four-wheel targets in source-policy output order.",
)
parser.add_argument(
    "--wheel_speed_governor_gain",
    type=float,
    default=0.0,
    help="Subtract gain times base-speed error from all source wheel targets.",
)
parser.add_argument(
    "--wheel_speed_governor_target_mps",
    type=float,
    default=0.30,
)
parser.add_argument(
    "--wheel_actual_speed_limit_radps",
    type=float,
    default=0.0,
    help="Optional measured-wheel overspeed threshold; zero disables feedback.",
)
parser.add_argument(
    "--wheel_actual_speed_brake_gain",
    type=float,
    default=0.0,
    help="Policy-coordinate feedback gain applied above the measured-speed limit.",
)
parser.add_argument(
    "--diagnostic_wheel_actuator_damping",
    type=float,
    default=None,
    help="Optional A/B-only wheel damping override; canonical asset remains unchanged.",
)
parser.add_argument(
    "--diagnostic_wheel_actuator_velocity_limit",
    type=float,
    default=None,
    help="A/B-only simulated wheel actuator velocity ceiling in rad/s.",
)
parser.add_argument(
    "--disable_option_termination",
    action="store_true",
    help="Keep completed environments alive so a post-Skill transition can be tested.",
)
parser.add_argument(
    "--post_traversal_zero_action",
    action="store_true",
    help="After geometric completion, switch the completed environments to Hold (zero action).",
)
parser.add_argument(
    "--post_traversal_zero_command",
    action="store_true",
    help="After geometric completion, keep the learned policy active but command zero base velocity.",
)
parser.add_argument(
    "--post_traversal_forward_checkpoint",
    type=Path,
    help="Switch completed environments to a frozen 45D->12D rough-forward PPO actor.",
)
parser.add_argument(
    "--post_traversal_forward_wheel_target_radps",
    type=float,
    default=3.0,
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
post_modes = sum(
    (
        bool(args.post_traversal_zero_action),
        bool(args.post_traversal_zero_command),
        args.post_traversal_forward_checkpoint is not None,
    )
)
if post_modes > 1:
    parser.error("post-traversal action, command, and forward modes are mutually exclusive")
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.him_actor_critic import (  # noqa: E402
    TANDEMHIMActorCritic,
    TANDEMPerceptiveHIMActorCritic,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.him_ppo import (  # noqa: E402
    TANDEMHIMPPO,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.dreamwaq_m20_teacher import (  # noqa: E402
    DreamWaQM20Teacher,
    M20_LEG_ACTION_IDS,
    M20_WHEEL_ACTION_IDS,
)
import rsl_rl.runners.on_policy_runner as rsl_runner_module  # noqa: E402


setattr(rsl_runner_module, "TANDEMHIMActorCritic", TANDEMHIMActorCritic)
setattr(
    rsl_runner_module,
    "TANDEMPerceptiveHIMActorCritic",
    TANDEMPerceptiveHIMActorCritic,
)
setattr(rsl_runner_module, "TANDEMHIMPPO", TANDEMHIMPPO)


class HIMActionOrderVecEnvWrapper(RslRlVecEnvWrapper):
    """Convert the upstream interleaved policy order to the B2-W manager order."""

    def step(self, actions: torch.Tensor):
        order = (4, 5, 6, 0, 1, 2, 12, 13, 14, 8, 9, 10, 7, 3, 15, 11)
        return super().step(actions[:, order])


class MJLabB2WActionOrderVecEnvWrapper(RslRlVecEnvWrapper):
    """Convert source FL/FR/RL/RR grouped actions to the ATEC manager."""

    def step(self, actions: torch.Tensor):
        order = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14)
        return super().step(actions[:, order])


def _load_exact_actor_only(runner: OnPolicyRunner, checkpoint: Path) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = payload.get("model_state_dict", payload)
    policy = runner.alg.policy
    target = policy.state_dict()
    required = {key for key in target if key.startswith("actor.")}
    copied = set()
    for key in required:
        if key not in source:
            continue
        if source[key].shape != target[key].shape:
            raise RuntimeError(
                f"actor-only shape mismatch for {key}: "
                f"{tuple(source[key].shape)} -> {tuple(target[key].shape)}"
            )
        target[key] = source[key].to(dtype=target[key].dtype)
        copied.add(key)
    missing = sorted(required - copied)
    if missing:
        raise RuntimeError(f"actor-only checkpoint missing tensors: {missing}")
    policy.load_state_dict(target, strict=True)
    print(
        f"[INFO] Exact actor-only evaluation load: {checkpoint} "
        f"({len(copied)} tensors)",
        flush=True,
    )


def _load_pure_leg_forward_actor(checkpoint: Path, device) -> torch.nn.Sequential:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload.get("model_state_dict", payload)
    weights = sorted(
        (
            (int(key.split(".")[1]), value)
            for key, value in state.items()
            if key.startswith("actor.") and key.endswith(".weight")
        ),
        key=lambda item: item[0],
    )
    observation_dim = int(weights[0][1].shape[1]) if weights else -1
    action_dim = int(weights[-1][1].shape[0]) if weights else -1
    if (observation_dim, action_dim) not in ((45, 12), (53, 16)):
        raise RuntimeError(
            "forward transition actor must be 45D->12D or 53D->16D: "
            f"{checkpoint}"
        )
    modules = []
    for index, (_, weight) in enumerate(weights):
        modules.append(torch.nn.Linear(weight.shape[1], weight.shape[0]))
        if index + 1 < len(weights):
            modules.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*modules).to(device)
    actor.load_state_dict(
        {
            key.removeprefix("actor."): value.to(device)
            for key, value in state.items()
            if key.startswith("actor.")
        },
        strict=True,
    )
    actor.eval()
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    actor.tandem_observation_dim = observation_dim
    actor.tandem_action_dim = action_dim
    return actor


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
if args.route_task is not None:
    route_cfg = load_cfg_from_registry(args.route_task, "env_cfg_entry_point")
    cfg.scene.terrain = route_cfg.scene.terrain
    if cfg.events.reset_root is None:
        cfg.events.reset_root = route_cfg.events.reset_root
    if cfg.events.reset_joints is None:
        cfg.events.reset_joints = route_cfg.events.reset_joints
if args.start_x_offset is not None:
    # Logic-TARS environments use their own reset event.  Leaving it enabled
    # makes it run alongside reset_root and silently overwrite the requested
    # route position, so the supposed rough-route test actually starts flat.
    if getattr(cfg.events, "logic_reset_base", None) is not None:
        cfg.events.logic_reset_base = None
    cfg.events.reset_root.params["pose_range"]["x"] = (
        float(args.start_x_offset),
        float(args.start_x_offset),
    )
    cfg.events.reset_root.params["pose_range"]["y"] = (0.0, 0.0)
    cfg.events.reset_root.params["pose_range"]["yaw"] = (0.0, 0.0)
if args.diagnostic_wheel_actuator_damping is not None:
    damping = float(args.diagnostic_wheel_actuator_damping)
    if damping <= 0.0:
        raise ValueError("diagnostic wheel actuator damping must be positive")
    cfg.scene.robot.actuators["wheels"].damping = damping
if args.diagnostic_wheel_actuator_velocity_limit is not None:
    velocity_limit = float(args.diagnostic_wheel_actuator_velocity_limit)
    if velocity_limit <= 0.0:
        raise ValueError("diagnostic wheel actuator velocity limit must be positive")
    cfg.scene.robot.actuators["wheels"].velocity_limit_sim = velocity_limit
# Keep the geometric fallback aligned with Task A's configured option
# boundary.  Previously a caller could evaluate a 9 m reached termination
# while silently retaining the CLI's 3 m relative-progress fallback, which
# produced false-positive "traversal_pass" rows before the option completed.
reached_cfg = getattr(cfg.terminations, "reached", None)
reached_func = getattr(reached_cfg, "func", None)
if (
    args.minimum_traversal_local_x_m is None
    and getattr(reached_func, "__name__", "")
    == "task_a_stair_local_x_reached_bool"
):
    boundary_x = getattr(reached_cfg, "params", {}).get("boundary_x")
    if boundary_x is not None:
        args.minimum_traversal_local_x_m = float(boundary_x)
        print(
            "[INFO] Geometric traversal boundary inherited from Task A "
            f"termination: local_x={args.minimum_traversal_local_x_m:.3f} m",
            flush=True,
        )
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
cfg.tandem_himloco_source_noise = False
if hasattr(cfg, "tandem_mjlab_source_noise"):
    cfg.tandem_mjlab_source_noise = False
if args.disable_option_termination:
    cfg.terminations.reached = None
if args.wheel_action_clip is not None:
    clip = float(args.wheel_action_clip)
    if clip <= 0.0:
        raise ValueError("wheel_action_clip must be positive")
    cfg.actions.wheel_vel.clip = {".*": (-clip, clip)}
raw = gym.make(args.task, cfg=cfg)
if getattr(cfg, "tandem_mjlab_b2w_action_order", False):
    env = MJLabB2WActionOrderVecEnvWrapper(
        raw, clip_actions=runner_cfg.clip_actions
    )
elif "LogicB2W" in args.task:
    # Logic-TARS checkpoint/action manager already share the public
    # FR,FL,RR,RL leg and wheel order.  The HIM wrapper is only for the
    # interleaved Go2W source ABI and would corrupt a Logic actor.
    env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
else:
    env = HIMActionOrderVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
base = env.unwrapped
robot = base.scene["robot"]
runner = OnPolicyRunner(
    env,
    runner_cfg.to_dict(),
    log_dir=None,
    device=runner_cfg.device,
)
if args.actor_only:
    _load_exact_actor_only(runner, args.checkpoint.resolve())
else:
    runner.load(str(args.checkpoint.resolve()), load_optimizer=False)
policy = runner.get_inference_policy(device=base.device)
forward_actor = None
if args.post_traversal_forward_checkpoint is not None:
    forward_actor = _load_pure_leg_forward_actor(
        args.post_traversal_forward_checkpoint.resolve(), base.device
    )
teacher = None
if args.dreamwaq_teacher_checkpoint is not None:
    teacher = DreamWaQM20Teacher()
    teacher.load_public_checkpoint(args.dreamwaq_teacher_checkpoint)
    teacher.to(base.device)
for option_name in ("teacher_leg_blend", "teacher_wheel_blend"):
    value = float(getattr(args, option_name))
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{option_name} must be in [0, 1]")
if (args.teacher_leg_blend > 0.0 or args.teacher_wheel_blend > 0.0) and teacher is None:
    raise ValueError("teacher blending requires --dreamwaq_teacher_checkpoint")

try:
    observations = env.get_observations()
    initial_position = robot.data.root_pos_w.clone()
    initial_env_origins = base.scene.env_origins.clone()
    initial_local_x = initial_position[:, 0] - initial_env_origins[:, 0]
    initial_local_y = initial_position[:, 1] - initial_env_origins[:, 1]
    # Terrain curriculum updates origins during the automatic reset inside
    # ``env.step``.  Keep the evaluated episode's assignment rather than
    # accidentally reporting the next episode's row and column at CSV time.
    initial_terrain_types = base.scene.terrain.terrain_types.reshape(-1).clone()
    initial_terrain_levels = base.scene.terrain.terrain_levels.reshape(-1).clone()
    initial_hits_z = base.scene["height_scanner"].data.ray_hits_w[..., 2]
    initial_scan = initial_hits_z.reshape(base.num_envs, 11, 17)
    initial_center_height = torch.nanmedian(
        initial_scan[:, :, 7:10].reshape(base.num_envs, -1), dim=1
    ).values
    initial_ahead_height = torch.nanmedian(
        initial_scan[:, :, 10:17].reshape(base.num_envs, -1), dim=1
    ).values
    initial_ahead_delta = torch.nan_to_num(
        initial_ahead_height - initial_center_height,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    maximum_ahead_delta = initial_ahead_delta.clone()
    minimum_ahead_delta = initial_ahead_delta.clone()
    maximum_center_terrain_gain = torch.zeros(
        base.num_envs, device=base.device
    )
    active = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    failed = torch.zeros_like(active)
    first_done_step = torch.full(
        (base.num_envs,), int(args.steps), dtype=torch.long, device=base.device
    )
    maximum_progress = torch.zeros(base.num_envs, device=base.device)
    maximum_local_x = initial_local_x.clone()
    maximum_height_gain = torch.zeros_like(maximum_progress)
    maximum_tilt = torch.zeros_like(maximum_progress)
    maximum_tilt_to_traversal = torch.zeros_like(maximum_progress)
    maximum_wheel_speed_to_traversal = torch.zeros_like(maximum_progress)
    maximum_wheel_speed_step_to_traversal = torch.full(
        (base.num_envs,), -1, dtype=torch.long, device=base.device
    )
    traversal_complete = torch.zeros_like(active)
    failed_before_traversal = torch.zeros_like(active)
    option_reached = torch.zeros_like(active)
    termination_flags = {
        name: torch.zeros_like(active)
        for name in ("reached", "bad_contact", "tilt", "low_height", "time_out")
    }
    traversal_completion_step = torch.full(
        (base.num_envs,), -1, dtype=torch.long, device=base.device
    )
    sum_vx = torch.zeros_like(maximum_progress)
    wheel_ids, _ = robot.find_joints(
        ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
        preserve_order=True,
    )
    manager_leg_ids, _ = robot.find_joints(
        [
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        ],
        preserve_order=True,
    )
    forward_previous_action = torch.zeros(
        base.num_envs, 16, device=base.device
    )
    diagnostic_wheel_action_ids = (
        (12, 13, 14, 15)
        if getattr(cfg, "tandem_mjlab_b2w_action_order", False)
        else M20_WHEEL_ACTION_IDS
    )
    policy_wheel_action_sum = torch.zeros(4, device=base.device)
    policy_action_sample_count = 0
    wheel_samples = torch.full(
        (base.num_envs, int(args.steps), 4),
        torch.nan,
        device=base.device,
    )

    for step in range(int(args.steps)):
        before = active.clone()
        with torch.inference_mode():
            if args.post_traversal_zero_command:
                command_term = base.command_manager.get_term("locomotion")
                # UniformVelocityCommand exposes the live command through
                # vel_command_b.  Some unrelated command terms use _command,
                # so prefer the public velocity buffer here.
                command = getattr(command_term, "vel_command_b", None)
                if command is None:
                    command = getattr(command_term, "_command", None)
                if not torch.is_tensor(command):
                    raise RuntimeError(
                        "post_traversal_zero_command requires a writable velocity command"
                    )
                command[traversal_complete] = 0.0
            actions = policy(observations)
            policy_wheel_action_sum += actions[
                before
            ][:, list(diagnostic_wheel_action_ids)
            ].sum(dim=0)
            policy_action_sample_count += int(before.sum().item())
            if args.post_traversal_zero_action:
                actions[traversal_complete] = 0.0
            if forward_actor is not None and bool(traversal_complete.any().item()):
                command = base.command_manager.get_command("locomotion")
                common = (
                    0.25 * robot.data.root_ang_vel_b,
                    robot.data.projected_gravity_b,
                    command,
                    robot.data.joint_pos[:, manager_leg_ids]
                    - robot.data.default_joint_pos[:, manager_leg_ids],
                    0.05 * robot.data.joint_vel[:, manager_leg_ids],
                )
                if forward_actor.tandem_observation_dim == 45:
                    forward_observation = torch.cat(
                        (*common, forward_previous_action[:, :12]), dim=1
                    )
                    manager_legs = forward_actor(forward_observation).clamp(
                        -1.0, 1.0
                    )
                    wheel_coordinate = float(
                        args.post_traversal_forward_wheel_target_radps
                    ) / 5.0
                    manager_action = torch.cat(
                        (
                            manager_legs,
                            manager_legs.new_full(
                                (base.num_envs, 4), wheel_coordinate
                            ),
                        ),
                        dim=1,
                    )
                else:
                    forward_observation = torch.cat(
                        (
                            *common,
                            0.05 * robot.data.joint_vel[:, wheel_ids],
                            forward_previous_action,
                        ),
                        dim=1,
                    )
                    manager_action = forward_actor(forward_observation).clamp(
                        -1.0, 1.0
                    )
                manager_to_source = torch.as_tensor(
                    (3, 4, 5, 13, 0, 1, 2, 12, 9, 10, 11, 15, 6, 7, 8, 14),
                    device=base.device,
                    dtype=torch.long,
                )
                source_action = manager_action[:, manager_to_source]
                actions[traversal_complete] = source_action[traversal_complete]
                forward_previous_action[traversal_complete] = manager_action[
                    traversal_complete
                ]
            if teacher is not None and (
                args.teacher_leg_blend > 0.0 or args.teacher_wheel_blend > 0.0
            ):
                teacher_actions = teacher(observations["policy"]).clamp(
                    -float(args.teacher_action_clip),
                    float(args.teacher_action_clip),
                )
                leg_ids = torch.as_tensor(
                    M20_LEG_ACTION_IDS, device=actions.device, dtype=torch.long
                )
                blend = float(args.teacher_leg_blend)
                actions[:, leg_ids] = (
                    (1.0 - blend) * actions[:, leg_ids]
                    + blend * teacher_actions[:, leg_ids]
                )
                teacher_wheel_ids = torch.as_tensor(
                    diagnostic_wheel_action_ids,
                    device=actions.device,
                    dtype=torch.long,
                )
                wheel_blend = float(args.teacher_wheel_blend)
                actions[:, teacher_wheel_ids] = (
                    (1.0 - wheel_blend) * actions[:, teacher_wheel_ids]
                    + wheel_blend * teacher_actions[:, teacher_wheel_ids]
                )
            if args.wheel_action_override is not None:
                diagnostic_wheel_ids = torch.as_tensor(
                    diagnostic_wheel_action_ids,
                    device=actions.device,
                    dtype=torch.long,
                )
                actions[:, diagnostic_wheel_ids] = float(
                    args.wheel_action_override
                )
            if args.wheel_action_override_values is not None:
                diagnostic_wheel_ids = torch.as_tensor(
                    diagnostic_wheel_action_ids,
                    device=actions.device,
                    dtype=torch.long,
                )
                diagnostic_values = actions.new_tensor(
                    args.wheel_action_override_values
                )
                actions[:, diagnostic_wheel_ids] = diagnostic_values
            if args.wheel_speed_governor_gain > 0.0:
                governor_wheel_ids = torch.as_tensor(
                    diagnostic_wheel_action_ids,
                    device=actions.device,
                    dtype=torch.long,
                )
                speed_error = (
                    robot.data.root_lin_vel_b[:, 0]
                    - float(args.wheel_speed_governor_target_mps)
                )
                actions[:, governor_wheel_ids] -= (
                    float(args.wheel_speed_governor_gain)
                    * speed_error.unsqueeze(-1)
                )
            if (
                args.wheel_actual_speed_limit_radps > 0.0
                and args.wheel_actual_speed_brake_gain > 0.0
            ):
                # Align policy wheel coordinates with the measured manager
                # order FR, FL, RR, RL.  This is an external safety feedback
                # around the learned actor, not a replacement locomotion FSM.
                if getattr(cfg, "tandem_mjlab_b2w_action_order", False):
                    feedback_action_ids = (13, 12, 15, 14)
                else:
                    feedback_action_ids = (7, 3, 15, 11)
                feedback_ids = torch.as_tensor(
                    feedback_action_ids,
                    device=actions.device,
                    dtype=torch.long,
                )
                actual_wheel_speed = robot.data.joint_vel[:, wheel_ids]
                excess = (
                    actual_wheel_speed.abs()
                    - float(args.wheel_actual_speed_limit_radps)
                ).clamp_min(0.0)
                actions[:, feedback_ids] -= (
                    float(args.wheel_actual_speed_brake_gain)
                    * excess
                    * actual_wheel_speed.sign()
                )
            observations, _, dones, _ = env.step(actions)
        # ManagerBasedRLEnv resets terminated environments inside ``step``.
        # Consequently the robot tensors below already contain the reset pose
        # for ``dones``.  Never use those samples for geometric progress or
        # safety metrics: a terrain-origin jump can otherwise masquerade as a
        # successful traversal on the exact step that the robot failed.
        newly_done = before & dones.bool()
        valid_post_step = before & ~newly_done
        displacement = robot.data.root_pos_w - initial_position
        progress = displacement[:, 0]
        local_x = robot.data.root_pos_w[:, 0] - base.scene.env_origins[:, 0]
        height_gain = displacement[:, 2]
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        maximum_progress[valid_post_step] = torch.maximum(
            maximum_progress[valid_post_step], progress[valid_post_step]
        )
        maximum_local_x[valid_post_step] = torch.maximum(
            maximum_local_x[valid_post_step], local_x[valid_post_step]
        )
        maximum_height_gain[valid_post_step] = torch.maximum(
            maximum_height_gain[valid_post_step], height_gain[valid_post_step]
        )
        maximum_tilt[valid_post_step] = torch.maximum(
            maximum_tilt[valid_post_step], tilt[valid_post_step]
        )
        before_completion = valid_post_step & ~traversal_complete
        maximum_tilt_to_traversal[before_completion] = torch.maximum(
            maximum_tilt_to_traversal[before_completion],
            tilt[before_completion],
        )
        hits_z = base.scene["height_scanner"].data.ray_hits_w[..., 2]
        scan = hits_z.reshape(base.num_envs, 11, 17)
        center_height = torch.nanmedian(
            scan[:, :, 7:10].reshape(base.num_envs, -1), dim=1
        ).values
        center_terrain_gain = torch.nan_to_num(
            center_height - initial_center_height,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        maximum_center_terrain_gain[valid_post_step] = torch.maximum(
            maximum_center_terrain_gain[valid_post_step],
            center_terrain_gain[valid_post_step],
        )
        ahead_height = torch.nanmedian(
            scan[:, :, 10:17].reshape(base.num_envs, -1), dim=1
        ).values
        ahead_delta = torch.nan_to_num(
            ahead_height - center_height,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        maximum_ahead_delta[valid_post_step] = torch.maximum(
            maximum_ahead_delta[valid_post_step], ahead_delta[valid_post_step]
        )
        minimum_ahead_delta[valid_post_step] = torch.minimum(
            minimum_ahead_delta[valid_post_step], ahead_delta[valid_post_step]
        )
        sum_vx[valid_post_step] += robot.data.root_lin_vel_b[valid_post_step, 0]
        wheel_velocity = robot.data.joint_vel[:, wheel_ids].abs()
        wheel_samples[valid_post_step, step] = wheel_velocity[valid_post_step]
        step_wheel_max = wheel_velocity.amax(dim=1)
        new_wheel_peak = before_completion & (
            step_wheel_max > maximum_wheel_speed_to_traversal
        )
        maximum_wheel_speed_to_traversal[new_wheel_peak] = step_wheel_max[
            new_wheel_peak
        ]
        maximum_wheel_speed_step_to_traversal[new_wheel_peak] = step + 1
        if args.minimum_traversal_local_x_m is None:
            completion_coordinate = progress
            completion_threshold = float(args.minimum_traversal_progress_m)
        else:
            completion_coordinate = local_x
            completion_threshold = float(args.minimum_traversal_local_x_m)
        newly_complete = valid_post_step & ~traversal_complete & (
            completion_coordinate >= completion_threshold
        )
        traversal_completion_step[newly_complete] = step + 1
        traversal_complete |= newly_complete
        try:
            reached_term = base.termination_manager.get_term("reached").bool()
        except KeyError:
            reached_term = torch.zeros_like(active)
        for termination_name, recorded in termination_flags.items():
            try:
                term_value = base.termination_manager.get_term(
                    termination_name
                ).bool()
            except KeyError:
                continue
            recorded |= newly_done & term_value
        newly_option_reached = newly_done & reached_term
        option_reached |= newly_option_reached
        newly_completed_by_option = newly_option_reached & ~traversal_complete
        traversal_completion_step[newly_completed_by_option] = step + 1
        traversal_complete |= newly_option_reached
        failed |= newly_done & ~base.termination_manager.time_outs.bool()
        failed_before_traversal |= (
            newly_done
            & ~traversal_complete
            & ~base.termination_manager.time_outs.bool()
        )
        first_done_step[newly_done] = step + 1
        active &= ~newly_done
        if not bool(active.any().item()):
            break

    flattened_wheels = wheel_samples.reshape(base.num_envs, -1)
    wheel_p95 = torch.nanquantile(flattened_wheels, 0.95, dim=1)
    wheel_p99 = torch.nanquantile(flattened_wheels, 0.99, dim=1)
    wheel_max = torch.nan_to_num(flattened_wheels, nan=0.0).amax(dim=1)
    rows = []
    for env_id in range(base.num_envs):
        duration = max(int(first_done_step[env_id].item()), 1)
        row = {
            "seed": int(args.seed),
            "env_id": env_id,
            "terrain_type": int(initial_terrain_types[env_id].item()),
            "terrain_level": int(initial_terrain_levels[env_id].item()),
            "initial_ahead_height_delta_m": float(
                initial_ahead_delta[env_id].item()
            ),
            "maximum_ahead_height_delta_m": float(
                maximum_ahead_delta[env_id].item()
            ),
            "minimum_ahead_height_delta_m": float(
                minimum_ahead_delta[env_id].item()
            ),
            "steps_survived": duration,
            "failed": int(failed[env_id].item()),
            "failed_before_traversal_completion": int(
                failed_before_traversal[env_id].item()
            ),
            "traversal_completed": int(traversal_complete[env_id].item()),
            "option_reached": int(option_reached[env_id].item()),
            "termination_reached": int(
                termination_flags["reached"][env_id].item()
            ),
            "termination_bad_contact": int(
                termination_flags["bad_contact"][env_id].item()
            ),
            "termination_tilt": int(
                termination_flags["tilt"][env_id].item()
            ),
            "termination_low_height": int(
                termination_flags["low_height"][env_id].item()
            ),
            "termination_time_out": int(
                termination_flags["time_out"][env_id].item()
            ),
            "traversal_completion_step": int(
                traversal_completion_step[env_id].item()
            ),
            "completion_boundary": (
                "relative_progress"
                if args.minimum_traversal_local_x_m is None
                else "terrain_local_x"
            ),
            "completion_boundary_m": float(
                args.minimum_traversal_progress_m
                if args.minimum_traversal_local_x_m is None
                else args.minimum_traversal_local_x_m
            ),
            "initial_local_x_m": float(initial_local_x[env_id].item()),
            "initial_local_y_m": float(initial_local_y[env_id].item()),
            "maximum_local_x_m": float(maximum_local_x[env_id].item()),
            "maximum_center_terrain_gain_m": float(
                maximum_center_terrain_gain[env_id].item()
            ),
            "max_progress_m": float(maximum_progress[env_id].item()),
            "max_height_gain_m": float(maximum_height_gain[env_id].item()),
            "mean_vx_mps": float(sum_vx[env_id].item() / duration),
            "max_tilt_rad": float(maximum_tilt[env_id].item()),
            "max_tilt_to_traversal_rad": float(
                maximum_tilt_to_traversal[env_id].item()
            ),
            "wheel_velocity_p95_radps": float(wheel_p95[env_id].item()),
            "wheel_velocity_p99_radps": float(wheel_p99[env_id].item()),
            "max_wheel_velocity_radps": float(wheel_max[env_id].item()),
            "max_wheel_velocity_to_traversal_radps": float(
                maximum_wheel_speed_to_traversal[env_id].item()
            ),
            "max_wheel_velocity_step_to_traversal": int(
                maximum_wheel_speed_step_to_traversal[env_id].item()
            ),
        }
        row["lift_progress_probe_pass"] = int(
            not row["failed"]
            and row["max_progress_m"] >= 0.20
            and row["max_height_gain_m"] >= 0.012
            and row["max_tilt_rad"] <= 0.45
        )
        row["first_riser_pass"] = int(
            not row["failed"]
            and row["maximum_local_x_m"] >= 1.50
            and row["maximum_center_terrain_gain_m"] >= 0.025
            and row["max_tilt_rad"] <= 0.50
        )
        row["geometric_traversal_pass"] = int(
            row["traversal_completed"]
            and not row["failed_before_traversal_completion"]
            and row["max_tilt_to_traversal_rad"]
            <= args.maximum_traversal_tilt_rad
        )
        observation_end_step = (
            row["steps_survived"] if row["failed"] else int(args.steps)
        )
        row["post_traversal_grace_pass"] = int(
            row["traversal_completion_step"] >= 0
            and observation_end_step
            >= row["traversal_completion_step"]
            + int(args.post_traversal_grace_steps)
        )
        row["option_completion_pass"] = int(
            row["option_reached"]
            and not row["failed_before_traversal_completion"]
            and row["max_tilt_to_traversal_rad"]
            <= args.maximum_traversal_tilt_rad
        )
        row["conservative_flat_p99_pass"] = int(
            row["wheel_velocity_p99_radps"] <= args.maximum_wheel_p99_radps
        )
        row["sim_actuator_ceiling_pass"] = int(
            row["max_wheel_velocity_to_traversal_radps"]
            <= args.maximum_wheel_velocity_radps
        )
        row["traversal_pass"] = int(
            (
                row["option_completion_pass"]
                or (
                    row["geometric_traversal_pass"]
                    and row["post_traversal_grace_pass"]
                )
            )
            and row["sim_actuator_ceiling_pass"]
        )
        rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    first_riser_passes = sum(row["first_riser_pass"] for row in rows)
    geometric_passes = sum(row["geometric_traversal_pass"] for row in rows)
    traversal_passes = sum(row["traversal_pass"] for row in rows)
    conservative_p99_passes = sum(
        row["conservative_flat_p99_pass"] for row in rows
    )
    sim_ceiling_passes = sum(row["sim_actuator_ceiling_pass"] for row in rows)
    failures = sum(row["failed"] for row in rows)
    print(
        "HIMLOCO_TASK_A_STAIRS "
        f"seed={args.seed} first_riser_pass={first_riser_passes}/{len(rows)} "
        f"geometric_traversal_pass={geometric_passes}/{len(rows)} "
        f"traversal_pass={traversal_passes}/{len(rows)} failures={failures} "
        f"conservative_p99_pass={conservative_p99_passes}/{len(rows)} "
        f"sim_actuator_ceiling_pass={sim_ceiling_passes}/{len(rows)} "
        f"progress_mean={sum(r['max_progress_m'] for r in rows)/len(rows):.4f} "
        f"height_mean={sum(r['max_height_gain_m'] for r in rows)/len(rows):.4f} "
        f"tilt_to_traversal_max="
        f"{max(r['max_tilt_to_traversal_rad'] for r in rows):.4f} "
        f"tilt_all_time_max={max(r['max_tilt_rad'] for r in rows):.4f} "
        f"wheel_p99_max={max(r['wheel_velocity_p99_radps'] for r in rows):.4f} "
        f"policy_wheel_action_mean="
        f"{(policy_wheel_action_sum / max(policy_action_sample_count, 1)).tolist()} "
        f"out={args.out_csv}",
        flush=True,
    )
finally:
    env.close()
    app.close()
