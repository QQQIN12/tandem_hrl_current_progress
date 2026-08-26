"""Probe a public 45->12 ATEC leg PPO on the exact Task-A rough tile."""

from __future__ import annotations

import argparse
import copy

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
policy_group = parser.add_mutually_exclusive_group(required=True)
policy_group.add_argument("--policy")
policy_group.add_argument("--raw_checkpoint")
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--command_vx", type=float, default=0.8)
parser.add_argument("--command_wz", type=float, default=0.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--action_clip", type=float, default=1.0)
parser.add_argument("--wheel_velocity_target", type=float, default=0.0)
parser.add_argument("--start_x", type=float, default=0.0)
parser.add_argument("--episode_length_s", type=float, default=20.0)
parser.add_argument("--wheel_heading_kp", type=float, default=0.0)
parser.add_argument("--wheel_heading_max_delta", type=float, default=1.5)
parser.add_argument("--wheel_command_yaw_gain", type=float, default=0.0)
parser.add_argument("--route_observation", action="store_true")
parser.add_argument("--flat_terrain", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.task_a_env_cfg import (  # noqa: E402
    TANDEMTaskAPureLegFlatBootstrapSkillEnvCfg,
    TANDEMTaskAPureLegRoughWheelAssistSkillEnvCfg,
    TANDEMTaskAPureLegRoughStraightSkillEnvCfg,
    TASK_A_ROUGH_ROW2_TERRAIN_CFG,
)


if args.flat_terrain:
    cfg = TANDEMTaskAPureLegFlatBootstrapSkillEnvCfg()
elif args.route_observation:
    cfg = TANDEMTaskAPureLegRoughWheelAssistSkillEnvCfg()
else:
    cfg = TANDEMTaskAPureLegRoughStraightSkillEnvCfg()
cfg.actions.wheel_hold.velocity_target = float(args.wheel_velocity_target)
cfg.episode_length_s = float(args.episode_length_s)
cfg.seed = int(args.seed)
cfg.scene.num_envs = 1
if not args.flat_terrain:
    cfg.scene.terrain = copy.deepcopy(TASK_A_ROUGH_ROW2_TERRAIN_CFG)
    cfg.scene.terrain.max_init_terrain_level = 0
cfg.events.reset_root.params["pose_range"] = {
    "x": (args.start_x, args.start_x), "y": (0.0, 0.0), "yaw": (0.0, 0.0)
}
cfg.events.reset_root.params["velocity_range"] = {
    "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
}
cfg.events.reset_joints.params["position_range"] = (0.0, 0.0)
for sensor_cfg in vars(cfg.scene).values():
    if hasattr(sensor_cfg, "filter_prim_paths_expr"):
        sensor_cfg.filter_prim_paths_expr = []

env = ManagerBasedRLEnv(cfg)
print("PUBLIC_PURELEG_STAGE env_ready", flush=True)


class RawRslActor(torch.nn.Module):
    def __init__(self, payload: dict):
        super().__init__()
        state = payload.get("model_state_dict", payload)
        input_dim = int(state["actor.0.weight"].shape[1])
        self.input_dim = input_dim
        self.actor = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 512),
            torch.nn.ELU(),
            torch.nn.Linear(512, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 12),
        )
        actor_state = {
            key[len("actor.") :]: value
            for key, value in state.items()
            if key.startswith("actor.")
        }
        self.actor.load_state_dict(actor_state, strict=True)
        mean = state.get(
            "actor_obs_normalizer._mean", torch.zeros(1, input_dim)
        )
        std = state.get(
            "actor_obs_normalizer._std", torch.ones(1, input_dim)
        )
        self.register_buffer("obs_mean", mean.reshape(1, input_dim).clone())
        self.register_buffer(
            "obs_std", std.reshape(1, input_dim).clamp_min(1.0e-6).clone()
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor((obs - self.obs_mean) / self.obs_std)


if args.raw_checkpoint:
    payload = torch.load(args.raw_checkpoint, map_location="cpu", weights_only=False)
    policy = RawRslActor(payload).to(env.device).eval()
    policy_input_dim = policy.input_dim
else:
    policy = torch.jit.load(args.policy, map_location=env.device).eval()
    policy_input_dim = 45
print("PUBLIC_PURELEG_STAGE policy_loaded", flush=True)
with torch.inference_mode():
    zero_action = policy(torch.zeros((1, policy_input_dim), device=env.device))
print(
    f"PUBLIC_PURELEG_STAGE zero_action_max={float(zero_action.abs().max().item()):.6f}",
    flush=True,
)
try:
    observations, _ = env.reset()
    print("PUBLIC_PURELEG_STAGE env_reset", flush=True)
    term = env.command_manager.get_term("locomotion")
    print(f"PUBLIC_PURELEG_STAGE command_term={type(term).__name__}", flush=True)
    command = getattr(term, "_command", None)
    if not torch.is_tensor(command):
        command = getattr(term, "vel_command_b", None)
    if not torch.is_tensor(command):
        raise RuntimeError("locomotion command tensor unavailable")
    robot = env.scene["robot"]
    wheel_ids, _ = robot.find_joints(
        cfg.actions.wheel_hold.joint_names, preserve_order=True
    )
    wheel_term = env.action_manager.get_term("wheel_hold")
    wheel_pattern = torch.tensor(
        (1.0, -1.0, 1.0, -1.0), device=env.device
    ).view(1, 4)
    command_wheel_pattern = -wheel_pattern
    print(f"PUBLIC_PURELEG_STAGE rollout_start steps={args.steps}", flush=True)
    print("PUBLIC_PURELEG_STAGE root_read_before", flush=True)
    start_x = float(robot.data.root_pos_w[0, 0].item())
    start_y = float(robot.data.root_pos_w[0, 1].item())
    print(
        f"PUBLIC_PURELEG_STAGE root_read_after x={start_x:.6f} y={start_y:.6f}",
        flush=True,
    )
    max_x = start_x
    max_planar_drift = 0.0
    max_tilt = 0.0
    max_abs_yaw = 0.0
    max_actual_wheel = 0.0
    terminal = False
    for step in range(1, int(args.steps) + 1):
        command[:] = command.new_tensor(
            (args.command_vx, 0.0, args.command_wz)
        )
        quat_before = robot.data.root_quat_w[:, :]
        yaw_before = torch.atan2(
            2.0
            * (
                quat_before[:, 0] * quat_before[:, 3]
                + quat_before[:, 1] * quat_before[:, 2]
            ),
            1.0
            - 2.0
            * (quat_before[:, 2].square() + quat_before[:, 3].square()),
        )
        heading_delta = (
            -float(args.wheel_heading_kp) * yaw_before
        ).clamp(
            -float(args.wheel_heading_max_delta),
            float(args.wheel_heading_max_delta),
        )
        wheel_term._target[:] = (
            float(args.wheel_velocity_target)
            + heading_delta.unsqueeze(1) * wheel_pattern
            + float(args.wheel_command_yaw_gain)
            * (0.5 * 0.4693 / 0.11)
            * float(args.command_wz)
            * command_wheel_pattern
        )
        obs = observations["policy"] if isinstance(observations, dict) else observations
        if obs.shape[-1] < policy_input_dim:
            raise RuntimeError(
                f"expected at least {policy_input_dim}-D observation, got {tuple(obs.shape)}"
            )
        policy_obs = obs[:, :policy_input_dim]
        with torch.inference_mode():
            raw_action = policy(policy_obs)
        action = raw_action.clamp(-args.action_clip, args.action_clip)
        if step == 1:
            print(
                f"PUBLIC_PURELEG_STAGE pre_step obs={tuple(obs.shape)} "
                f"obs_min={float(obs.min().item()):.6f} obs_max={float(obs.max().item()):.6f} "
                f"action={tuple(action.shape)} finite={bool(torch.isfinite(action).all().item())} "
                f"raw_max={float(raw_action.abs().max().item()):.6f} "
                f"values={action.detach().cpu().tolist()}",
                flush=True,
            )
        observations, _, terminated, truncated, _ = env.step(action)
        x = float(robot.data.root_pos_w[0, 0].item())
        y = float(robot.data.root_pos_w[0, 1].item())
        max_x = max(max_x, x)
        planar_drift = ((x - start_x) ** 2 + (y - start_y) ** 2) ** 0.5
        max_planar_drift = max(max_planar_drift, planar_drift)
        gravity_xy = torch.linalg.vector_norm(
            robot.data.projected_gravity_b[0, :2]
        ).clamp(0.0, 1.0)
        tilt = float(torch.asin(gravity_xy).item())
        max_tilt = max(max_tilt, tilt)
        quat = robot.data.root_quat_w[0]
        yaw = float(
            torch.atan2(
                2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                1.0 - 2.0 * (quat[2].square() + quat[3].square()),
            ).item()
        )
        max_abs_yaw = max(max_abs_yaw, abs(yaw))
        actual_wheel = float(robot.data.joint_vel[0, wheel_ids].abs().max().item())
        max_actual_wheel = max(max_actual_wheel, actual_wheel)
        terminal = bool((terminated | truncated)[0].item())
        if step == 1 or step % 100 == 0 or terminal:
            print(
                "PUBLIC_PURELEG_TASK_A_PROGRESS "
                f"step={step} x={x:.6f} y={y:.6f} max_x={max_x:.6f} "
                f"vx={float(robot.data.root_lin_vel_b[0, 0].item()):.6f} "
                f"tilt={tilt:.6f} yaw={yaw:.6f} "
                f"raw_action_max={float(raw_action.abs().max().item()):.6f} "
                f"action_max={float(action.abs().max().item()):.6f} "
                f"actual_wheel={actual_wheel:.6f} "
                f"terminal={terminal}",
                flush=True,
            )
        if terminal:
            break
    print(
        "PUBLIC_PURELEG_TASK_A_SUMMARY "
        f"seed={args.seed} start_x={start_x:.6f} start_y={start_y:.6f} "
        f"final_x={float(robot.data.root_pos_w[0, 0].item()):.6f} "
        f"final_y={float(robot.data.root_pos_w[0, 1].item()):.6f} "
        f"max_x={max_x:.6f} progress={max_x-start_x:.6f} "
        f"max_planar_drift={max_planar_drift:.6f} "
        f"max_tilt={max_tilt:.6f} max_abs_yaw={max_abs_yaw:.6f} "
        f"max_actual_wheel={max_actual_wheel:.6f} "
        f"wheel_target={args.wheel_velocity_target:.6f} terminal={terminal}",
        flush=True,
    )
except BaseException as exc:
    print(
        f"PUBLIC_PURELEG_STAGE exception={type(exc).__name__}:{exc}",
        flush=True,
    )
    raise
finally:
    env.close()
    app.close()
