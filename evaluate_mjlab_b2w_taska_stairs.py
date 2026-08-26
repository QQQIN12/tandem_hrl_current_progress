"""Zero-shot Task-A evaluation for the public mjlab B2-W stair PPO.

The adapter preserves the source 242-D observation, empirical normalizer,
50 Hz policy rate, MLP, and source action semantics.  Only the B2-W joint
ordering and the simulator asset boundary are translated explicitly.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default=(
        "TANDEM-HRL-ATEC-TaskA-OfficialB2W-"
        "PerceptiveHIMLocoStairsDownTaskAAcceptance-v0"
    ),
)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--wheel_action_scale", type=float, default=20.0)
parser.add_argument(
    "--wheel_target_limit_radps",
    type=float,
    default=50.0,
    help="Symmetric physical wheel-target limit after the source scale.",
)
parser.add_argument("--out_csv", type=Path, required=True)
parser.add_argument("--minimum_traversal_progress_m", type=float, default=3.0)
parser.add_argument("--maximum_traversal_tilt_rad", type=float, default=0.65)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


SOURCE_LEG_JOINTS = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
SOURCE_WHEEL_JOINTS = (
    "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint",
)
SOURCE_INTERLEAVED_JOINTS = tuple(
    joint
    for leg, wheel in zip(
        ("FL", "FR", "RL", "RR"), SOURCE_WHEEL_JOINTS, strict=True
    )
    for joint in (
        f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint", wheel
    )
)
# Source action: FL,FR,RL,RR legs then FL,FR,RL,RR wheels.
# Isaac manager: FR,FL,RR,RL legs then FR,FL,RR,RL wheels.
SOURCE_TO_MANAGER = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14)


class FrozenMJLabActor(nn.Module):
    def __init__(self, checkpoint: Path, device: str):
        super().__init__()
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload["actor_state_dict"]
        self.register_buffer("mean", state["obs_normalizer._mean"].clone())
        self.register_buffer("std", state["obs_normalizer._std"].clone())
        self.mlp = nn.Sequential(
            nn.Linear(242, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 16),
        )
        mlp_state = {
            key.removeprefix("mlp."): value
            for key, value in state.items()
            if key.startswith("mlp.")
        }
        self.mlp.load_state_dict(mlp_state, strict=True)
        self.to(device)
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        normalized = (observation - self.mean) / (self.std + 1.0e-2)
        return self.mlp(normalized)


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
cfg.tandem_himloco_source_noise = False
# Exact source action contract. The CLI limit lets the exact 50 rad/s motor
# envelope and a task-specific conservative envelope be evaluated separately.
cfg.actions.leg_pos.scale = {".*": 0.25}
cfg.actions.wheel_vel.scale = float(args.wheel_action_scale)
limit_policy_coordinate = float(args.wheel_target_limit_radps) / max(
    float(args.wheel_action_scale), 1.0e-6
)
cfg.actions.wheel_vel.clip = {
    ".*": (-limit_policy_coordinate, limit_policy_coordinate)
}
raw = gym.make(args.task, cfg=cfg)
base = raw.unwrapped
robot = base.scene["robot"]
actor = FrozenMJLabActor(args.checkpoint.resolve(), str(base.device))

leg_ids, resolved_legs = robot.find_joints(
    list(SOURCE_LEG_JOINTS), preserve_order=True
)
wheel_ids, resolved_wheels = robot.find_joints(
    list(SOURCE_WHEEL_JOINTS), preserve_order=True
)
interleaved_ids, resolved_interleaved = robot.find_joints(
    list(SOURCE_INTERLEAVED_JOINTS), preserve_order=True
)
if tuple(resolved_legs) != SOURCE_LEG_JOINTS:
    raise RuntimeError(f"leg order mismatch: {resolved_legs}")
if tuple(resolved_wheels) != SOURCE_WHEEL_JOINTS:
    raise RuntimeError(f"wheel order mismatch: {resolved_wheels}")
if tuple(resolved_interleaved) != SOURCE_INTERLEAVED_JOINTS:
    raise RuntimeError(f"interleaved joint order mismatch: {resolved_interleaved}")


def source_observation(last_source_action: torch.Tensor) -> torch.Tensor:
    command = base.command_manager.get_command("locomotion")
    phase_scalar = (
        (base.episode_length_buf.float() * float(base.step_dt)) % 0.6
    ) / 0.6
    phase = torch.stack(
        (torch.sin(phase_scalar * 2.0 * torch.pi),
         torch.cos(phase_scalar * 2.0 * torch.pi)),
        dim=1,
    )
    standing = torch.linalg.vector_norm(command, dim=1) < 0.1
    phase[standing] = 0.0
    joint_position = (
        robot.data.joint_pos[:, leg_ids]
        - robot.data.default_joint_pos[:, leg_ids]
    )
    joint_velocity = robot.data.joint_vel[:, interleaved_ids]
    hits_z = base.scene["height_scanner"].data.ray_hits_w[..., 2].reshape(
        base.num_envs, -1
    )
    height_scan = robot.data.root_pos_w[:, 2:3] - hits_z
    height_scan = torch.nan_to_num(
        height_scan, nan=5.0, posinf=5.0, neginf=5.0
    ) * 0.2
    observation = torch.cat(
        (
            robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            command,
            phase,
            joint_position,
            joint_velocity,
            last_source_action,
            height_scan,
        ),
        dim=1,
    )
    if observation.shape[1] != 242:
        raise RuntimeError(f"mjlab actor expects 242-D, got {observation.shape}")
    return observation


try:
    raw.reset(seed=int(args.seed))
    initial_position = robot.data.root_pos_w.clone()
    active = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    failed = torch.zeros_like(active)
    maximum_progress = torch.zeros(base.num_envs, device=base.device)
    maximum_tilt = torch.zeros_like(maximum_progress)
    maximum_wheel = torch.zeros_like(maximum_progress)
    wheel_history = torch.full(
        (base.num_envs, int(args.steps), 4), torch.nan, device=base.device
    )
    last_source_action = torch.zeros(
        base.num_envs, 16, device=base.device
    )
    action_order = torch.tensor(
        SOURCE_TO_MANAGER, device=base.device, dtype=torch.long
    )

    for step in range(int(args.steps)):
        before = active.clone()
        with torch.inference_mode():
            source_action = actor(source_observation(last_source_action))
            manager_action = source_action[:, action_order]
            _, _, terminated, truncated, _ = raw.step(manager_action)
        done = terminated.bool() | truncated.bool()
        valid = before & ~done
        displacement = robot.data.root_pos_w - initial_position
        progress = displacement[:, 0]
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        measured_wheels = robot.data.joint_vel[:, wheel_ids].abs()
        maximum_progress[valid] = torch.maximum(
            maximum_progress[valid], progress[valid]
        )
        maximum_tilt[valid] = torch.maximum(maximum_tilt[valid], tilt[valid])
        maximum_wheel[valid] = torch.maximum(
            maximum_wheel[valid], measured_wheels[valid].amax(dim=1)
        )
        wheel_history[valid, step] = measured_wheels[valid]
        newly_done = before & done
        failed |= newly_done & terminated.bool()
        active &= ~newly_done
        last_source_action[:] = source_action
        last_source_action[newly_done] = 0.0
        if not bool(active.any().item()):
            break

    flattened_wheels = wheel_history.reshape(base.num_envs, -1)
    wheel_p99 = torch.nanquantile(flattened_wheels, 0.99, dim=1)
    terrain_levels = base.scene.terrain.terrain_levels.reshape(-1)
    rows = []
    for env_id in range(base.num_envs):
        geometric_pass = (
            not bool(failed[env_id].item())
            and float(maximum_progress[env_id].item())
            >= float(args.minimum_traversal_progress_m)
            and float(maximum_tilt[env_id].item())
            <= float(args.maximum_traversal_tilt_rad)
        )
        hardware_pass = (
            float(maximum_wheel[env_id].item())
            <= float(args.wheel_target_limit_radps)
        )
        rows.append(
            {
                "seed": int(args.seed),
                "env_id": env_id,
                "terrain_level": int(terrain_levels[env_id].item()),
                "failed": int(failed[env_id].item()),
                "max_progress_m": float(maximum_progress[env_id].item()),
                "max_tilt_rad": float(maximum_tilt[env_id].item()),
                "wheel_velocity_p99_radps": float(wheel_p99[env_id].item()),
                "max_wheel_velocity_radps": float(maximum_wheel[env_id].item()),
                "geometric_traversal_pass": int(geometric_pass),
                "hardware_wheel_limit_pass": int(hardware_pass),
                "traversal_pass": int(geometric_pass and hardware_pass),
            }
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        "MJLAB_B2W_TASKA_STAIRS "
        f"seed={args.seed} pass={sum(r['traversal_pass'] for r in rows)}/{len(rows)} "
        f"geometric={sum(r['geometric_traversal_pass'] for r in rows)}/{len(rows)} "
        f"failures={sum(r['failed'] for r in rows)} "
        f"progress_mean={sum(r['max_progress_m'] for r in rows)/len(rows):.4f} "
        f"tilt_max={max(r['max_tilt_rad'] for r in rows):.4f} "
        f"wheel_p99_max={max(r['wheel_velocity_p99_radps'] for r in rows):.4f} "
        f"wheel_max={max(r['max_wheel_velocity_radps'] for r in rows):.4f} "
        f"source_wheel_scale={args.wheel_action_scale:.3f} "
        f"target_limit={args.wheel_target_limit_radps:.3f} out={args.out_csv}",
        flush=True,
    )
finally:
    raw.close()
    app.close()
