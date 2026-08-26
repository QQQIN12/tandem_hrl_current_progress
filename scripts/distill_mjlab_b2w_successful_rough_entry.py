"""Distill successful stochastic rough-entry rollouts into a deterministic actor.

This keeps the public 242-D observation and 16-D source action contract.  It
does not add a scripted state machine: the only deployment artifact is the
same learned MLP actor stored in an RSL-RL checkpoint.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabStairsDownAdaptEval-v0",
)
parser.add_argument(
    "--route_task", default="TANDEM-HRL-ATEC-TaskA-FullRoute-Eval-v0"
)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--command_vx", type=float, default=0.4)
parser.add_argument("--start_x_offset", type=float, default=29.0)
parser.add_argument("--teacher_std", type=float, default=0.5)
parser.add_argument("--policy_action_clip", type=float, default=5.0)
parser.add_argument("--success_progress", type=float, default=2.0)
parser.add_argument("--minimum_successes", type=int, default=8)
parser.add_argument("--top_trajectories", type=int, default=64)
parser.add_argument("--diagnostic_rough_noise_max", type=float, default=0.021)
parser.add_argument("--diagnostic_rough_noise_step", type=float, default=0.005)
parser.add_argument("--bc_epochs", type=int, default=20)
parser.add_argument("--bc_batch_size", type=int, default=4096)
parser.add_argument("--bc_learning_rate", type=float, default=5.0e-5)
parser.add_argument("--anchor_weight", type=float, default=1.0e-3)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL import mdp  # noqa: E402


SOURCE_TO_MANAGER = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14)


def make_actor() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(242, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 16),
    )


def actor_substate(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.removeprefix("actor."): value
        for key, value in state.items()
        if key.startswith("actor.")
    }


checkpoint = args.checkpoint.expanduser().resolve()
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
state = payload["model_state_dict"]
normalizer_mean = state["actor_obs_normalizer._mean"].clone()
normalizer_std = state["actor_obs_normalizer._std"].clone()

cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
route_cfg = load_cfg_from_registry(args.route_task, "env_cfg_entry_point")
cfg.scene.terrain = route_cfg.scene.terrain
cfg.scene.terrain.max_init_terrain_level = 0
rough_cfg = cfg.scene.terrain.terrain_generator.sub_terrains["random_rough"]
rough_cfg.noise_range = (0.0, float(args.diagnostic_rough_noise_max))
rough_cfg.noise_step = float(args.diagnostic_rough_noise_step)
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
cfg.episode_length_s = max(
    float(args.steps) * float(cfg.decimation) * float(cfg.sim.dt) + 1.0, 120.0
)
cfg.commands.locomotion.ranges.lin_vel_x = (
    float(args.command_vx),
    float(args.command_vx),
)
cfg.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
cfg.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
cfg.events.reset_root.params["pose_range"]["x"] = (
    float(args.start_x_offset),
    float(args.start_x_offset),
)
cfg.events.reset_root.params["pose_range"]["y"] = (0.0, 0.0)
cfg.events.reset_root.params["pose_range"]["yaw"] = (0.0, 0.0)
cfg.events.reset_root.params["velocity_range"] = {
    key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")
}
cfg.events.reset_joints.params["position_range"] = (1.0, 1.0)
cfg.events.reset_joints.params["velocity_range"] = (0.0, 0.0)
cfg.terminations.reached = None
cfg.tandem_mjlab_source_noise = False
cfg.actions.leg_pos.scale = {".*": 0.25}
cfg.actions.wheel_vel.scale = 20.0
cfg.actions.wheel_vel.clip = {".*": (-2.5, 2.5)}

raw = gym.make(args.task, cfg=cfg)
base = raw.unwrapped
robot = base.scene["robot"]
device = torch.device(base.device)
source_to_manager = torch.tensor(SOURCE_TO_MANAGER, device=device, dtype=torch.long)

actor = make_actor().to(device)
actor.load_state_dict(actor_substate(state), strict=True)
actor.eval()
mean = normalizer_mean.to(device)
std = normalizer_std.to(device)

steps = int(args.steps)
num_envs = int(args.num_envs)
observation_buffer = torch.empty(
    (steps, num_envs, 242), device=device, dtype=torch.float16
)
action_buffer = torch.empty(
    (steps, num_envs, 16), device=device, dtype=torch.float16
)
alive = torch.ones(num_envs, device=device, dtype=torch.bool)
max_progress = torch.zeros(num_envs, device=device)

try:
    raw.reset(seed=int(args.seed))
    start_x = robot.data.root_pos_w[:, 0].clone()
    for step in range(steps):
        with torch.inference_mode():
            observation = mdp.atec_mjlab_b2w_stairs_policy_state(base)
            normalized = (observation - mean) / (std + 1.0e-2)
            actor_mean = actor(normalized)
            sampled_action = (
                actor_mean
                + torch.randn_like(actor_mean) * float(args.teacher_std)
            ).clamp(
                -float(args.policy_action_clip), float(args.policy_action_clip)
            )
            observation_buffer[step].copy_(observation.to(torch.float16))
            action_buffer[step].copy_(sampled_action.to(torch.float16))
            _, _, terminated, truncated, _ = raw.step(
                sampled_action[:, source_to_manager]
            )
        progress = robot.data.root_pos_w[:, 0] - start_x
        max_progress = torch.maximum(max_progress, progress)
        alive &= ~(terminated.bool() | truncated.bool())
        if (step + 1) % 100 == 0:
            successes = (max_progress >= float(args.success_progress)) & alive
            print(
                "SUCCESS_DISTILL_COLLECTION "
                f"step={step + 1} successes={successes.sum().item()} "
                f"progress_mean={max_progress.mean().item():.4f} "
                f"progress_max={max_progress.max().item():.4f}",
                flush=True,
            )

    successful = (max_progress >= float(args.success_progress)) & alive
    success_ids = torch.nonzero(successful, as_tuple=False).squeeze(1)
    if success_ids.numel() < int(args.minimum_successes):
        raise RuntimeError(
            f"Only {success_ids.numel()} successful trajectories; "
            f"minimum is {args.minimum_successes}"
        )
    ranking = torch.argsort(max_progress[success_ids], descending=True)
    selected = success_ids[ranking[: int(args.top_trajectories)]]
    selected_progress = max_progress[selected]
    observations = observation_buffer[:, selected].reshape(-1, 242).float()
    actions = action_buffer[:, selected].reshape(-1, 16).float()
    print(
        "SUCCESS_DISTILL_DATASET "
        f"successes={success_ids.numel()} selected={selected.numel()} "
        f"samples={observations.shape[0]} "
        f"progress_min={selected_progress.min().item():.4f} "
        f"progress_mean={selected_progress.mean().item():.4f} "
        f"progress_max={selected_progress.max().item():.4f}",
        flush=True,
    )

    student = make_actor().to(device)
    student.load_state_dict(actor.state_dict(), strict=True)
    anchor = copy.deepcopy(actor).to(device).eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    student.train()
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=float(args.bc_learning_rate), weight_decay=1.0e-5
    )
    batch_size = int(args.bc_batch_size)
    for epoch in range(int(args.bc_epochs)):
        order = torch.randperm(observations.shape[0], device=device)
        total_loss = 0.0
        total_bc = 0.0
        batches = 0
        for start in range(0, observations.shape[0], batch_size):
            indices = order[start : start + batch_size]
            batch_obs = observations[indices]
            batch_target = actions[indices]
            normalized = (batch_obs - mean) / (std + 1.0e-2)
            prediction = student(normalized)
            with torch.no_grad():
                anchor_prediction = anchor(normalized)
            bc_loss = torch.mean((prediction - batch_target) ** 2)
            anchor_loss = torch.mean((prediction - anchor_prediction) ** 2)
            loss = bc_loss + float(args.anchor_weight) * anchor_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            total_bc += float(bc_loss.item())
            batches += 1
        print(
            "SUCCESS_DISTILL_EPOCH "
            f"epoch={epoch + 1} loss={total_loss / batches:.6f} "
            f"bc_loss={total_bc / batches:.6f}",
            flush=True,
        )

    output_payload = copy.deepcopy(payload)
    output_state = output_payload["model_state_dict"]
    for key, value in student.state_dict().items():
        output_state[f"actor.{key}"] = value.detach().cpu()
    output_payload["success_distillation"] = {
        "source_checkpoint": str(checkpoint),
        "seed": int(args.seed),
        "teacher_std": float(args.teacher_std),
        "success_progress": float(args.success_progress),
        "successful_trajectories": int(success_ids.numel()),
        "selected_trajectories": int(selected.numel()),
        "samples": int(observations.shape[0]),
        "bc_epochs": int(args.bc_epochs),
        "bc_learning_rate": float(args.bc_learning_rate),
        "anchor_weight": float(args.anchor_weight),
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_payload, output)
    print(f"SUCCESS_DISTILL_SAVED output={output}", flush=True)
finally:
    raw.close()
    app.close()
