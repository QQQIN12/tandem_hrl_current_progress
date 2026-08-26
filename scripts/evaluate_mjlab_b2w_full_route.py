"""Screen a public or adapted mjlab B2-W actor on the continuous Task-A route.

This is a lower-policy diagnostic.  It keeps the direct 16-D locomotion action
contract and swaps only the isolated stair terrain for the existing Task-A
continuous-route terrain.  It does not exercise or replace the learned HRL
selector.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-MJLabStairsDownAdaptEval-v0",
)
parser.add_argument(
    "--route_task",
    # Only the route terrain is copied.  The non-official registration avoids
    # importing the accepted Skill manifest into this independent lower-policy
    # diagnostic; the active robot remains the direct B2-W source adapter.
    default="TANDEM-HRL-ATEC-TaskA-FullRoute-Eval-v0",
)
parser.add_argument(
    "--checkpoint",
    type=Path,
    nargs="+",
    required=True,
    help="One or more same-contract checkpoints evaluated in one simulator launch.",
)
parser.add_argument(
    "--checkpoint_contract",
    choices=("public_source", "adapted_source", "adapted_manager"),
    required=True,
    help=(
        "Public and RSL-RL adapted checkpoints normally emit the source "
        "FL/FR/RL/RR action order.  adapted_manager is retained only for "
        "checkpoints explicitly trained without the source-order wrapper."
    ),
)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--command_vx", type=float, default=0.4)
parser.add_argument("--start_x_offset", type=float, default=0.0)
parser.add_argument("--report_interval", type=int, default=1000)
parser.add_argument("--wheel_target_limit_radps", type=float, default=50.0)
parser.add_argument("--policy_action_clip", type=float, default=5.0)
parser.add_argument("--stall_assist_checkpoint", type=Path, default=None)
parser.add_argument(
    "--stall_assist_contract",
    choices=("public_source", "adapted_source"),
    default="public_source",
)
parser.add_argument("--stall_assist_speed_threshold", type=float, default=0.04)
parser.add_argument("--stall_assist_reset_speed", type=float, default=0.10)
parser.add_argument("--stall_assist_velocity_ema_alpha", type=float, default=0.05)
parser.add_argument("--stall_assist_grace_steps", type=int, default=30)
parser.add_argument("--stall_assist_ramp_steps", type=int, default=80)
parser.add_argument("--stall_assist_max_leg_blend", type=float, default=0.45)
parser.add_argument("--diagnostic_rough_noise_max", type=float, default=None)
parser.add_argument("--diagnostic_rough_noise_step", type=float, default=0.01)
parser.add_argument(
    "--diagnostic_arm_carry_profile",
    action="store_true",
    help="Use the official demo Piper reference posture for an A/B diagnostic.",
)
parser.add_argument(
    "--diagnostic_trace_interval",
    type=int,
    default=0,
    help="Print compact base/height-profile diagnostics every N steps; 0 disables.",
)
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


class FrozenActor(nn.Module):
    def __init__(self, checkpoint: Path, contract: str, device: str):
        super().__init__()
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if contract == "public_source":
            state = payload["actor_state_dict"]
            mean = state["obs_normalizer._mean"]
            std = state["obs_normalizer._std"]
            prefix = "mlp."
        else:
            state = payload["model_state_dict"]
            mean = state["actor_obs_normalizer._mean"]
            std = state["actor_obs_normalizer._std"]
            prefix = "actor."
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())
        self.mlp = nn.Sequential(
            nn.Linear(242, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 16),
        )
        self.mlp.load_state_dict(
            {
                key.removeprefix(prefix): value
                for key, value in state.items()
                if key.startswith(prefix)
            },
            strict=True,
        )
        self.to(device).eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.mlp((observation - self.mean) / (self.std + 1.0e-2))


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
route_cfg = load_cfg_from_registry(args.route_task, "env_cfg_entry_point")
# Preserve the source-matched B2-W actor/action/observation contract, but place
# it on the exact continuous route already used by the HRL evaluation.
cfg.scene.terrain = route_cfg.scene.terrain
if args.diagnostic_rough_noise_max is not None:
    rough_cfg = cfg.scene.terrain.terrain_generator.sub_terrains["random_rough"]
    rough_cfg.noise_range = (0.0, float(args.diagnostic_rough_noise_max))
    rough_cfg.noise_step = float(args.diagnostic_rough_noise_step)
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
cfg.episode_length_s = max(float(args.steps) * float(cfg.decimation) * float(cfg.sim.dt) + 1.0, 120.0)
cfg.commands.locomotion.ranges.lin_vel_x = (float(args.command_vx), float(args.command_vx))
cfg.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
cfg.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
cfg.events.reset_root.params["pose_range"]["x"] = (
    float(args.start_x_offset), float(args.start_x_offset)
)
cfg.events.reset_root.params["pose_range"]["y"] = (0.0, 0.0)
cfg.events.reset_root.params["pose_range"]["yaw"] = (0.0, 0.0)
cfg.events.reset_joints.params["position_range"] = (1.0, 1.0)
if args.diagnostic_arm_carry_profile:
    cfg.scene.robot.init_state.joint_pos.update(
        {
            "arm_joint1": 0.0,
            "arm_joint2": 1.2,
            "arm_joint3": -1.5,
            "arm_joint4": 0.0,
            "arm_joint5": 1.2,
            "arm_joint6": 0.0,
            "arm_joint7": 0.035,
            "arm_joint8": -0.035,
        }
    )
cfg.terminations.reached = None
cfg.tandem_mjlab_source_noise = False
cfg.actions.leg_pos.scale = {".*": 0.25}
cfg.actions.wheel_vel.scale = 20.0
policy_wheel_limit = float(args.wheel_target_limit_radps) / 20.0
cfg.actions.wheel_vel.clip = {".*": (-policy_wheel_limit, policy_wheel_limit)}

raw = gym.make(args.task, cfg=cfg)
base = raw.unwrapped
robot = base.scene["robot"]
source_to_manager = torch.tensor(
    SOURCE_TO_MANAGER, device=base.device, dtype=torch.long
)
wheel_ids, wheel_names = robot.find_joints(
    ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"],
    preserve_order=True,
)
if len(wheel_ids) != 4:
    raise RuntimeError(f"Could not resolve four B2-W wheel joints: {wheel_names}")
wheel_body_ids, wheel_body_names = robot.find_bodies(
    ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
)
if len(wheel_body_ids) != 4:
    raise RuntimeError(f"Could not resolve four B2-W wheel bodies: {wheel_body_names}")

try:
    for checkpoint in args.checkpoint:
        actor = FrozenActor(
            checkpoint.resolve(), args.checkpoint_contract, str(base.device)
        )
        assist_actor = (
            FrozenActor(
                args.stall_assist_checkpoint.resolve(),
                args.stall_assist_contract,
                str(base.device),
            )
            if args.stall_assist_checkpoint is not None
            else None
        )
        raw.reset(seed=int(args.seed))
        start_x = robot.data.root_pos_w[:, 0].clone()
        max_progress = torch.zeros(base.num_envs, device=base.device)
        maximum_tilt = torch.zeros_like(max_progress)
        wheel_samples = []
        source_wheel_action_samples = []
        source_leg_action_samples = []
        raw_action_maximum = torch.zeros(base.num_envs, device=base.device)
        stall_steps = torch.zeros(
            base.num_envs, device=base.device, dtype=torch.long
        )
        maximum_assist_blend = torch.zeros(base.num_envs, device=base.device)
        forward_velocity_ema = torch.zeros(base.num_envs, device=base.device)
        forward_velocity_samples = []
        done_reason = "step_limit"
        steps_run = 0
        for step in range(int(args.steps)):
            with torch.inference_mode():
                observation = mdp.atec_mjlab_b2w_stairs_policy_state(base)
                raw_actor_action = actor(observation)
                raw_action_maximum = torch.maximum(
                    raw_action_maximum, raw_actor_action.abs().amax(dim=1)
                )
                actor_action = raw_actor_action.clamp(
                    -float(args.policy_action_clip), float(args.policy_action_clip)
                )
                if (
                    int(args.diagnostic_trace_interval) > 0
                    and step % int(args.diagnostic_trace_interval) == 0
                ):
                    height_profile = (
                        observation[:, 55:242].reshape(base.num_envs, 17, 11)
                        / 0.2
                    ).median(dim=2).values
                    print(
                        "MJLAB_TASK_A_TRACE "
                        f"checkpoint={checkpoint.name} step={step} "
                        f"progress={(robot.data.root_pos_w[:, 0] - start_x).mean().item():.4f} "
                        f"base_z={robot.data.root_pos_w[:, 2].mean().item():.4f} "
                        f"wheel_center_z_mean={robot.data.body_pos_w[:, wheel_body_ids, 2].mean().item():.4f} "
                        f"vx={robot.data.root_lin_vel_b[:, 0].mean().item():.4f} "
                        f"height_min={height_profile.min().item():.4f} "
                        f"height_max={height_profile.max().item():.4f} "
                        f"height_profile={height_profile[0].tolist()}",
                        flush=True,
                    )
                if assist_actor is not None:
                    # Task A commands positive world/heading progress.  A
                    # backward rocking velocity is still a stall and must not
                    # reset the assist counter merely because abs(vx) is large.
                    speed = robot.data.root_lin_vel_b[:, 0]
                    alpha = float(args.stall_assist_velocity_ema_alpha)
                    forward_velocity_ema = (
                        (1.0 - alpha) * forward_velocity_ema + alpha * speed
                    )
                    stalled = forward_velocity_ema < float(
                        args.stall_assist_speed_threshold
                    )
                    recovered = forward_velocity_ema > float(
                        args.stall_assist_reset_speed
                    )
                    stall_steps = torch.where(
                        stalled,
                        stall_steps + 1,
                        torch.where(recovered, torch.zeros_like(stall_steps), stall_steps),
                    )
                    ramp_steps = max(int(args.stall_assist_ramp_steps), 1)
                    assist_blend = (
                        (
                            stall_steps.float()
                            - float(args.stall_assist_grace_steps)
                        )
                        / float(ramp_steps)
                    ).clamp(0.0, 1.0) * float(args.stall_assist_max_leg_blend)
                    maximum_assist_blend = torch.maximum(
                        maximum_assist_blend, assist_blend
                    )
                    assist_action = assist_actor(observation).clamp(
                        -float(args.policy_action_clip),
                        float(args.policy_action_clip),
                    )
                    actor_action[:, :12] = torch.lerp(
                        actor_action[:, :12],
                        assist_action[:, :12],
                        assist_blend.unsqueeze(1),
                    )
                source_leg_action_samples.append(
                    actor_action[:, :12].detach().clone()
                )
                source_wheel_action_samples.append(
                    actor_action[:, 12:16].detach().clone()
                )
                action = (
                    actor_action[:, source_to_manager]
                    if args.checkpoint_contract in ("public_source", "adapted_source")
                    else actor_action
                )
                _, _, terminated, truncated, _ = raw.step(action)
            steps_run = step + 1
            progress = robot.data.root_pos_w[:, 0] - start_x
            max_progress = torch.maximum(max_progress, progress)
            tilt = torch.asin(
                torch.linalg.vector_norm(
                    robot.data.projected_gravity_b[:, :2], dim=1
                ).clamp(0.0, 1.0)
            )
            maximum_tilt = torch.maximum(maximum_tilt, tilt)
            wheel_samples.append(
                robot.data.joint_vel[:, wheel_ids].abs().detach().clone()
            )
            forward_velocity_samples.append(
                robot.data.root_lin_vel_b[:, 0].detach().clone()
            )
            if steps_run % int(args.report_interval) == 0:
                print(
                    "MJLAB_TASK_A_ROUTE_PROGRESS "
                    f"checkpoint={checkpoint.name} step={steps_run} "
                    f"progress_mean={max_progress.mean().item():.3f} "
                    f"progress_min={max_progress.min().item():.3f}",
                    flush=True,
                )
            done = terminated.bool() | truncated.bool()
            if bool(done.any().item()):
                reasons = []
                for name in ("bad_contact", "tilt", "low_height", "time_out"):
                    try:
                        active = base.termination_manager.get_term(name)
                    except KeyError:
                        continue
                    if bool(active.any().item()):
                        reasons.append(name)
                done_reason = "+".join(reasons) if reasons else "unknown"
                break

        wheels = torch.stack(wheel_samples, dim=1).reshape(base.num_envs, -1)
        source_wheel_actions = torch.stack(source_wheel_action_samples, dim=1)
        source_leg_actions = torch.stack(source_leg_action_samples, dim=1)
        forward_velocities = torch.stack(forward_velocity_samples, dim=1)
        tail_width = min(100, steps_run)
        tail_wheel_action = source_wheel_actions[:, -tail_width:, :]
        tail_leg_action = source_leg_actions[:, -tail_width:, :]
        tail_forward_velocity = forward_velocities[:, -tail_width:]
        print(
            "MJLAB_TASK_A_FULL_ROUTE "
            f"checkpoint={checkpoint.name} contract={args.checkpoint_contract} "
            f"seed={args.seed} steps={steps_run} reason={done_reason} "
            f"progress_mean={max_progress.mean().item():.4f} "
            f"progress_min={max_progress.min().item():.4f} "
            f"tilt_max={maximum_tilt.max().item():.4f} "
            f"wheel_p95={torch.quantile(wheels, 0.95).item():.4f} "
            f"wheel_p99={torch.quantile(wheels, 0.99).item():.4f} "
            f"wheel_max={wheels.max().item():.4f} "
            f"raw_action_max={raw_action_maximum.max().item():.4f} "
            f"assist_blend_max={maximum_assist_blend.max().item():.4f} "
            f"tail_source_leg_action_mean={tail_leg_action.mean(dim=(0, 1)).tolist()} "
            f"tail_source_wheel_action_mean={tail_wheel_action.mean().item():.4f} "
            f"tail_source_wheel_action_abs_mean={tail_wheel_action.abs().mean().item():.4f} "
            f"tail_forward_velocity_mean={tail_forward_velocity.mean().item():.4f}",
            flush=True,
        )
finally:
    raw.close()
    app.close()
