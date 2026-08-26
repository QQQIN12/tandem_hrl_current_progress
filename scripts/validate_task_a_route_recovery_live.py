"""Live contract validation for route246 bilateral recovery acquisition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    default=(
        "TANDEM-HRL-ATEC-TaskA-LogicB2W-"
        "UnifiedForwardSurfaceRouteRecoverySkill-v0"
    ),
)
parser.add_argument("--out", type=Path, required=True)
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


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = 256
cfg.seed = 42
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

raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)

try:
    obs, _ = env.reset()
    base = env.unwrapped
    robot = base.scene["robot"]
    local_y = robot.data.root_pos_w[:, 1] - base.scene.env_origins[:, 1]
    quat = robot.data.root_quat_w
    yaw = torch.atan2(
        2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
        1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
    )
    with torch.inference_mode():
        actions = runner.alg.policy.act_inference(obs)

    reward_cfg = base.reward_manager.get_term_cfg("route_recovery_progress")
    reward_term = reward_cfg.func
    params = reward_cfg.params
    p_actual = reward_term._potential(
        base,
        lateral_scale=params["lateral_scale"],
        heading_scale=params["heading_scale"],
        cross_track_gain=params["cross_track_gain"],
        max_target_yaw=params["max_target_yaw"],
    )

    lateral_obs = obs["policy"][:, 243]
    sin_yaw_obs = obs["policy"][:, 244]
    cos_yaw_minus_one_obs = obs["policy"][:, 245]
    lateral_obs_error = float(
        (lateral_obs - (local_y / 0.50).clamp(-2.0, 2.0)).abs().max().item()
    )
    sin_yaw_error = float((sin_yaw_obs - torch.sin(yaw)).abs().max().item())
    cos_yaw_error = float(
        (cos_yaw_minus_one_obs - (torch.cos(yaw) - 1.0)).abs().max().item()
    )

    # Analytic reflection and recovery checks for the configured potential.
    gain = float(params["cross_track_gain"])
    max_target = float(params["max_target_yaw"])
    lat_scale = float(params["lateral_scale"])
    heading_scale = float(params["heading_scale"])

    def potential(y_value: torch.Tensor, yaw_value: torch.Tensor) -> torch.Tensor:
        target = (-gain * y_value).clamp(-max_target, max_target)
        heading = torch.atan2(
            torch.sin(yaw_value - target), torch.cos(yaw_value - target)
        )
        return torch.sqrt(
            (y_value / lat_scale).square()
            + (heading / heading_scale).square()
            + 1.0e-8
        )

    y_test = torch.tensor([0.60, 0.30, -0.60, -0.30], device=base.device)
    yaw_test = torch.tensor([0.20, -0.10, -0.20, 0.10], device=base.device)
    reflection_error = float(
        (potential(y_test, yaw_test) - potential(-y_test, -yaw_test))
        .abs()
        .max()
        .item()
    )
    y_far = torch.tensor([0.60, -0.60], device=base.device)
    yaw_aligned_far = (-gain * y_far).clamp(-max_target, max_target)
    y_near = torch.tensor([0.30, -0.30], device=base.device)
    yaw_aligned_near = (-gain * y_near).clamp(-max_target, max_target)
    recovery_margin = float(
        (potential(y_far, yaw_aligned_far) - potential(y_near, yaw_aligned_near))
        .min()
        .item()
    )
    wrong_heading = -yaw_aligned_far
    heading_alignment_margin = float(
        (potential(y_far, wrong_heading) - potential(y_far, yaw_aligned_far))
        .min()
        .item()
    )

    pose_range = cfg.events.logic_reset_base.params["pose_range"]
    velocity_range = cfg.events.logic_reset_base.params["velocity_range"]
    symmetry_cfg = getattr(runner_cfg.algorithm, "symmetry_cfg", None)
    passed = (
        tuple(obs["policy"].shape) == (256, 246)
        and tuple(obs["critic"].shape) == (256, 243)
        and tuple(actions.shape) == (256, 16)
        and tuple(pose_range["y"]) == (-0.60, 0.60)
        and tuple(pose_range["yaw"]) == (-0.25, 0.25)
        and tuple(velocity_range["y"]) == (-0.10, 0.10)
        and float(local_y.min().item()) < -0.45
        and float(local_y.max().item()) > 0.45
        and float(yaw.min().item()) < -0.18
        and float(yaw.max().item()) > 0.18
        and lateral_obs_error < 1.0e-5
        and sin_yaw_error < 1.0e-5
        and cos_yaw_error < 1.0e-5
        and tuple(p_actual.shape) == (256,)
        and bool(torch.isfinite(p_actual).all())
        and reflection_error < 1.0e-6
        and recovery_margin > 0.5
        and heading_alignment_margin > 0.5
        and symmetry_cfg is None
    )
    payload = {
        "schema": "tandem.task_a.route246_recovery_live_contract.v1",
        "task": args.task,
        "passed": passed,
        "policy_shape": list(obs["policy"].shape),
        "critic_shape": list(obs["critic"].shape),
        "action_shape": list(actions.shape),
        "reset_sample": {
            "local_y_min_m": float(local_y.min().item()),
            "local_y_max_m": float(local_y.max().item()),
            "yaw_min_rad": float(yaw.min().item()),
            "yaw_max_rad": float(yaw.max().item()),
        },
        "observation_errors": {
            "lateral": lateral_obs_error,
            "sin_yaw": sin_yaw_error,
            "cos_yaw_minus_one": cos_yaw_error,
        },
        "potential_checks": {
            "reflection_error": reflection_error,
            "recovery_margin": recovery_margin,
            "heading_alignment_margin": heading_alignment_margin,
            "actual_min": float(p_actual.min().item()),
            "actual_max": float(p_actual.max().item()),
        },
        "runner_symmetry_cfg": None if symmetry_cfg is None else str(symmetry_cfg),
        "terrain_label": False,
        "scripted_control": False,
        "interpretation_limit": (
            "Contract and reset-distribution validation only; no policy-quality claim."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print("TASK_A_ROUTE_RECOVERY_LIVE " + json.dumps(payload), flush=True)
    if not passed:
        raise RuntimeError("Task-A route recovery live contract failed")
finally:
    env.close()
    app.close()
