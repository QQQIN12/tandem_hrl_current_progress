"""Randomized zero-residual regression for the hybrid grasp Skill."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=560)
parser.add_argument("--seed", type=int, default=51)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
simulation_app = launcher.app

import torch
from isaaclab.envs import ManagerBasedRLEnv

from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (
    TANDEMGraspEventTracker,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.stationary_grasp_env_cfg import (
    TANDEMResidualStationaryGraspEnvCfg,
)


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


def main() -> None:
    cfg = TANDEMResidualStationaryGraspEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.scene.env_spacing = 4.0
    cfg.scene.replicate_physics = True
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.episode_length_s = 30.0
    print("TANDEM_RESIDUAL_GRASP_MARKER cfg_ready", flush=True)
    env = ManagerBasedRLEnv(cfg=cfg)
    print("TANDEM_RESIDUAL_GRASP_MARKER env_constructed", flush=True)
    env.reset()
    print("TANDEM_RESIDUAL_GRASP_MARKER reset_complete", flush=True)
    if env.action_manager.total_action_dim != 7:
        raise RuntimeError("Residual grasp action dimension is not seven")

    tracker = TANDEMGraspEventTracker(env)
    tracker.reset()
    robot = env.scene["robot"]
    first_secure = torch.full(
        (env.num_envs,), -1, device=env.device, dtype=torch.long
    )
    first_lift = torch.full_like(first_secure, -1)
    max_lift = torch.zeros(env.num_envs, device=env.device)
    max_tilt = torch.zeros_like(max_lift)
    max_wheel_target = 0.0
    actions = torch.zeros(env.num_envs, 7, device=env.device)
    for step in range(args.steps):
        env.step(actions)
        tracker.update()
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
        max_wheel_target = max(
            max_wheel_target,
            float(env.tandem_stationary_wheel_target.abs().max().item()),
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
        "test_kind": "hybrid_nominal_controller_zero_residual",
        "seed": args.seed,
        "num_envs": env.num_envs,
        "steps": args.steps,
        "action_dim": env.action_manager.total_action_dim,
        "policy_action_semantics": "bounded residual around nominal grasp",
        "residual_abs_max": 0.0,
        "base_policy_action_dim": 0,
        "wheel_target_abs_max": max_wheel_target,
        "first_secure_step": first_secure.cpu().tolist(),
        "first_lift_step": first_lift.cpu().tolist(),
        "final_reference_step": env.tandem_grasp_reference_step.cpu().tolist(),
        "retention_latched": (
            env.tandem_grasp_retention_latched.cpu().tolist()
        ),
        "secure_count": secure_count,
        "lift_count": lift_count,
        "retained_count": retained_count,
        "secure_rate": secure_count / env.num_envs,
        "lift_rate": lift_count / env.num_envs,
        "retained_rate": retained_count / env.num_envs,
        "secure_wilson95": _wilson95(secure_count, env.num_envs),
        "lift_wilson95": _wilson95(lift_count, env.num_envs),
        "retained_wilson95": _wilson95(retained_count, env.num_envs),
        "final_lift_m": final_lift.cpu().tolist(),
        "max_lift_m": max_lift.cpu().tolist(),
        "max_tilt_rad": max_tilt.cpu().tolist(),
        "physics_parameter_sweep": False,
        "counts_as_learned_policy_evaluation": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "TANDEM_RESIDUAL_GRASP_MARKER complete "
        f"secure={secure_count}/{env.num_envs} "
        f"lift={lift_count}/{env.num_envs} "
        f"retain={retained_count}/{env.num_envs}",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
