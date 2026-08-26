"""Closed-loop physical evaluation of a stationary-grasp BC student."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=560)
parser.add_argument("--seed", type=int, default=46)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
simulation_app = launcher.app

import torch
from torch import nn
from isaaclab.envs import ManagerBasedRLEnv

from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (
    TANDEMGraspEventTracker,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.stationary_grasp_env_cfg import (
    TANDEMStationaryGraspEnvCfg,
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


def _actor(checkpoint: dict, device: str) -> nn.Module:
    actor = nn.Sequential(
        nn.Linear(int(checkpoint["observation_dim"]), 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, int(checkpoint["action_dim"])),
    ).to(device)
    actor.load_state_dict(checkpoint["actor"], strict=True)
    actor.eval()
    return actor


def main() -> None:
    cfg = TANDEMStationaryGraspEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.scene.env_spacing = 4.0
    cfg.scene.replicate_physics = True
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.episode_length_s = max(30.0, args.steps * cfg.sim.dt * cfg.decimation + 1.0)
    print("TANDEM_GRASP_STUDENT_MARKER cfg_ready", flush=True)
    env = ManagerBasedRLEnv(cfg=cfg)
    print("TANDEM_GRASP_STUDENT_MARKER env_constructed", flush=True)
    observation, _ = env.reset()
    print("TANDEM_GRASP_STUDENT_MARKER reset_complete", flush=True)

    checkpoint = torch.load(
        args.checkpoint, map_location=env.device, weights_only=False
    )
    actor = _actor(checkpoint, env.device)
    mean = checkpoint["observation_mean"].to(env.device)
    std = checkpoint["observation_std"].to(env.device)
    append_phase = bool(checkpoint.get("append_reference_phase", False))
    phase_denominator = float(checkpoint.get("phase_denominator", 260.0))
    expected_observation_dim = observation["policy"].shape[1] + int(
        append_phase
    )
    if expected_observation_dim != int(checkpoint["observation_dim"]):
        raise RuntimeError("Student observation contract mismatch")
    if env.action_manager.total_action_dim != int(checkpoint["action_dim"]):
        raise RuntimeError("Student action contract mismatch")

    robot = env.scene["robot"]
    wheel_ids, _ = robot.find_joints(
        [
            "FL_foot_wheel_joint",
            "FR_foot_wheel_joint",
            "RL_foot_wheel_joint",
            "RR_foot_wheel_joint",
        ],
        preserve_order=True,
    )
    wheel_ids = torch.as_tensor(
        wheel_ids, device=env.device, dtype=torch.long
    )
    tracker = TANDEMGraspEventTracker(env)
    tracker.reset()
    first_secure = torch.full(
        (env.num_envs,), -1, device=env.device, dtype=torch.long
    )
    first_lift = torch.full_like(first_secure, -1)
    max_lift = torch.zeros(env.num_envs, device=env.device)
    max_tilt = torch.zeros_like(max_lift)
    start_position = robot.data.root_pos_w.clone()
    wheel_speed_samples: list[torch.Tensor] = []
    max_wheel_target = 0.0
    terminated_count = 0
    truncated_count = 0
    action_abs_max = 0.0
    reference_step = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.long
    )
    retention_latched = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.bool
    )

    for step in range(args.steps):
        with torch.inference_mode():
            policy_input = observation["policy"]
            if append_phase:
                phase = (
                    reference_step.float() / phase_denominator
                ).clamp(0.0, 1.0)
                policy_input = torch.cat(
                    (policy_input, phase.unsqueeze(1)), dim=1
                )
            normalized = (policy_input - mean) / std
            action = actor(normalized).clamp(-1.0, 1.0)
        action_abs_max = max(
            action_abs_max, float(action.abs().max().item())
        )
        observation, _, terminated, truncated, _ = env.step(action)
        terminated_count += int(terminated.sum().item())
        truncated_count += int(truncated.sum().item())
        tracker.update()
        retention_latched |= tracker.secure_grasp
        if append_phase:
            can_advance = (reference_step < 124) | retention_latched
            reference_step[:] = torch.where(
                can_advance,
                (reference_step + 1).clamp_max(
                    int(round(phase_denominator))
                ),
                reference_step,
            )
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
        wheel_speed_samples.append(
            robot.data.joint_vel[:, wheel_ids].abs().detach().clone()
        )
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
    wheel_speed = torch.stack(wheel_speed_samples, dim=1)
    base_drift = torch.linalg.vector_norm(
        robot.data.root_pos_w[:, :2] - start_position[:, :2], dim=1
    )
    summary = {
        "status": "complete",
        "test_kind": "closed_loop_bc_student_physical_evaluation",
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "num_envs": env.num_envs,
        "steps": args.steps,
        "action_dim": env.action_manager.total_action_dim,
        "action_abs_max": action_abs_max,
        "append_reference_phase": append_phase,
        "phase_denominator": phase_denominator,
        "final_reference_step": reference_step.cpu().tolist(),
        "base_policy_action_dim": 0,
        "wheel_target_abs_max": max_wheel_target,
        "actual_wheel_speed_abs_max_radps": float(wheel_speed.max().item()),
        "actual_wheel_speed_p99_radps": float(
            torch.quantile(wheel_speed.flatten(), 0.99).item()
        ),
        "final_base_xy_drift_m": base_drift.cpu().tolist(),
        "max_base_xy_drift_m": float(base_drift.max().item()),
        "max_tilt_rad": max_tilt.cpu().tolist(),
        "first_secure_step": first_secure.cpu().tolist(),
        "first_lift_step": first_lift.cpu().tolist(),
        "secure_memory": tracker.secure_memory.cpu().tolist(),
        "lift_memory": tracker.lift_memory.cpu().tolist(),
        "final_secure": tracker.secure_grasp.cpu().tolist(),
        "final_lift_m": final_lift.cpu().tolist(),
        "max_lift_m": max_lift.cpu().tolist(),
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
        "terminated_count": terminated_count,
        "truncated_count": truncated_count,
        "physics_parameter_sweep": False,
        "counts_as_closed_loop_policy_evaluation": True,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "TANDEM_GRASP_STUDENT_MARKER complete "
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
