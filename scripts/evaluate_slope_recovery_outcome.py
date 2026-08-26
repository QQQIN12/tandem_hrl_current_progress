"""Evaluate a learned Recovery option until a sustained handoff-ready state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243RecoveryOutcomeEval-v0")
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--sustained_steps", type=int, default=20)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--terrain_seed", type=int, required=True)
p.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
app = AppLauncher(a).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import rsl_rl.runners.on_policy_runner as runner_module  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.anchored_ppo import TANDEMAnchoredPPO  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.temporal_residual_actor_critic import TANDEMTemporalResidualActorCritic  # noqa: E402

runner_module.TANDEMAnchoredPPO = TANDEMAnchoredPPO
runner_module.TANDEMTemporalResidualActorCritic = TANDEMTemporalResidualActorCritic

cfg = load_cfg_from_registry(a.task, "env_cfg_entry_point")
rcfg = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = a.num_envs
cfg.seed = a.seed
cfg.scene.terrain.terrain_generator.seed = a.terrain_seed
cfg.scene.terrain.max_init_terrain_level = 0
cfg.curriculum.terrain_levels = None
command = cfg.commands.locomotion
command.minimum_linear_speed = 0.40
command.minimum_yaw_speed = 0.0
command.stationary_fraction = 0.0
command.yaw_only_fraction = 0.0
command.straight_fraction = 1.0
command.ranges.lin_vel_x = (0.40, 0.40)
command.ranges.lin_vel_y = (0.0, 0.0)
command.ranges.ang_vel_z = (0.0, 0.0)
for name in (
    "logic_randomize_material", "logic_randomize_base_mass",
    "logic_randomize_other_mass", "logic_randomize_com",
    "logic_external_wrench", "logic_randomize_gains", "logic_push",
):
    setattr(cfg.events, name, None)

raw = gym.make(a.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=rcfg.clip_actions)
runner = OnPolicyRunner(env, rcfg.to_dict(), log_dir=None, device=rcfg.device)


def yaw_from_quat_wxyz(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


try:
    obs, _ = env.reset()
    policy = runner.alg.policy
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    policy.load_state_dict(state)
    inference = runner.get_inference_policy(device=env.unwrapped.device)
    robot = env.unwrapped.scene["robot"]
    origins = env.unwrapped.scene.env_origins
    wheel_ids, _ = robot.find_joints(
        ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
        preserve_order=True,
    )
    active = torch.ones(a.num_envs, dtype=torch.bool, device=env.unwrapped.device)
    recovered = torch.zeros_like(active)
    terminated = torch.zeros_like(active)
    consecutive = torch.zeros(a.num_envs, dtype=torch.long, device=env.unwrapped.device)
    recovery_step = torch.full((a.num_envs,), -1, dtype=torch.long, device=env.unwrapped.device)
    max_tilt = torch.zeros(a.num_envs, device=env.unwrapped.device)
    max_lateral = torch.zeros_like(max_tilt)
    max_yaw = torch.zeros_like(max_tilt)
    wheel = torch.full((a.num_envs, a.steps, 4), torch.nan, device=env.unwrapped.device)

    for step in range(a.steps):
        before = active.clone()
        with torch.inference_mode():
            action = inference(obs)
            obs, _, dones, _ = env.step(action)
            policy.reset(dones)
        tilt = torch.asin(
            torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1)
            .clamp(0.0, 1.0)
        )
        angular = torch.linalg.vector_norm(robot.data.root_ang_vel_b[:, :2], dim=1)
        lateral = (robot.data.root_pos_w[:, 1] - origins[:, 1]).abs()
        yaw = yaw_from_quat_wxyz(robot.data.root_quat_w).abs()
        forward = robot.data.root_lin_vel_b[:, 0]
        max_tilt[before] = torch.maximum(max_tilt[before], tilt[before])
        max_lateral[before] = torch.maximum(max_lateral[before], lateral[before])
        max_yaw[before] = torch.maximum(max_yaw[before], yaw[before])
        wheel[before, step] = robot.data.joint_vel[before][:, wheel_ids].abs()
        condition = (
            (tilt <= 0.15)
            & (angular <= 0.30)
            & (lateral <= 0.50)
            & (yaw <= 0.35)
            & (forward >= 0.08)
        )
        consecutive[before & condition] += 1
        consecutive[before & ~condition] = 0
        new_recovered = before & (consecutive >= a.sustained_steps)
        recovered[new_recovered] = True
        recovery_step[new_recovered] = step + 1
        new_terminated = before & dones.bool() & ~new_recovered
        terminated[new_terminated] = True
        active &= ~(new_recovered | new_terminated)

    wheel_flat = wheel.reshape(a.num_envs, -1)
    wheel_p99 = torch.nanquantile(wheel_flat, 0.99, dim=1)
    rows = []
    for env_id in range(a.num_envs):
        rows.append(
            {
                "env_id": env_id,
                "recovered": bool(recovered[env_id]),
                "recovery_step": int(recovery_step[env_id]),
                "terminated_before_recovery": bool(terminated[env_id]),
                "max_tilt_rad": float(max_tilt[env_id]),
                "max_abs_lateral_m": float(max_lateral[env_id]),
                "max_abs_yaw_rad": float(max_yaw[env_id]),
                "wheel_p99_radps": float(wheel_p99[env_id]),
            }
        )
    recovered_steps = [row["recovery_step"] for row in rows if row["recovered"]]
    report = {
        "schema": "tandem.task_a.slope_regular.recovery_outcome_eval.v1",
        "checkpoint": str(a.checkpoint),
        "task": a.task,
        "terrain_seed": a.terrain_seed,
        "seed": a.seed,
        "num_envs": a.num_envs,
        "steps": a.steps,
        "sustained_steps": a.sustained_steps,
        "condition": {
            "tilt_rad_max": 0.15,
            "root_roll_pitch_angular_speed_radps_max": 0.30,
            "route_lateral_abs_m_max": 0.50,
            "route_yaw_abs_rad_max": 0.35,
            "forward_body_speed_mps_min": 0.08,
        },
        "recovered": int(recovered.sum()),
        "terminated_before_recovery": int(terminated.sum()),
        "unrecovered": int((~recovered & ~terminated).sum()),
        "recovery_step_median": median(recovered_steps) if recovered_steps else None,
        "recovery_step_max": max(recovered_steps) if recovered_steps else None,
        "wheel_p99_max_radps": max(row["wheel_p99_radps"] for row in rows),
        "rows": rows,
        "accepted": (
            int(recovered.sum()) == a.num_envs
            and int(terminated.sum()) == 0
            and max(row["wheel_p99_radps"] for row in rows) <= 12.0
        ),
        "interpretation_limit": "Recovery outcome only. No transition, upper termination, route, or Task-A completion claim.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print("TASK_A_SLOPE_RECOVERY_OUTCOME " + json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)
finally:
    env.close()
    app.close()
