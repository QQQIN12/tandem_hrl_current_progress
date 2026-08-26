"""Measure when the temporal-impact signal first appears in the training env."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243TemporalImpactSkill-v0")
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--steps", type=int, default=500)
p.add_argument("--seed", type=int, default=42)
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
cfg.scene.num_envs = int(a.num_envs)
cfg.seed = int(a.seed)
raw = gym.make(a.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=rcfg.clip_actions)
runner = OnPolicyRunner(env, rcfg.to_dict(), log_dir=None, device=rcfg.device)
runner.load(str(a.checkpoint.resolve()), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base = env.unwrapped
robot = base.scene["robot"]
sensor = base.scene["contact_forces"]

try:
    obs, _ = env.reset()
    robot_body_ids, _ = robot.find_bodies(["FL_foot", "FR_foot"], preserve_order=True)
    sensor_body_ids, _ = sensor.find_bodies(["FL_foot", "FR_foot"], preserve_order=True)
    previous_vz = robot.data.body_lin_vel_w[:, robot_body_ids, 2].clone()
    initial_x = robot.data.root_pos_w[:, 0].clone()
    active = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    first_steps = {
        threshold: torch.full((base.num_envs,), -1, dtype=torch.long, device=base.device)
        for threshold in (0.0, 0.01, 0.10)
    }
    first_progress = {
        threshold: torch.full((base.num_envs,), torch.nan, device=base.device)
        for threshold in first_steps
    }
    episode_max = torch.zeros(base.num_envs, device=base.device)
    for step in range(int(a.steps)):
        before = active.clone()
        with torch.inference_mode():
            action = policy(obs)
            obs, _, dones, _ = env.step(action)
            policy_nn.reset(dones)
        force_history = getattr(sensor.data, "net_forces_w_history", None)
        if force_history is None:
            force_norm = torch.linalg.vector_norm(
                sensor.data.net_forces_w[:, sensor_body_ids], dim=-1
            )
        else:
            force_norm = torch.linalg.vector_norm(
                force_history[:, :, sensor_body_ids], dim=-1
            ).amax(dim=1)
        downward = ((-previous_vz - 0.20) / (0.45 - 0.20)).clamp(0.0, 1.0)
        force_excess = ((force_norm - 250.0) / (450.0 - 250.0)).clamp(0.0, 1.0)
        tilt = torch.asin(
            torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1).clamp(0.0, 1.0)
        )
        tilt_scale = ((tilt - 0.35) / (0.75 - 0.35)).clamp(0.0, 1.0)
        risk = (downward.square() * force_excess).amax(dim=1) * tilt_scale
        valid = before & ~dones.bool()
        episode_max[valid] = torch.maximum(episode_max[valid], risk[valid])
        progress = robot.data.root_pos_w[:, 0] - initial_x
        for threshold, values in first_steps.items():
            crossed = valid & (values < 0) & (risk > float(threshold))
            values[crossed] = step + 1
            first_progress[threshold][crossed] = progress[crossed]
        previous_vz.copy_(robot.data.body_lin_vel_w[:, robot_body_ids, 2])
        active &= ~dones.bool()
        if not bool(active.any().item()):
            break

    def summarize(threshold):
        values = first_steps[threshold]
        hit = values >= 0
        selected_steps = values[hit].float()
        selected_progress = first_progress[threshold][hit]
        return {
            "hit_count": int(hit.sum().item()),
            "initial_episode_count": int(base.num_envs),
            "first_step_min": int(selected_steps.min().item()) if bool(hit.any()) else None,
            "first_step_median": float(selected_steps.median().item()) if bool(hit.any()) else None,
            "first_step_p90": float(torch.quantile(selected_steps, 0.90).item()) if bool(hit.any()) else None,
            "first_time_s_median": float(selected_steps.median().item()) / 50.0 if bool(hit.any()) else None,
            "first_progress_median": float(selected_progress.median().item()) if bool(hit.any()) else None,
        }

    report = {
        "schema": "tandem.task_a.slope_regular.temporalimpact_training_exposure.v1",
        "task": a.task, "checkpoint": str(a.checkpoint),
        "seed": int(a.seed), "num_envs": int(base.num_envs), "steps": int(a.steps),
        "policy_hz": 50, "rollout_steps_per_iteration": int(rcfg.num_steps_per_env),
        "first_risk": {str(threshold): summarize(threshold) for threshold in first_steps},
        "active_without_done_at_end": int(active.sum().item()),
        "episode_max_risk_median": float(episode_max.median().item()),
        "episode_max_risk_max": float(episode_max.max().item()),
        "asset_or_physics_changed": False,
        "interpretation_limit": "Exposure timing under the current training distribution; no learning or behavior claim.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print("TEMPORALIMPACT_EXPOSURE " + json.dumps(report), flush=True)
finally:
    env.close()
    app.close()
