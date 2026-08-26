"""Read-only source-policy probe on the registered broad attitude reset distribution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243AttitudeRecoveryEval-v0")
p.add_argument("--source", type=Path, required=True)
p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--steps", type=int, default=64)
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
cfg.scene.num_envs = a.num_envs
cfg.seed = a.seed
for name in (
    "logic_randomize_material", "logic_randomize_base_mass",
    "logic_randomize_other_mass", "logic_randomize_com",
    "logic_external_wrench", "logic_randomize_gains", "logic_push",
):
    setattr(cfg.events, name, None)
raw = gym.make(a.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=rcfg.clip_actions)
runner = OnPolicyRunner(env, rcfg.to_dict(), log_dir=None, device=rcfg.device)

try:
    obs, _ = env.reset()
    policy = runner.alg.policy
    state = torch.load(a.source, map_location="cpu", weights_only=False)["model_state_dict"]
    policy.load_state_dict(state)
    inference = runner.get_inference_policy(device=env.unwrapped.device)
    robot = env.unwrapped.scene["robot"]
    wheel_ids, _ = robot.find_joints(
        ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
        preserve_order=True,
    )

    def tilt_angle():
        return torch.asin(
            torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1)
            .clamp(0.0, 1.0)
        )

    initial_tilt = tilt_angle().clone()
    initial_ang = robot.data.root_ang_vel_b.clone()
    active = torch.ones(a.num_envs, dtype=torch.bool, device=env.unwrapped.device)
    first_done = torch.full((a.num_envs,), a.steps, dtype=torch.long, device=env.unwrapped.device)
    max_tilt = initial_tilt.clone()
    last_tilt = initial_tilt.clone()
    wheel = torch.full((a.num_envs, a.steps, 4), torch.nan, device=env.unwrapped.device)
    for step in range(a.steps):
        before = active.clone()
        with torch.inference_mode():
            action = inference(obs)
            obs, _, dones, _ = env.step(action)
            policy.reset(dones)
        current_tilt = tilt_angle()
        max_tilt[before] = torch.maximum(max_tilt[before], current_tilt[before])
        last_tilt[before] = current_tilt[before]
        wheel[before, step] = robot.data.joint_vel[before][:, wheel_ids].abs()
        newly_done = before & dones.bool()
        first_done[newly_done] = step + 1
        active &= ~dones.bool()

    wheel_flat = wheel.reshape(a.num_envs, -1)
    wheel_p99 = torch.nanquantile(wheel_flat, 0.99, dim=1)
    report = {
        "schema": "tandem.task_a.slope_regular.attitude_recovery_source_probe.v1",
        "task": a.task,
        "source_checkpoint": str(a.source),
        "num_envs": a.num_envs,
        "steps": a.steps,
        "seed": a.seed,
        "initial_tilt_rad": {
            "min": float(initial_tilt.min()),
            "median": float(initial_tilt.median()),
            "max": float(initial_tilt.max()),
        },
        "initial_root_ang_vel_b_radps": {
            "roll_min": float(initial_ang[:, 0].min()),
            "roll_max": float(initial_ang[:, 0].max()),
            "pitch_min": float(initial_ang[:, 1].min()),
            "pitch_max": float(initial_ang[:, 1].max()),
            "yaw_min": float(initial_ang[:, 2].min()),
            "yaw_max": float(initial_ang[:, 2].max()),
        },
        "survived_all_steps": int(active.sum()),
        "terminated": int((~active).sum()),
        "terminated_first_step": int((first_done == 1).sum()),
        "max_tilt_over_0p60": int((max_tilt > 0.60).sum()),
        "final_tilt_lower_than_initial": int((last_tilt < initial_tilt).sum()),
        "final_tilt_rad": {
            "median": float(last_tilt.median()),
            "max": float(last_tilt.max()),
        },
        "wheel_p99_max_radps": float(wheel_p99.max()),
        "interpretation_limit": "Source baseline and reset/runtime safety only; no trained recovery or Skill acceptance claim.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print("TASK_A_ATTITUDE_RECOVERY_SOURCE_PROBE " + json.dumps(report), flush=True)
finally:
    env.close()
    app.close()
