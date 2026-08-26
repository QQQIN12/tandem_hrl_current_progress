"""Kit/AppLauncher smoke for the TANDEM navigation skill configuration."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--num_steps", type=int, default=20)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("TANDEM_NAV_CONFIG_SMOKE_MARKER app_ready", flush=True)

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.navigation_skill_env_cfg import (  # noqa: E402
    TANDEMNavigationSkillEnvCfg,
)

cfg = TANDEMNavigationSkillEnvCfg()
cfg.seed = 42
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
wheel_actuator = cfg.scene.robot.actuators["wheels"]
print(
    "TANDEM_NAV_CONFIG_SMOKE_MARKER cfg_ready "
    f"wheel_effort={wheel_actuator.effort_limit_sim} "
    f"wheel_velocity={wheel_actuator.velocity_limit_sim} "
    f"wheel_damping={wheel_actuator.damping} "
    f"num_envs={cfg.scene.num_envs}",
    flush=True,
)
env = ManagerBasedRLEnv(cfg)
print("TANDEM_NAV_CONFIG_SMOKE_MARKER env_construct_end", flush=True)
try:
    env.reset()
    actions = torch.zeros(
        env.num_envs,
        env.action_manager.total_action_dim,
        device=env.device,
    )
    termination_rows = 0
    nonfinite = 0
    for _ in range(int(args.num_steps)):
        _, _, terminated, truncated, _ = env.step(actions)
        termination_rows += int((terminated | truncated).sum().item())
        nonfinite += int(
            (~torch.isfinite(env.scene["robot"].data.root_pos_w)).sum().item()
        )
    print(
        "TANDEM_NAV_CONFIG_SMOKE "
        f"status=0 envs={env.num_envs} steps={args.num_steps} "
        f"action_dim={env.action_manager.total_action_dim} "
        f"termination_rows={termination_rows} nonfinite={nonfinite}",
        flush=True,
    )
    if termination_rows or nonfinite:
        raise AssertionError(
            f"navigation config smoke failed: terminations={termination_rows} "
            f"nonfinite={nonfinite}"
        )
finally:
    env.close()
    app.close()
