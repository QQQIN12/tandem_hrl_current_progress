"""Construct one ATEC-style TANDEM Skill and verify its action/observation contract."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    choices=("pure_leg", "wheel_teacher", "wheel_leg_warmup", "wheel_leg"),
    default="pure_leg",
)
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--num_steps", type=int, default=20)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("ATEC_SKILL_SMOKE_MARKER app_ready", flush=True)

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.atec_locomotion_skill_env_cfg import (  # noqa: E402
    TANDEMPureLegSkillEnvCfg,
    TANDEMWheelLegSkillEnvCfg,
    TANDEMWheelLegWarmupSkillEnvCfg,
    TANDEMWheelTeacherSkillEnvCfg,
)

CFG = {
    "pure_leg": (TANDEMPureLegSkillEnvCfg, 12, 45),
    "wheel_teacher": (TANDEMWheelTeacherSkillEnvCfg, 4, 53),
    "wheel_leg_warmup": (TANDEMWheelLegWarmupSkillEnvCfg, 16, 53),
    "wheel_leg": (TANDEMWheelLegSkillEnvCfg, 16, 53),
}
cfg_type, expected_action_dim, expected_policy_obs_dim = CFG[args.task]
cfg = cfg_type()
cfg.seed = 42
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
print(
    "ATEC_SKILL_SMOKE_MARKER cfg_ready "
    f"task={args.task} envs={cfg.scene.num_envs}",
    flush=True,
)

env = ManagerBasedRLEnv(cfg)
print("ATEC_SKILL_SMOKE_MARKER env_construct_end", flush=True)
try:
    observations, _ = env.reset()
    action_dim = env.action_manager.total_action_dim
    policy_obs_dim = observations["policy"].shape[1]
    critic_obs_dim = observations["critic"].shape[1]
    if action_dim != expected_action_dim:
        raise AssertionError(
            f"action_dim expected {expected_action_dim}, got {action_dim}"
        )
    if policy_obs_dim != expected_policy_obs_dim:
        raise AssertionError(
            f"policy_obs_dim expected {expected_policy_obs_dim}, got {policy_obs_dim}"
        )

    actions = torch.zeros(env.num_envs, action_dim, device=env.device)
    termination_rows = 0
    nonfinite = 0
    max_tilt = 0.0
    max_wheel_speed = 0.0
    wheel_ids, _ = env.scene["robot"].find_joints(
        [
            "FL_foot_wheel_joint", "FR_foot_wheel_joint",
            "RL_foot_wheel_joint", "RR_foot_wheel_joint",
        ],
        preserve_order=True,
    )
    for _ in range(int(args.num_steps)):
        _, _, terminated, truncated, _ = env.step(actions)
        robot = env.scene["robot"]
        termination_rows += int((terminated | truncated).sum().item())
        nonfinite += int((~torch.isfinite(robot.data.root_pos_w)).sum().item())
        tilt = torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1)
        max_tilt = max(max_tilt, float(tilt.max().item()))
        max_wheel_speed = max(
            max_wheel_speed,
            float(robot.data.joint_vel[:, wheel_ids].abs().max().item()),
        )

    print(
        "ATEC_SKILL_SMOKE status=0 "
        f"task={args.task} envs={env.num_envs} steps={args.num_steps} "
        f"action_dim={action_dim} policy_obs_dim={policy_obs_dim} "
        f"critic_obs_dim={critic_obs_dim} termination_rows={termination_rows} "
        f"nonfinite={nonfinite} max_tilt={max_tilt:.6f} "
        f"max_wheel_speed={max_wheel_speed:.6f}",
        flush=True,
    )
    if termination_rows or nonfinite:
        raise AssertionError(
            f"ATEC Skill smoke unsafe: terminations={termination_rows}, nonfinite={nonfinite}"
        )
finally:
    env.close()
    app.close()
