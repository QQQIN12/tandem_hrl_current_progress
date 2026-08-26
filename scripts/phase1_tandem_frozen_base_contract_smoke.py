"""Smoke-test the TANDEM-HRL upper action against the frozen BASE_V2 adapter."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--num_steps", type=int, default=60)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("TANDEM_FROZEN_BASE_CONTRACT_SMOKE_MARKER app_ready", flush=True)

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.locomotion_skill_env_cfg import (  # noqa: E402
    TANDEMLocomotionSkillEnvCfg,
)


cfg = TANDEMLocomotionSkillEnvCfg()
cfg.seed = 42
print("TANDEM_FROZEN_BASE_CONTRACT_SMOKE_MARKER cfg_ready", flush=True)
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
print("TANDEM_FROZEN_BASE_CONTRACT_SMOKE_MARKER env_construct_begin", flush=True)
env = ManagerBasedRLEnv(cfg)
print("TANDEM_FROZEN_BASE_CONTRACT_SMOKE_MARKER env_construct_end", flush=True)

try:
    print("TANDEM_FROZEN_BASE_CONTRACT_SMOKE_MARKER reset_begin", flush=True)
    env.reset()
    print("TANDEM_FROZEN_BASE_CONTRACT_SMOKE_MARKER reset_end", flush=True)
    actions = torch.zeros(
        env.num_envs,
        env.action_manager.total_action_dim,
        device=env.device,
    )
    max_clip = 0.0
    max_target = 0.0
    max_requested_vx = 0.0
    max_requested_wz = 0.0
    max_command_vx = 0.0
    max_command_wz = 0.0
    ignored_min = 1.0
    nonfinite = 0
    failure_rows = 0
    max_clip_env = torch.zeros(env.num_envs, device=env.device)
    max_target_env = torch.zeros(env.num_envs, device=env.device)
    max_command_vx_env = torch.zeros(env.num_envs, device=env.device)
    max_command_wz_env = torch.zeros(env.num_envs, device=env.device)
    termination_env = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.long
    )

    # Probe the bypass at a fixed simulator state.  Changing only the four
    # legacy wheel-policy channels must not change the frozen-base target.
    zero_probe = torch.zeros_like(actions)
    env.action_manager.process_action(zero_probe)
    zero_probe_target_pre_slew = (
        env.tandem_base_wheel_target_pre_slew.detach().clone()
    )
    wheel_probe = torch.zeros_like(actions)
    wheel_probe[:, 12:16] = torch.tensor(
        [100.0, -100.0, 100.0, -100.0], device=env.device
    )
    env.action_manager.process_action(wheel_probe)
    wheel_probe_target_pre_slew = (
        env.tandem_base_wheel_target_pre_slew.detach().clone()
    )
    wheel_invariance_error = float(
        (wheel_probe_target_pre_slew - zero_probe_target_pre_slew)
        .abs()
        .max()
        .item()
    )

    print("TANDEM_FROZEN_BASE_CONTRACT_SMOKE_MARKER step_begin", flush=True)
    for _ in range(int(args.num_steps)):
        _, _, terminated, truncated, _ = env.step(actions)
        requested = env.tandem_base_command_requested
        clipped = env.tandem_base_command_clipped
        target = env.tandem_base_wheel_target
        max_clip = max(max_clip, float(env.tandem_base_command_clip_magnitude.max().item()))
        max_target = max(max_target, float(target.abs().max().item()))
        max_requested_vx = max(max_requested_vx, float(requested[:, 0].abs().max().item()))
        max_requested_wz = max(max_requested_wz, float(requested[:, 1].abs().max().item()))
        max_command_vx = max(max_command_vx, float(clipped[:, 0].abs().max().item()))
        max_command_wz = max(max_command_wz, float(clipped[:, 1].abs().max().item()))
        ignored_min = min(ignored_min, float(env.tandem_wheel_policy_ignored.min().item()))
        nonfinite += int((~torch.isfinite(target)).sum().item())
        ended = terminated | truncated
        failure_rows += int(ended.sum().item())
        max_clip_env = torch.maximum(
            max_clip_env, env.tandem_base_command_clip_magnitude
        )
        max_target_env = torch.maximum(max_target_env, target.abs().amax(dim=1))
        max_command_vx_env = torch.maximum(
            max_command_vx_env, clipped[:, 0].abs()
        )
        max_command_wz_env = torch.maximum(
            max_command_wz_env, clipped[:, 1].abs()
        )
        termination_env += ended.to(dtype=torch.long)

    print("TANDEM_FROZEN_BASE_CONTRACT_SMOKE_MARKER step_end", flush=True)
    print(
        "TANDEM_FROZEN_BASE_CONTRACT_SMOKE_MARKER validation_values "
        f"ignored_min={ignored_min:.6f} max_target={max_target:.6f} "
        f"max_command_vx={max_command_vx:.6f} max_command_wz={max_command_wz:.6f} "
        f"nonfinite={nonfinite} wheel_invariance_error={wheel_invariance_error:.9f}",
        flush=True,
    )
    for env_id in range(env.num_envs):
        print(
            "TANDEM_FROZEN_BASE_CONTRACT_SMOKE_ENV "
            f"env={env_id} max_clip={max_clip_env[env_id].item():.6f} "
            f"max_command_vx={max_command_vx_env[env_id].item():.6f} "
            f"max_command_wz={max_command_wz_env[env_id].item():.6f} "
            f"max_wheel_target={max_target_env[env_id].item():.6f} "
            f"termination_rows={termination_env[env_id].item()}",
            flush=True,
        )
    if ignored_min < 1.0:
        raise AssertionError("upper wheel policy was not fully bypassed")
    if max_target > 3.0 + 1.0e-5:
        raise AssertionError(f"frozen BASE_V2 target exceeded 3 rad/s: {max_target}")
    if max_command_vx > 0.25 + 1.0e-5 or max_command_wz > 0.10 + 1.0e-5:
        raise AssertionError("command envelope was not clipped")
    if nonfinite:
        raise AssertionError(f"non-finite adapter target count={nonfinite}")
    if wheel_invariance_error > 1.0e-6:
        raise AssertionError(
            f"upper wheel channels changed frozen target: {wheel_invariance_error}"
        )

    print(
        "TANDEM_FROZEN_BASE_CONTRACT_SMOKE "
        f"status=0 envs={env.num_envs} steps={args.num_steps} "
        f"requested_abs_vx={max_requested_vx:.6f} "
        f"requested_abs_wz={max_requested_wz:.6f} "
        f"clipped_abs_vx={max_command_vx:.6f} "
        f"clipped_abs_wz={max_command_wz:.6f} "
        f"max_clip={max_clip:.6f} max_wheel_target={max_target:.6f} "
        f"wheel_invariance_error={wheel_invariance_error:.9f} "
        f"policy_wheel_ignored_min={ignored_min:.1f} "
        f"nonfinite={nonfinite} termination_rows={failure_rows}",
        flush=True,
    )
finally:
    env.close()
    app.close()
