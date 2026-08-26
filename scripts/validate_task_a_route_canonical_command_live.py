"""Live ABI validation for command-canonical route246 observation/actions."""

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
        "UnifiedForwardSurfaceRouteCanonicalCommandProbeSkill-v0"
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
from quadruped_arm.tasks.manager_based.TANDEM_HRL import mdp  # noqa: E402

cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
print("LIVE_STAGE configs_loaded", flush=True)
cfg.scene.num_envs = 8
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

raw_env = gym.make(args.task, cfg=cfg)
print("LIVE_STAGE gym_created", flush=True)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
print("LIVE_STAGE wrapper_created", flush=True)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
print("LIVE_STAGE runner_created", flush=True)

try:
    obs, _ = env.reset()
    print("LIVE_STAGE reset_complete", flush=True)
    base = env.unwrapped
    command_term = base.command_manager.get_term("locomotion")
    command_term.vel_command_b[:, :] = 0.0
    command_term.vel_command_b[:, 0] = 0.40

    old_zero = mdp.atec_wheel_leg_full_terrain_route_policy_state(base)
    new_zero = (
        mdp.atec_wheel_leg_full_terrain_command_canonical_route_policy_state(base)
    )
    zero_observation_error = float((old_zero - new_zero).abs().max().item())
    print("LIVE_STAGE zero_observation_complete", flush=True)

    generator = torch.Generator(device=base.device).manual_seed(20260825)
    test_action = torch.randn(
        base.num_envs, 16, generator=generator, device=base.device
    )
    base.action_manager.process_action(test_action)
    leg_term = base.action_manager.get_term("leg_pos")
    wheel_term = base.action_manager.get_term("wheel_vel")
    zero_leg_action_error = float(
        (leg_term.raw_actions - test_action[:, :12]).abs().max().item()
    )
    zero_wheel_action_error = float(
        (wheel_term.raw_actions - test_action[:, 12:16]).abs().max().item()
    )
    print("LIVE_STAGE zero_action_complete", flush=True)

    command_term.vel_command_b[:4, 2] = 0.10
    command_term.vel_command_b[4:, 2] = -0.10
    old_signed = mdp.atec_wheel_leg_full_terrain_route_policy_state(base)
    new_signed = (
        mdp.atec_wheel_leg_full_terrain_command_canonical_route_policy_state(base)
    )
    expected = old_signed.clone()
    expected[4:, 56:243] = (
        expected[4:, 56:243].reshape(-1, 11, 17).flip(dims=(1,)).reshape(-1, 187)
    )
    expected[4:, 243] *= -1.0
    expected[4:, 244] *= -1.0
    signed_observation_error = float((new_signed - expected).abs().max().item())
    print("LIVE_STAGE signed_observation_complete", flush=True)

    base.action_manager.process_action(test_action)
    leg_indices = torch.tensor(
        (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8), device=base.device
    )
    leg_signs = test_action.new_tensor((-1.0, 1.0, 1.0) * 4)
    wheel_indices = torch.tensor((1, 0, 3, 2), device=base.device)
    expected_leg = test_action[:, :12].clone()
    expected_leg[4:] = test_action[4:, :12][:, leg_indices] * leg_signs
    expected_wheel = test_action[:, 12:16].clone()
    expected_wheel[4:] = test_action[4:, 12:16][:, wheel_indices]
    signed_leg_action_error = float(
        (leg_term.raw_actions - expected_leg).abs().max().item()
    )
    signed_wheel_action_error = float(
        (wheel_term.raw_actions - expected_wheel).abs().max().item()
    )
    wheel_scale = wheel_term._scale
    wheel_scale_error = (
        float((wheel_scale - 5.0).abs().max().item())
        if torch.is_tensor(wheel_scale)
        else abs(float(wheel_scale) - 5.0)
    )
    print("LIVE_STAGE signed_action_complete", flush=True)

    with torch.inference_mode():
        inference_action = runner.alg.policy.act_inference(obs)
    passed = (
        tuple(obs["policy"].shape) == (8, 246)
        and tuple(obs["critic"].shape) == (8, 243)
        and tuple(inference_action.shape) == (8, 16)
        and zero_observation_error == 0.0
        and zero_leg_action_error == 0.0
        and zero_wheel_action_error == 0.0
        and signed_observation_error == 0.0
        and signed_leg_action_error == 0.0
        and signed_wheel_action_error == 0.0
        and wheel_scale_error == 0.0
    )
    payload = {
        "schema": "tandem.task_a.route246_canonical_command_live_contract.v1",
        "task": args.task,
        "passed": passed,
        "policy_shape": list(obs["policy"].shape),
        "critic_shape": list(obs["critic"].shape),
        "action_shape": list(inference_action.shape),
        "zero_command_regression_errors": {
            "observation": zero_observation_error,
            "leg_raw_action": zero_leg_action_error,
            "wheel_raw_action": zero_wheel_action_error,
        },
        "negative_command_reflection_errors": {
            "observation": signed_observation_error,
            "leg_raw_action": signed_leg_action_error,
            "wheel_raw_action": signed_wheel_action_error,
        },
        "wheel_scale_error_from_5": wheel_scale_error,
        "terrain_label": False,
        "scripted_fsm": False,
        "interpretation_limit": "ABI contract only; no behavior or Skill claim.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print("TASK_A_ROUTE_CANONICAL_COMMAND_LIVE " + json.dumps(payload), flush=True)
    if not passed:
        raise RuntimeError("route canonical command live contract failed")
finally:
    env.close()
    app.close()
