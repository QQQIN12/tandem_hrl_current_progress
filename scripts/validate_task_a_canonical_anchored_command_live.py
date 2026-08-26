"""Live contract for partitioned canonical commands and frozen-policy anchor."""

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
        "UnifiedForwardSurfaceCanonicalAnchoredCommandSkill-v0"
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
    "logic_randomize_material", "logic_randomize_base_mass",
    "logic_randomize_other_mass", "logic_randomize_com",
    "logic_external_wrench", "logic_randomize_gains", "logic_push",
):
    setattr(cfg.events, event_name, None)

raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)

try:
    obs, _ = env.reset()
    base = env.unwrapped
    command = base.command_manager.get_command("locomotion")
    env_ids = torch.arange(256, device=command.device)
    expected_straight = (env_ids % 4) < 2
    actual_straight = command[:, 2].abs() < 1.0e-6
    positive = command[:, 2] > 0.0
    negative = command[:, 2] < 0.0
    with torch.inference_mode():
        action = runner.alg.policy.act_inference(obs)
    algorithm = runner_cfg.algorithm
    anchor_remainders = tuple(algorithm.anchor_env_remainders)
    ppo_remainders = tuple(algorithm.ppo_env_remainders)
    active_abs_wz = command[~actual_straight, 2].abs()
    partition_error = int((expected_straight != actual_straight).sum().item())
    passed = (
        tuple(obs["policy"].shape) == (256, 246)
        and tuple(obs["critic"].shape) == (256, 243)
        and tuple(action.shape) == (256, 16)
        and partition_error == 0
        and int(actual_straight.sum().item()) == 128
        and int(positive.sum().item()) == 64
        and int(negative.sum().item()) == 64
        and float(active_abs_wz.min().item()) >= 0.05 - 1.0e-6
        and float(active_abs_wz.max().item()) <= 0.12 + 1.0e-6
        and type(runner.alg).__name__ == "TANDEMAnchoredPPO"
        and float(algorithm.anchor_kl_coef) == 2.5
        and int(algorithm.ppo_env_partition_modulus) == 4
        and ppo_remainders == (0, 1, 2, 3)
        and anchor_remainders == (0, 1)
        and type(base.command_manager.get_term("locomotion")).__name__ == "SkillVelocityCommand"
        and type(base.action_manager.get_term("leg_pos")).__name__ == "TANDEMCanonicalYawLegPositionAction"
        and type(base.action_manager.get_term("wheel_vel")).__name__ == "TANDEMCanonicalYawWheelVelocityAction"
    )
    payload = {
        "schema": "tandem.task_a.canonical_anchored_command_live_contract.v1",
        "task": args.task, "passed": passed,
        "policy_shape": list(obs["policy"].shape),
        "critic_shape": list(obs["critic"].shape),
        "action_shape": list(action.shape),
        "commands": {
            "straight_count": int(actual_straight.sum().item()),
            "positive_arc_count": int(positive.sum().item()),
            "negative_arc_count": int(negative.sum().item()),
            "partition_error_count": partition_error,
            "active_abs_wz_min_radps": float(active_abs_wz.min().item()),
            "active_abs_wz_max_radps": float(active_abs_wz.max().item()),
        },
        "algorithm": {
            "class": type(runner.alg).__name__,
            "anchor_kl_coef": float(algorithm.anchor_kl_coef),
            "partition_modulus": int(algorithm.ppo_env_partition_modulus),
            "ppo_remainders": list(ppo_remainders),
            "anchor_remainders": list(anchor_remainders),
            "anchor_semantics": "frozen loaded source policy on straight envs only",
        },
        "route_adapter": False, "terrain_label": False, "scripted_fsm": False,
        "interpretation_limit": "Live contract only; no optimizer or behavior claim.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print("TASK_A_CANONICAL_ANCHORED_COMMAND_LIVE " + json.dumps(payload), flush=True)
    if not passed:
        raise RuntimeError("canonical anchored-command live contract failed")
finally:
    env.close()
    app.close()
