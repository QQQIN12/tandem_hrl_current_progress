"""Live contract for leg-only source anchoring and learned wheel barrier."""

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
        "UnifiedForwardSurfaceCanonicalLegAnchoredWheelSafeSkill-v0"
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
    "logic_randomize_material", "logic_randomize_base_mass", "logic_randomize_other_mass",
    "logic_randomize_com", "logic_external_wrench", "logic_randomize_gains", "logic_push",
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
    expected_straight = env_ids % 4 < 2
    actual_straight = command[:, 2].abs() < 1.0e-6
    with torch.inference_mode():
        action = runner.alg.policy.act_inference(obs)
    algorithm = runner_cfg.algorithm
    reward_cfg = base.reward_manager.get_term_cfg("wheel_command_excess")
    passed = (
        tuple(obs["policy"].shape) == (256, 246)
        and tuple(obs["critic"].shape) == (256, 243)
        and tuple(action.shape) == (256, 16)
        and int((expected_straight != actual_straight).sum().item()) == 0
        and int((command[:, 2] > 0).sum().item()) == 64
        and int((command[:, 2] < 0).sum().item()) == 64
        and type(runner.alg).__name__ == "TANDEMAnchoredPPO"
        and tuple(algorithm.anchor_action_indices) == tuple(range(12))
        and tuple(algorithm.anchor_env_remainders) == (0, 1)
        and tuple(algorithm.ppo_env_remainders) == (0, 1, 2, 3)
        and "wheel_command_excess" in base.reward_manager.active_terms
        and reward_cfg.func.__name__ == "wheel_command_excess_normalized_l2"
        and float(reward_cfg.weight) == -2.0
        and float(reward_cfg.params["raw_action_limit"]) == 2.0
        and type(base.action_manager.get_term("wheel_vel")).__name__ == "TANDEMCanonicalYawWheelVelocityAction"
    )
    payload = {
        "schema": "tandem.task_a.canonical_leganchored_wheelsafe_live_contract.v1",
        "task": args.task, "passed": passed,
        "policy_shape": list(obs["policy"].shape), "critic_shape": list(obs["critic"].shape),
        "action_shape": list(action.shape),
        "command_partition": {
            "straight_count": int(actual_straight.sum().item()),
            "positive_arc_count": int((command[:, 2] > 0).sum().item()),
            "negative_arc_count": int((command[:, 2] < 0).sum().item()),
            "partition_error_count": int((expected_straight != actual_straight).sum().item()),
        },
        "algorithm": {
            "class": type(runner.alg).__name__, "anchor_kl_coef": float(algorithm.anchor_kl_coef),
            "anchor_action_indices": list(algorithm.anchor_action_indices),
            "unanchored_wheel_action_indices": [12, 13, 14, 15],
            "anchor_env_remainders": list(algorithm.anchor_env_remainders),
            "ppo_env_remainders": list(algorithm.ppo_env_remainders),
        },
        "wheel_command_barrier": {
            "function": reward_cfg.func.__name__, "weight": float(reward_cfg.weight),
            "raw_action_limit": float(reward_cfg.params["raw_action_limit"]),
            "official_scale": 5.0, "processed_command_soft_limit_radps": 10.0,
        },
        "asset_or_physics_changed": False, "terrain_label": False,
        "scripted_fsm": False, "route_adapter": False,
        "interpretation_limit": "Live contract only; no optimizer, behavior, or Skill claim.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print("TASK_A_CANONICAL_LEGANCHORED_WHEELSAFE_LIVE " + json.dumps(payload), flush=True)
    if not passed:
        raise RuntimeError("canonical leg-anchored wheel-safe live contract failed")
finally:
    env.close()
    app.close()
