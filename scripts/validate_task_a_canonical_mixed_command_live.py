"""Live contract for paired moving-yaw PPO acquisition."""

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
        "UnifiedForwardSurfaceCanonicalMixedCommandSkill-v0"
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
    "logic_randomize_material",
    "logic_randomize_base_mass",
    "logic_randomize_other_mass",
    "logic_randomize_com",
    "logic_external_wrench",
    "logic_randomize_gains",
    "logic_push",
):
    setattr(cfg.events, event_name, None)

raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)

try:
    obs, _ = env.reset()
    base = env.unwrapped
    command = base.command_manager.get_command("locomotion")
    straight = command[:, 2].abs() < 1.0e-6
    arc = ~straight
    positive = command[:, 2] > 0.0
    negative = command[:, 2] < 0.0
    with torch.inference_mode():
        action = runner.alg.policy.act_inference(obs)
    reward_terms = set(base.reward_manager.active_terms)
    leg_term = base.action_manager.get_term("leg_pos")
    wheel_term = base.action_manager.get_term("wheel_vel")
    command_term = base.command_manager.get_term("locomotion")
    symmetry_cfg = getattr(runner_cfg.algorithm, "symmetry_cfg", None)
    straight_count = int(straight.sum().item())
    arc_count = int(arc.sum().item())
    positive_count = int(positive.sum().item())
    negative_count = int(negative.sum().item())
    active_abs_wz = command[arc, 2].abs()
    passed = (
        tuple(obs["policy"].shape) == (256, 246)
        and tuple(obs["critic"].shape) == (256, 243)
        and tuple(action.shape) == (256, 16)
        and 90 <= straight_count <= 166
        and 90 <= arc_count <= 166
        and positive_count >= 40
        and negative_count >= 40
        and float(command[:, 0].min().item()) >= 0.35 - 1.0e-6
        and float(command[:, 0].max().item()) <= 0.45 + 1.0e-6
        and float(active_abs_wz.min().item()) >= 0.05 - 1.0e-6
        and float(active_abs_wz.max().item()) <= 0.12 + 1.0e-6
        and "mixed_command_yaw_error" in reward_terms
        and "mixed_command_wheel_speed_excess" in reward_terms
        and type(leg_term).__name__ == "TANDEMCanonicalYawLegPositionAction"
        and type(wheel_term).__name__ == "TANDEMCanonicalYawWheelVelocityAction"
        and type(command_term).__name__ == "SkillVelocityCommand"
        and symmetry_cfg is None
    )
    payload = {
        "schema": "tandem.task_a.canonical_mixed_command_live_contract.v1",
        "task": args.task,
        "passed": passed,
        "policy_shape": list(obs["policy"].shape),
        "critic_shape": list(obs["critic"].shape),
        "action_shape": list(action.shape),
        "sampled_commands": {
            "straight_count": straight_count,
            "arc_count": arc_count,
            "positive_arc_count": positive_count,
            "negative_arc_count": negative_count,
            "vx_min_mps": float(command[:, 0].min().item()),
            "vx_max_mps": float(command[:, 0].max().item()),
            "active_abs_wz_min_radps": float(active_abs_wz.min().item()),
            "active_abs_wz_max_radps": float(active_abs_wz.max().item()),
        },
        "action_terms": [type(leg_term).__name__, type(wheel_term).__name__],
        "command_term": type(command_term).__name__,
        "required_reward_terms_present": sorted(
            reward_terms
            & {"mixed_command_yaw_error", "mixed_command_wheel_speed_excess"}
        ),
        "runner_symmetry_cfg": None if symmetry_cfg is None else str(symmetry_cfg),
        "route_adapter": False,
        "terrain_label": False,
        "scripted_fsm": False,
        "interpretation_limit": "Live acquisition contract only; no policy-quality claim.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print("TASK_A_CANONICAL_MIXED_COMMAND_LIVE " + json.dumps(payload), flush=True)
    if not passed:
        raise RuntimeError("canonical mixed-command live contract failed")
finally:
    env.close()
    app.close()
