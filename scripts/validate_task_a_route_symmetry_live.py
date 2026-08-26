"""Live Isaac/RSL-RL contract smoke for Task-A route246 symmetry."""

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
        "UnifiedForwardSurfaceRouteSymmetrySkill-v0"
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
print("LIVE_STAGE configs_loaded", flush=True)
cfg.scene.num_envs = 4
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
print("LIVE_STAGE gym_created", flush=True)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
print("LIVE_STAGE wrapper_created", flush=True)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
print("LIVE_STAGE runner_created", flush=True)

try:
    obs = env.get_observations()
    print(
        "LIVE_STAGE observations "
        + str({key: tuple(value.shape) for key, value in obs.items()}),
        flush=True,
    )
    with torch.inference_mode():
        actions = runner.alg.policy.act_inference(obs)
    print("LIVE_STAGE actions " + str(tuple(actions.shape)), flush=True)
    symmetry = runner.alg.symmetry
    obs_aug, actions_aug = symmetry["data_augmentation_func"](
        env=env, obs=obs, actions=actions
    )
    print("LIVE_STAGE augmentation_complete", flush=True)

    base = env.unwrapped
    sensor = base.scene["height_scanner"]
    # ``ray_starts`` is the source GridPattern in the sensor frame.  It is a
    # stronger ordering check than world hits because terrain geometry does
    # not need to be left-right symmetric.
    starts = sensor.ray_starts[0]
    print("LIVE_STAGE sensor_starts " + str(tuple(starts.shape)), flush=True)
    local_x = starts[:, 0]
    local_y = starts[:, 1]
    mirror_index = torch.arange(187, device=base.device).view(11, 17).flip(0).reshape(187)
    scan_x_error = float((local_x - local_x[mirror_index]).abs().max().item())
    scan_y_error = float((local_y + local_y[mirror_index]).abs().max().item())

    policy_original_error = float(
        (obs_aug["policy"][: base.num_envs] - obs["policy"]).abs().max().item()
    )
    critic_original_error = float(
        (obs_aug["critic"][: base.num_envs] - obs["critic"]).abs().max().item()
    )
    action_original_error = float(
        (actions_aug[: base.num_envs] - actions).abs().max().item()
    )
    passed = (
        tuple(obs["policy"].shape) == (4, 246)
        and tuple(obs["critic"].shape) == (4, 243)
        and tuple(actions.shape) == (4, 16)
        and tuple(obs_aug["policy"].shape) == (8, 246)
        and tuple(obs_aug["critic"].shape) == (8, 243)
        and tuple(actions_aug.shape) == (8, 16)
        and symmetry is not None
        and bool(symmetry["use_data_augmentation"])
        and not bool(symmetry["use_mirror_loss"])
        and scan_x_error < 1.0e-5
        and scan_y_error < 1.0e-5
        and policy_original_error == 0.0
        and critic_original_error == 0.0
        and action_original_error == 0.0
    )
    payload = {
        "schema": "tandem.task_a.route246_symmetry_live_contract.v1",
        "task": args.task,
        "passed": passed,
        "policy_shape": list(obs["policy"].shape),
        "critic_shape": list(obs["critic"].shape),
        "action_shape": list(actions.shape),
        "augmented_policy_shape": list(obs_aug["policy"].shape),
        "augmented_critic_shape": list(obs_aug["critic"].shape),
        "augmented_action_shape": list(actions_aug.shape),
        "use_data_augmentation": bool(symmetry["use_data_augmentation"]),
        "use_mirror_loss": bool(symmetry["use_mirror_loss"]),
        "scan_physical_mirror_max_x_error_m": scan_x_error,
        "scan_physical_mirror_max_y_sum_error_m": scan_y_error,
        "augmentation_original_errors": {
            "policy": policy_original_error,
            "critic": critic_original_error,
            "action": action_original_error,
        },
        "terrain_label": False,
        "scripted_control": False,
        "interpretation_limit": "Live contract smoke only; no training or policy-quality claim.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print("TASK_A_ROUTE_SYMMETRY_LIVE " + json.dumps(payload), flush=True)
    if not passed:
        raise RuntimeError("Task-A route symmetry live contract failed")
finally:
    env.close()
    app.close()
