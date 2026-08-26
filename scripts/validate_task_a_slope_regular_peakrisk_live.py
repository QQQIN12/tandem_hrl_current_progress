"""Live contract proof for the thresholded regular-slope peak-risk branch."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument(
    "--task",
    default="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243PeakRiskSkill-v0",
)
p.add_argument("--source", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
app = AppLauncher(a).app


def _write_uncaught(exc_type, exc_value, exc_traceback):
    failure = {
        "schema": "tandem.task_a.slope_regular_peakrisk_live_contract.v1",
        "passed": False,
        "error_type": exc_type.__name__,
        "error": str(exc_value),
        "traceback": "".join(traceback.format_exception(exc_type, exc_value, exc_traceback)),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(failure, indent=2) + "\n")
    print("TASK_A_SLOPE_REGULAR_PEAKRISK_LIVE_ERROR " + json.dumps(failure), flush=True)
    sys.__excepthook__(exc_type, exc_value, exc_traceback)


sys.excepthook = _write_uncaught

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import isaaclab_tasks, quadruped_arm.tasks  # noqa: E402,F401

cfg = load_cfg_from_registry(a.task, "env_cfg_entry_point")
rcfg = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = 64
cfg.seed = 42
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
    alg = runner.alg
    policy = alg.policy
    source = torch.load(a.source, map_location="cpu", weights_only=False)["model_state_dict"]
    target = policy.state_dict()
    for key, value in source.items():
        if key in target and value.shape == target[key].shape:
            target[key].copy_(value)
    policy.load_state_dict(target)
    alg.set_anchor_from_current_policy()

    actor_error = max(
        float((policy.state_dict()[key].cpu() - value).abs().max())
        for key, value in source.items() if key.startswith("actor.")
    )
    linears = [m for m in policy.actor.modules() if isinstance(m, torch.nn.Linear)]
    first = linears[0]
    policy.zero_grad(set_to_none=True)
    x = policy.get_actor_obs(obs)
    policy.actor(x).sum().backward()
    grad = first.weight.grad
    stability_residual = "StabilityResidual" in a.task
    stability_grad_l1 = float(grad[:, :6].abs().sum())
    protected_legacy_grad_max = float(
        grad[:, 6:53].abs().max() if stability_residual else grad[:, :53].abs().max()
    )
    appended_grad_l1 = float(grad[:, 53:].abs().sum())
    other_actor_frozen = (
        all(not parameter.requires_grad for module in linears[1:] for parameter in module.parameters())
        and first.bias is not None and not first.bias.requires_grad
    )
    noise = getattr(policy, "std", None)
    noise = noise if noise is not None else getattr(policy, "log_std", None)
    noise_frozen = noise is None or not noise.requires_grad
    critic_trainable = all(parameter.requires_grad for parameter in policy.critic.parameters())

    tilt = cfg.rewards.slope_tilt_excess
    yaw = cfg.rewards.slope_route_yaw_excess
    expected = (
        tuple(range(0, 6)) + tuple(range(53, 243))
        if stability_residual else tuple(range(53, 243))
    )
    subterrain_names = tuple(cfg.scene.terrain.terrain_generator.sub_terrains)
    passed = (
        tuple(obs["policy"].shape) == (64, 243)
        and tuple(obs["critic"].shape) == (64, 243)
        and tuple(rcfg.algorithm.actor_trainable_input_columns) == expected
        and actor_error == 0.0
        and protected_legacy_grad_max == 0.0
        and (stability_grad_l1 > 0.0 if stability_residual else True)
        and appended_grad_l1 > 0.0
        and other_actor_frozen and noise_frozen and critic_trainable
        and subterrain_names == ("slope_regular",)
        and float(rcfg.algorithm.anchor_kl_coef) == 0.05
        and float(tilt.weight) == -20.0
        and tilt.params == {"threshold_rad": 0.50, "maximum_rad": 1.00}
        and float(yaw.weight) == -5.0
        and yaw.params == {
            "threshold_rad": 0.35, "maximum_rad": 1.00,
            "cross_track_gain": 0.08, "max_target_yaw": 0.30,
        }
    )
    result = {
        "schema": "tandem.task_a.slope_regular_peakrisk_live_contract.v1",
        "task": a.task,
        "source_checkpoint": str(a.source),
        "passed": passed,
        "policy_shape": list(obs["policy"].shape),
        "critic_shape": list(obs["critic"].shape),
        "action_dim": 16,
        "source_actor_max_error": actor_error,
        "optimizer": {
            "trainable_input_columns": (
                [[0, 5], [53, 242]] if stability_residual else [[53, 242]]
            ),
            "trainable_input_column_count": len(expected),
            "stability_columns_0_to_5_gradient_l1": stability_grad_l1,
            "protected_legacy_column_gradient_max_abs": protected_legacy_grad_max,
            "appended_column_gradient_l1": appended_grad_l1,
            "other_actor_frozen": other_actor_frozen,
            "noise_frozen": noise_frozen,
            "critic_trainable": critic_trainable,
            "anchor_kl_coef": float(rcfg.algorithm.anchor_kl_coef),
        },
        "rewards": {
            "tilt_excess": {"weight": float(tilt.weight), "params": tilt.params},
            "route_yaw_excess": {"weight": float(yaw.weight), "params": yaw.params},
        },
        "terrain_subterrains": list(subterrain_names),
        "asset_or_physics_changed": False,
        "terrain_label": False,
        "scripted_fsm": False,
        "accepted": False,
        "interpretation_limit": "Live initialization, optimizer, and reward contract only.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print("TASK_A_SLOPE_REGULAR_PEAKRISK_LIVE " + json.dumps(result), flush=True)
    if not passed:
        raise RuntimeError("slope regular peak-risk live contract failed")
except BaseException as exc:
    failure = {
        "schema": "tandem.task_a.slope_regular_peakrisk_live_contract.v1",
        "passed": False,
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(failure, indent=2) + "\n")
    print("TASK_A_SLOPE_REGULAR_PEAKRISK_LIVE_ERROR " + json.dumps(failure), flush=True)
finally:
    env.close()
    app.close()
