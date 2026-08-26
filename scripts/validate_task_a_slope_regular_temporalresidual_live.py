"""Live source-preservation and recurrent checkpoint proof."""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243TemporalResidualSkill-v0")
p.add_argument("--source", type=Path, required=True)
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
import isaaclab_tasks, quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.anchored_ppo import TANDEMAnchoredPPO  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.temporal_residual_actor_critic import TANDEMTemporalResidualActorCritic  # noqa: E402

runner_module.TANDEMAnchoredPPO = TANDEMAnchoredPPO
runner_module.TANDEMTemporalResidualActorCritic = TANDEMTemporalResidualActorCritic
cfg = load_cfg_from_registry(a.task, "env_cfg_entry_point")
rcfg = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = 64
cfg.seed = 42
for name in (
    "logic_randomize_material", "logic_randomize_base_mass", "logic_randomize_other_mass",
    "logic_randomize_com", "logic_external_wrench", "logic_randomize_gains", "logic_push",
):
    setattr(cfg.events, name, None)

raw = gym.make(a.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=rcfg.clip_actions)
runner = OnPolicyRunner(env, rcfg.to_dict(), log_dir=None, device=rcfg.device)
try:
    obs, _ = env.reset()
    policy = runner.alg.policy
    source = torch.load(a.source, map_location="cpu", weights_only=False)["model_state_dict"]
    policy.load_state_dict(source)

    mapped_errors = []
    for key, value in source.items():
        if key.startswith("actor."):
            target = "base_actor." + key[len("actor."):]
        elif key.startswith("critic."):
            target = "base_critic." + key[len("critic."):]
        elif key == "std":
            target = "std"
        else:
            continue
        mapped_errors.append(float((policy.state_dict()[target].cpu() - value).abs().max()))
    source_map_error = max(mapped_errors)
    actor_obs = policy.get_actor_obs(obs)
    direct = policy.base_actor(actor_obs)
    policy.reset()
    temporal_first = policy.act_inference(obs)
    temporal_second = policy.act_inference(obs)
    first_error = float((temporal_first - direct).abs().max())
    second_error = float((temporal_second - direct).abs().max())

    residual_zero = max(
        float(policy.residual_actor.weight.abs().max()),
        float(policy.residual_actor.bias.abs().max()),
    )
    base_actor_frozen = all(not parameter.requires_grad for parameter in policy.base_actor.parameters())
    base_critic_frozen = all(not parameter.requires_grad for parameter in policy.base_critic.parameters())
    noise_frozen = not policy.std.requires_grad
    temporal_actor_trainable = all(parameter.requires_grad for parameter in policy.memory_a.parameters()) and all(
        parameter.requires_grad for parameter in policy.residual_actor.parameters()
    )
    temporal_critic_trainable = all(parameter.requires_grad for parameter in policy.memory_c.parameters()) and all(
        parameter.requires_grad for parameter in policy.residual_critic.parameters()
    )
    keys = tuple(policy.state_dict())
    recurrent_keys = any(key.startswith("memory_a.") for key in keys) and any(key.startswith("memory_c.") for key in keys)
    passed = (
        policy.is_recurrent and tuple(obs["policy"].shape) == (64, 243)
        and tuple(obs["critic"].shape) == (64, 243) and source_map_error == 0.0
        and first_error <= 1.0e-5 and second_error <= 1.0e-5 and residual_zero == 0.0
        and base_actor_frozen and base_critic_frozen and noise_frozen
        and temporal_actor_trainable and temporal_critic_trainable and recurrent_keys
        and float(policy.residual_scale) == 0.25 and float(rcfg.algorithm.anchor_kl_coef) == 0.0
    )
    result = {
        "schema": "tandem.task_a.slope_regular_temporalresidual_live_contract.v1",
        "task": a.task, "source_checkpoint": str(a.source), "passed": passed,
        "policy_shape": list(obs["policy"].shape), "critic_shape": list(obs["critic"].shape),
        "action_dim": 16, "is_recurrent": bool(policy.is_recurrent),
        "source_parameter_map_max_error": source_map_error,
        "zero_init_action_error_first_step": first_error,
        "zero_init_action_error_second_step": second_error,
        "residual_output_parameter_max_abs": residual_zero,
        "base_actor_frozen": base_actor_frozen, "base_critic_frozen": base_critic_frozen,
        "noise_frozen": noise_frozen, "temporal_actor_trainable": temporal_actor_trainable,
        "temporal_critic_trainable": temporal_critic_trainable,
        "checkpoint_contains_actor_and_critic_memory": recurrent_keys,
        "residual_scale": float(policy.residual_scale), "anchor_kl_coef": float(rcfg.algorithm.anchor_kl_coef),
        "asset_or_physics_changed": False, "terrain_label": False, "scripted_fsm": False,
        "accepted": False, "interpretation_limit": "Architecture and exact source initialization only.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print("TASK_A_SLOPE_TEMPORALRESIDUAL_LIVE " + json.dumps(result), flush=True)
    if not passed:
        raise RuntimeError("temporal residual live contract failed")
except BaseException as exc:
    failure = {"schema": "tandem.task_a.slope_regular_temporalresidual_live_contract.v1", "passed": False, "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(failure, indent=2) + "\n")
    print("TASK_A_SLOPE_TEMPORALRESIDUAL_LIVE_ERROR " + json.dumps(failure), flush=True)
finally:
    env.close()
    app.close()
