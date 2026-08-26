"""Live contract for the separate learned regular-slope attitude-recovery Skill."""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="TANDEM-HRL-ATEC-TaskA-LogicB2W-UnifiedSlopeRegular243AttitudeRecoverySkill-v0")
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
import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.anchored_ppo import TANDEMAnchoredPPO  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.temporal_residual_actor_critic import TANDEMTemporalResidualActorCritic  # noqa: E402

runner_module.TANDEMAnchoredPPO = TANDEMAnchoredPPO
runner_module.TANDEMTemporalResidualActorCritic = TANDEMTemporalResidualActorCritic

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
    policy = runner.alg.policy
    source = torch.load(a.source, map_location="cpu", weights_only=False)["model_state_dict"]
    policy.load_state_dict(source)
    loaded = policy.state_dict()
    source_error = max(float((loaded[key].cpu() - value).abs().max()) for key, value in source.items())
    base_frozen = (
        all(not parameter.requires_grad for parameter in policy.base_actor.parameters())
        and all(not parameter.requires_grad for parameter in policy.base_critic.parameters())
        and not policy.std.requires_grad
    )
    temporal_trainable = all(
        parameter.requires_grad
        for module in (policy.memory_a, policy.memory_c, policy.residual_actor, policy.residual_critic)
        for parameter in module.parameters()
    )
    with torch.inference_mode():
        action = runner.get_inference_policy(device=env.unwrapped.device)(obs)
        next_obs, _, dones, _ = env.step(action)
        policy.reset(dones)
    pose = cfg.events.logic_reset_base.params["pose_range"]
    velocity = cfg.events.logic_reset_base.params["velocity_range"]
    expected_pose = {
        "x": (1.00, 1.20), "y": (-0.25, 0.25), "z": (0.0, 0.03),
        "roll": (-0.12, 0.12), "pitch": (-0.12, 0.12), "yaw": (-0.12, 0.12),
    }
    expected_velocity = {
        "x": (-0.08, 0.08), "y": (-0.08, 0.08), "z": (-0.08, 0.08),
        "roll": (-0.40, 0.40), "pitch": (-0.40, 0.40), "yaw": (-0.20, 0.20),
    }
    reward_absent = {
        name: getattr(cfg.rewards, name, None) is None
        for name in (
            "slope_tilt_peak_increment",
            "slope_front_tilt_impact_peak_increment",
        )
    }
    contract = cfg.tandem_logic_b2w_contract
    passed = (
        source_error == 0.0
        and bool(policy.is_recurrent)
        and tuple(obs["policy"].shape) == (64, 243)
        and tuple(next_obs["policy"].shape) == (64, 243)
        and tuple(action.shape) == (64, 16)
        and base_frozen and temporal_trainable
        and pose == expected_pose and velocity == expected_velocity
        and all(reward_absent.values())
        and float(policy.residual_scale) == 0.25
        and int(rcfg.num_steps_per_env) == 64
        and int(rcfg.max_iterations) == 8
        and contract["terrain_label_observation"] is False
        and contract["scripted_fsm"] is False
        and contract["physics_unchanged"] is True
        and contract["reward_change_from_base_regular_slope"] is False
    )
    report = {
        "schema": "tandem.task_a.slope_regular.attitude_recovery_live_contract.v1",
        "passed": passed,
        "task": a.task,
        "source_checkpoint": str(a.source),
        "source_state_max_error": source_error,
        "policy_shape": list(obs["policy"].shape),
        "critic_shape": list(obs["critic"].shape),
        "action_shape": list(action.shape),
        "runtime_step_passed": True,
        "is_recurrent": bool(policy.is_recurrent),
        "base_and_noise_frozen": base_frozen,
        "temporal_actor_and_critic_trainable": temporal_trainable,
        "pose_range": pose,
        "velocity_range": velocity,
        "reset_ranges_signed_symmetric": all(
            low == -high for key, (low, high) in {**pose, **velocity}.items()
            if key not in ("x", "z")
        ),
        "late_failure_reward_terms_absent": reward_absent,
        "num_steps_per_env": int(rcfg.num_steps_per_env),
        "max_iterations": int(rcfg.max_iterations),
        "asset_or_physics_changed": False,
        "terrain_label": False,
        "scripted_fsm": False,
        "accepted": False,
        "interpretation_limit": "Contract and one runtime step only; no recovery or Skill behavior claim.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print("TASK_A_SLOPE_ATTITUDE_RECOVERY_LIVE " + json.dumps(report), flush=True)
    if not passed:
        raise RuntimeError("attitude recovery live contract failed")
except BaseException as exc:
    report = {
        "schema": "tandem.task_a.slope_regular.attitude_recovery_live_contract.v1",
        "passed": False,
        "error_type": type(exc).__name__, "error": str(exc),
        "traceback": traceback.format_exc(),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
finally:
    env.close()
    app.close()
