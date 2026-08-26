"""Zero-residual baseline for the runbook C1 validated-grasp-reset task."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--steps", type=int, default=450)
parser.add_argument("--seed", type=int, default=86)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("PHASE2_C1_RESET_BASELINE_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (  # noqa: E402
    TANDEMGraspEventTracker,
    _asset_position_w,
)


task_id = "TANDEM-HRL-ResidualStaticPlaceGraspResetSkill-v0"
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.scene.replicate_physics = True
cfg.episode_length_s = max(18.0, float(args.steps) / 30.0 + 2.0)
cfg.seed = int(args.seed)
cfg.log_dir = str(args.output)
args.output.mkdir(parents=True, exist_ok=True)

print("PHASE2_C1_RESET_BASELINE_MARKER env_make_enter", flush=True)
try:
    env = gym.make(task_id, cfg=cfg).unwrapped
except BaseException:
    print("PHASE2_C1_RESET_BASELINE_MARKER env_make_exception", flush=True)
    traceback.print_exc()
    app.close()
    raise
print("PHASE2_C1_RESET_BASELINE_MARKER env_make_done", flush=True)

try:
    env.reset()
    tracker = TANDEMGraspEventTracker(env)
    tracker.reset()
    actions = torch.zeros(
        env.num_envs, env.action_manager.total_action_dim, device=env.device
    )
    observation = env.observation_manager.compute()["policy"]
    initial_events = tracker.update(
        release_requested=torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )
    )
    initial_placement_count = int(
        initial_events["placement_valid"].sum().item()
    )
    memories = {
        name: torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )
        for name in (
            "bilateral", "secure", "target_support", "release",
            "settled", "placement", "drop",
        )
    }
    max_secure_streak = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.long
    )
    secure_streak = torch.zeros_like(max_secure_streak)
    collision_steps = torch.zeros_like(max_secure_streak)
    termination_rows = torch.zeros_like(max_secure_streak)
    max_action_effect = 0.0
    first_support_step = torch.full_like(max_secure_streak, -1)
    first_open_step = torch.full_like(max_secure_streak, -1)
    first_bilateral_loss_after_secure_step = torch.full_like(
        max_secure_streak, -1
    )
    release_armed_memory = torch.zeros_like(memories["secure"])
    min_closure = torch.ones(env.num_envs, device=env.device)

    for step in range(int(args.steps)):
        _, _, terminated, truncated, _ = env.step(actions)
        tracker.update()
        memories["bilateral"] |= tracker.bilateral_contact
        memories["secure"] |= tracker.secure_memory
        memories["target_support"] |= tracker.target_support
        memories["release"] |= tracker.release_memory
        memories["settled"] |= tracker.settled_memory
        memories["placement"] |= tracker.placement_valid
        memories["drop"] |= tracker.drop_event
        closure = getattr(env, "tandem_gripper_closure")
        min_closure = torch.minimum(min_closure, closure)
        new_support = tracker.target_support & (first_support_step < 0)
        first_support_step[new_support] = step
        new_open = (closure <= 0.15) & (first_open_step < 0)
        first_open_step[new_open] = step
        new_loss = (
            tracker.secure_memory
            & (~tracker.bilateral_contact)
            & (first_bilateral_loss_after_secure_step < 0)
        )
        first_bilateral_loss_after_secure_step[new_loss] = step
        release_armed_memory |= tracker.release_armed
        secure_streak = torch.where(
            tracker.secure_grasp,
            secure_streak + 1,
            torch.zeros_like(secure_streak),
        )
        max_secure_streak = torch.maximum(max_secure_streak, secure_streak)
        collision_steps += tracker.finger_platform_collision.long()
        termination_rows += (terminated | truncated).long()
        term = env.action_manager._terms["place_residual"]
        max_action_effect = max(
            max_action_effect,
            float((term.processed_actions - term._teacher_actions).abs().max().item()),
        )

    target_xy = _asset_position_w(env, "target_platform")[:, :2]
    grasp_object = env.scene["grasp_object"]
    final_xy_error = torch.linalg.vector_norm(
        grasp_object.data.root_pos_w[:, :2] - target_xy, dim=1
    )
    final_xy_error_vector = grasp_object.data.root_pos_w[:, :2] - target_xy
    reset_flag = getattr(env, "tandem_validated_grasp_reset", None)
    retry_used = getattr(env, "tandem_place_retry_used", None)
    retry_active = getattr(env, "tandem_place_retry_active", None)
    retry_step = getattr(env, "tandem_place_retry_step", None)
    summary = {
        "status": "complete",
        "test_kind": "c1_validated_grasp_reset_zero_residual_teacher_baseline",
        "counts_as_learned_policy_evaluation": False,
        "counts_as_final_deployment": False,
        "curriculum_reset_assistance": True,
        "object_pose_writes_during_episode": 0,
        "physics_parameter_sweep": False,
        "task_id": task_id,
        "seed": int(args.seed),
        "num_envs": int(env.num_envs),
        "steps": int(args.steps),
        "action_dim": int(env.action_manager.total_action_dim),
        "policy_observation_dim": int(observation.shape[1]),
        "validated_reset_flag_count": (
            int(reset_flag.sum().item()) if torch.is_tensor(reset_flag) else 0
        ),
        "offcenter_retry": {
            "used_count": (
                int(retry_used.sum().item()) if torch.is_tensor(retry_used) else 0
            ),
            "active_count_at_end": (
                int(retry_active.sum().item())
                if torch.is_tensor(retry_active)
                else 0
            ),
            "max_step_at_end": (
                int(retry_step.max().item()) if torch.is_tensor(retry_step) else 0
            ),
            "used_per_env": (
                retry_used.detach().cpu().tolist()
                if torch.is_tensor(retry_used)
                else []
            ),
        },
        "initial_placement_count": initial_placement_count,
        "zero_residual_effect_abs_max": max_action_effect,
        "event_counts": {
            key: int(value.sum().item()) for key, value in memories.items()
        },
        "event_per_env": {
            key: value.detach().cpu().tolist() for key, value in memories.items()
        },
        "max_secure_streak": max_secure_streak.detach().cpu().tolist(),
        "first_support_step": first_support_step.detach().cpu().tolist(),
        "first_open_step": first_open_step.detach().cpu().tolist(),
        "first_bilateral_loss_after_secure_step": (
            first_bilateral_loss_after_secure_step.detach().cpu().tolist()
        ),
        "release_armed_memory": release_armed_memory.detach().cpu().tolist(),
        "final_release_armed": tracker.release_armed.detach().cpu().tolist(),
        "final_bilateral": tracker.bilateral_contact.detach().cpu().tolist(),
        "final_secure": tracker.secure_grasp.detach().cpu().tolist(),
        "min_closure": min_closure.detach().cpu().tolist(),
        "final_closure": getattr(env, "tandem_gripper_closure")
        .detach().cpu().tolist(),
        "finger_platform_collision_steps": collision_steps.detach().cpu().tolist(),
        "termination_rows": termination_rows.detach().cpu().tolist(),
        "final_xy_error_m": final_xy_error.detach().cpu().tolist(),
        "final_xy_error_vector_m": final_xy_error_vector.detach().cpu().tolist(),
        "final_object_z_m": grasp_object.data.root_pos_w[:, 2]
        .detach().cpu().tolist(),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "PHASE2_C1_RESET_BASELINE "
        f"secure={summary['event_counts']['secure']}/{env.num_envs} "
        f"support={summary['event_counts']['target_support']}/{env.num_envs} "
        f"release={summary['event_counts']['release']}/{env.num_envs} "
        f"settled={summary['event_counts']['settled']}/{env.num_envs} "
        f"placement={summary['event_counts']['placement']}/{env.num_envs}",
        flush=True,
    )
except BaseException as exc:
    print("PHASE2_C1_RESET_BASELINE_MARKER runtime_exception", flush=True)
    traceback.print_exc()
    (args.output / "exception.txt").write_text(
        f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
    )
    raise
finally:
    env.close()
    app.close()
