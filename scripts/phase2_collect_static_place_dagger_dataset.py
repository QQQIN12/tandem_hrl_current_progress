"""Collect C1 DAgger labels on student-visited physical states.

The phase-free full-action student proposes every action.  The existing
support-conditioned teacher labels the same pre-action state.  A bounded
teacher/student mixture drives the simulator, with teacher-only ownership for
the validated contact-start window and for pre-support bilateral-contact loss.
No object pose is written after reset and no physical parameter is changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--teacher_beta", type=float, default=0.50)
parser.add_argument("--initial_teacher_steps", type=int, default=32)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not 0.0 <= args.teacher_beta <= 1.0:
    raise ValueError("teacher_beta must be in [0, 1]")
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.grasp_events import (  # noqa: E402
    TANDEMGraspEventTracker,
    _filter_forces,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.residual_grasp_actions import (  # noqa: E402
    _force,
)
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.residual_place_actions import (  # noqa: E402
    TANDEMResidualPlaceAction,
)


def make_actor(checkpoint, device):
    actor = nn.Sequential(
        nn.Linear(int(checkpoint["observation_dim"]), 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(),
        nn.Linear(128, int(checkpoint["action_dim"])),
    ).to(device)
    actor.load_state_dict(checkpoint["actor"], strict=True)
    actor.eval()
    return actor


class TANDEMDaggerPlaceAction(TANDEMResidualPlaceAction):
    """Compute teacher labels, then execute a guarded full-action mixture."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._dagger_step = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._student_full_action = torch.zeros(
            self.num_envs, 7, device=self.device
        )
        self._executed_full_action = torch.zeros_like(
            self._student_full_action
        )
        self._teacher_guard = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._risk_guard = torch.zeros_like(self._teacher_guard)

    def process_actions(self, actions: torch.Tensor) -> None:
        student = torch.nan_to_num(actions).clamp(-1.0, 1.0)
        self._student_full_action.copy_(student)
        super().process_actions(torch.zeros_like(student))
        teacher = self._teacher_actions.clone()

        left = _force(self._env.scene["left_finger_object_contact"])
        right = _force(self._env.scene["right_finger_object_contact"])
        bilateral = (
            (left >= float(self.cfg.contact_force_n))
            & (right >= float(self.cfg.contact_force_n))
        )
        target_forces = _filter_forces(
            self._env.scene["target_platform_contact"], 3
        )
        target_support = target_forces[:, 0] >= 0.20
        initial_guard = self._dagger_step < int(args.initial_teacher_steps)
        self._risk_guard[:] = (
            (~bilateral)
            & (~target_support)
            & (self._place_step < 280)
        )
        self._teacher_guard[:] = initial_guard | self._risk_guard
        mixed = (
            float(args.teacher_beta) * teacher
            + (1.0 - float(args.teacher_beta)) * student
        )
        executed = torch.where(
            self._teacher_guard.unsqueeze(1), teacher, mixed
        ).clamp(-1.0, 1.0)
        self._processed_actions.copy_(executed)
        self._raw_actions.copy_(student)
        self._executed_full_action.copy_(executed)
        self._dagger_step += 1

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._dagger_step[ids] = 0
        self._student_full_action[ids] = 0.0
        self._executed_full_action[ids] = 0.0
        self._teacher_guard[ids] = False
        self._risk_guard[ids] = False


task_id = "TANDEM-HRL-ResidualStaticPlaceGraspResetSkill-v0"
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
cfg.scene.replicate_physics = True
cfg.episode_length_s = max(18.0, float(args.steps) / 30.0 + 2.0)
cfg.seed = int(args.seed)
cfg.log_dir = str(args.output)
cfg.actions.place_residual.class_type = TANDEMDaggerPlaceAction
args.output.mkdir(parents=True, exist_ok=True)

env = gym.make(task_id, cfg=cfg).unwrapped
try:
    observation, _ = env.reset()
    checkpoint = torch.load(
        args.checkpoint, map_location=env.device, weights_only=False
    )
    if bool(checkpoint.get("append_reference_phase", False)):
        raise RuntimeError("DAgger collector requires the phase-free student")
    actor = make_actor(checkpoint, env.device)
    mean = checkpoint["observation_mean"].to(env.device)
    std = checkpoint["observation_std"].to(env.device)
    term = env.action_manager._terms["place_residual"]
    tracker = TANDEMGraspEventTracker(env)
    tracker.reset()

    observations = []
    teacher_actions = []
    student_actions = []
    executed_actions = []
    reference_steps = []
    teacher_guard = []
    risk_guard = []
    memories = {
        name: torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        for name in (
            "secure", "target_support", "release", "settled",
            "placement", "drop",
        )
    }
    collision_steps = torch.zeros(
        env.num_envs, device=env.device, dtype=torch.long
    )
    termination_rows = torch.zeros_like(collision_steps)

    for _ in range(int(args.steps)):
        pre_observation = observation["policy"]
        with torch.inference_mode():
            student = actor((pre_observation - mean) / std).clamp(-1.0, 1.0)
        observations.append(pre_observation.detach().cpu())
        observation, _, terminated, truncated, _ = env.step(student)
        teacher_actions.append(term._teacher_actions.detach().cpu())
        student_actions.append(term._student_full_action.detach().cpu())
        executed_actions.append(term._executed_full_action.detach().cpu())
        reference_steps.append(term._place_step.detach().cpu().float())
        teacher_guard.append(term._teacher_guard.detach().cpu())
        risk_guard.append(term._risk_guard.detach().cpu())
        tracker.update()
        memories["secure"] |= tracker.secure_memory
        memories["target_support"] |= tracker.target_support
        memories["release"] |= tracker.release_memory
        memories["settled"] |= tracker.settled_memory
        memories["placement"] |= tracker.placement_valid
        memories["drop"] |= tracker.drop_event
        collision_steps += tracker.finger_platform_collision.long()
        termination_rows += (terminated | truncated).long()

    guard_tensor = torch.stack(teacher_guard, dim=1)
    risk_tensor = torch.stack(risk_guard, dim=1)
    # DAgger labels on failed trajectories are intentional recovery examples;
    # retain all trajectories for the next trajectory-level train/validation split.
    include_all = torch.ones(env.num_envs, dtype=torch.bool)
    payload = {
        "observations": torch.stack(observations, dim=1),
        "actions": torch.stack(teacher_actions, dim=1),
        "student_actions": torch.stack(student_actions, dim=1),
        "executed_actions": torch.stack(executed_actions, dim=1),
        "retained_success": include_all,
        "physical_placement_success": memories["placement"].detach().cpu(),
        "reference_steps": torch.stack(reference_steps, dim=1),
        "teacher_guard": guard_tensor,
        "risk_guard": risk_tensor,
        "metadata": {
            "method": "guarded_dagger_state_aggregation",
            "source_student": str(args.checkpoint),
            "task_id": task_id,
            "seed": int(args.seed),
            "num_envs": int(env.num_envs),
            "steps": int(args.steps),
            "teacher_beta": float(args.teacher_beta),
            "initial_teacher_steps": int(args.initial_teacher_steps),
            "observation_dim": int(observations[0].shape[1]),
            "action_dim": 7,
            "curriculum_reset_assistance": True,
            "object_pose_writes_during_episode": 0,
        },
    }
    torch.save(payload, args.output / "dagger_dataset.pt")
    counts = {key: int(value.sum().item()) for key, value in memories.items()}
    summary = {
        "status": "complete",
        **payload["metadata"],
        "event_counts": counts,
        "teacher_guard_fraction": float(guard_tensor.float().mean().item()),
        "risk_guard_fraction": float(risk_tensor.float().mean().item()),
        "teacher_guard_steps_per_env": guard_tensor.sum(dim=1).tolist(),
        "risk_guard_steps_per_env": risk_tensor.sum(dim=1).tolist(),
        "finger_platform_collision_steps": collision_steps.detach().cpu().tolist(),
        "termination_rows": termination_rows.detach().cpu().tolist(),
        "all_trajectories_included_for_recovery_labels": True,
        "counts_as_student_only_policy_evaluation": False,
        "physics_parameter_sweep": False,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("PHASE2_C1_DAGGER_DATASET", summary, flush=True)
finally:
    env.close()
    app.close()
