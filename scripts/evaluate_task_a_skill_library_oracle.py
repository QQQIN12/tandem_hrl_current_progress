"""Diagnostic lower-bound for the frozen Task-A Skill Library.

This evaluator deliberately uses privileged route position to select a frozen
Skill.  It is not an HRL solution and must never be used as the final policy;
its only purpose is to prove that the lower Skill Library can traverse the
course before PPO is asked to learn Task/Skill selection and termination.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task", default="TANDEM-HRL-ATEC-TaskA-OfficialB2W-Learned-Eval-v0"
)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=40000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--yaw_threshold", type=float, default=0.15)
parser.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401


def yaw_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(dim=1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
base = env.unwrapped
robot = base.scene["robot"]

try:
    env.reset()
    n = base.num_envs
    device = base.device
    action_dim = int(base.action_manager.action.shape[1])
    num_skills = int(cfg.actions.hierarchy.num_skill_options)
    if num_skills != 7 or action_dim != 17:
        raise RuntimeError(
            f"split-stairs oracle requires 7 Skills/17 actions, got {num_skills}/{action_dim}"
        )
    wheel_ids, _ = robot.find_joints(
        ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
        preserve_order=True,
    )
    active = torch.ones(n, dtype=torch.bool, device=device)
    succeeded = torch.zeros_like(active)
    failed = torch.zeros_like(active)
    end_step = torch.full((n,), int(args.steps), dtype=torch.long, device=device)
    max_x = robot.data.root_pos_w[:, 0].clone()
    max_tilt = torch.zeros(n, device=device)
    max_wheel = torch.zeros(n, device=device)
    skill_counts = torch.zeros((n, num_skills), dtype=torch.long, device=device)
    reasons = [set() for _ in range(n)]

    for step in range(int(args.steps)):
        before = active.clone()
        x = robot.data.root_pos_w[:, 0]
        yaw = yaw_from_quat_wxyz(robot.data.root_quat_w)
        # TASK_A_TERRAIN_CFG uses 15 consecutive 20 m rows spanning about
        # -150..150 m.  This privileged mapping is diagnostic only.
        row = torch.floor((x + 150.0) / 20.0).to(torch.long).clamp(0, 14)
        skill = torch.ones(n, dtype=torch.long, device=device)
        skill = torch.where((row >= 6) & (row <= 9), 2, skill)
        skill = torch.where((row == 10) | (row == 12), 5, skill)
        skill = torch.where((row == 11) | (row == 13), 6, skill)
        turn = yaw.abs() > float(args.yaw_threshold)
        # Reward contract: negative route yaw selects Left (3), positive yaw
        # selects Right (4), so the option reduces absolute world-yaw error.
        turn_skill = torch.where(yaw < 0.0, 3, 4)
        skill = torch.where(turn, turn_skill, skill)
        task = torch.where(
            turn,
            torch.full_like(skill, 2),
            torch.where(
                (skill == 2) | (skill == 5) | (skill == 6),
                torch.ones_like(skill),
                torch.zeros_like(skill),
            ),
        )
        skill = torch.where(active, skill, torch.zeros_like(skill))
        task = torch.where(active, task, torch.full_like(task, 3))
        actions = torch.full((n, action_dim), -1.0, device=device)
        actions.scatter_(1, task.unsqueeze(1), 1.0)
        actions.scatter_(1, (4 + skill).unsqueeze(1), 1.0)
        actions[:, 4 + num_skills : -2] = 0.0
        actions[:, -2:] = 1.0
        with torch.inference_mode():
            _, _, dones, _ = env.step(actions)

        chosen = base.tandem_hrl_skill_id.to(torch.long)
        skill_counts += torch.nn.functional.one_hot(
            chosen, num_classes=num_skills
        ).to(torch.long) * before.unsqueeze(1)
        max_x[before] = torch.maximum(max_x[before], robot.data.root_pos_w[before, 0])
        tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        max_tilt[before] = torch.maximum(max_tilt[before], tilt[before])
        wheel = robot.data.joint_vel[:, wheel_ids].abs().amax(dim=1)
        max_wheel[before] = torch.maximum(max_wheel[before], wheel[before])

        newly_done = before & dones.bool()
        if bool(newly_done.any().item()):
            reached = base.termination_manager.get_term("reached").bool()
            succeeded |= newly_done & reached
            failed |= newly_done & ~reached
            end_step[newly_done] = step + 1
            for idx in torch.nonzero(newly_done, as_tuple=False).flatten().tolist():
                for name in ("reached", "bad_contact", "tilt", "time_out"):
                    if bool(base.termination_manager.get_term(name)[idx].item()):
                        reasons[idx].add(name)
            active &= ~newly_done
        if (step + 1) % 5000 == 0:
            print(
                "TASK_A_SKILL_LIBRARY_ORACLE_PROGRESS "
                f"step={step + 1} active={int(active.sum())} "
                f"max_x_min={float(max_x.min()):.3f}",
                flush=True,
            )
        if not bool(active.any().item()):
            break

    rows = []
    for idx in range(n):
        rows.append(
            {
                "env": idx,
                "succeeded": bool(succeeded[idx].item()),
                "failed": bool(failed[idx].item()),
                "reason": "+".join(sorted(reasons[idx])) if reasons[idx] else "step_limit",
                "steps": int(end_step[idx].item()),
                "max_x_m": float(max_x[idx].item()),
                "max_tilt_rad": float(max_tilt[idx].item()),
                "max_wheel_radps": float(max_wheel[idx].item()),
                "skill_counts": skill_counts[idx].cpu().tolist(),
            }
        )
    payload = {
        "schema_version": 1,
        "diagnostic_only": True,
        "not_an_hrl_solution": True,
        "seed": int(args.seed),
        "summary": {
            "success": int(succeeded.sum().item()),
            "total": n,
            "failed": int(failed.sum().item()),
            "active_at_step_limit": int(active.sum().item()),
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("TASK_A_SKILL_LIBRARY_ORACLE " + json.dumps(payload["summary"]), flush=True)
    print(f"REPORT {args.out.resolve()}", flush=True)
finally:
    env.close()
    app.close()
