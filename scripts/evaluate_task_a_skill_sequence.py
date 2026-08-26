"""Qualification probe for Task-A Skill transitions on the accepted B2-W bank.

The probe deliberately drives the 16-D hierarchy action interface instead of
calling lower actors directly: rough-forward -> left/right align ->
rough-forward -> hold.  Half of the environments turn left and half right.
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
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=17)
parser.add_argument("--forward_steps", type=int, default=100)
parser.add_argument("--turn_steps", type=int, default=100)
parser.add_argument("--post_forward_steps", type=int, default=100)
parser.add_argument("--hold_steps", type=int, default=100)
parser.add_argument(
    "--diagnostic_wheel_actuator_damping",
    type=float,
    default=None,
    help="A/B-only wheel damping override for whole Skill-library regression.",
)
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


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def option_action(
    num_envs: int, device: torch.device, task_ids: torch.Tensor, skill_ids: torch.Tensor
) -> torch.Tensor:
    action_dim = 17
    action = torch.full((num_envs, action_dim), -1.0, device=device)
    action.scatter_(1, task_ids.unsqueeze(1), 1.0)
    action.scatter_(1, (4 + skill_ids).unsqueeze(1), 1.0)
    # Explicit learned-option termination proposals.  Dwell constraints in the
    # actual hierarchy action term still govern when a transition may occur.
    action[:, -2:] = 1.0
    return action


if args.num_envs < 2 or args.num_envs % 2:
    raise ValueError("--num_envs must be an even integer >= 2")

cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
if args.diagnostic_wheel_actuator_damping is not None:
    damping = float(args.diagnostic_wheel_actuator_damping)
    if damping <= 0.0:
        raise ValueError("diagnostic wheel actuator damping must be positive")
    cfg.scene.robot.actuators["wheels"].damping = damping
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
cfg.events.reset_root.params["pose_range"] = {
    "x": (-1.05, -0.95),
    "y": (-0.08, 0.08),
    "roll": (-0.03, 0.03),
    "pitch": (-0.03, 0.03),
    "yaw": (-0.12, 0.12),
}
cfg.events.reset_root.params["velocity_range"] = {
    "x": (-0.04, 0.04),
    "y": (-0.04, 0.04),
    "z": (-0.02, 0.02),
    "roll": (-0.04, 0.04),
    "pitch": (-0.04, 0.04),
    "yaw": (-0.04, 0.04),
}
cfg.events.reset_joints.params["position_range"] = (-0.01, 0.01)

raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
base = env.unwrapped
robot = base.scene["robot"]

try:
    env.reset()
    n = base.num_envs
    device = base.device
    half = n // 2
    direction = torch.ones(n, device=device)
    direction[half:] = -1.0
    turn_skill = torch.where(
        direction > 0,
        torch.full((n,), 3, device=device, dtype=torch.long),
        torch.full((n,), 4, device=device, dtype=torch.long),
    )
    drive_task = torch.zeros(n, device=device, dtype=torch.long)
    align_task = torch.full((n,), 2, device=device, dtype=torch.long)
    hold_task = torch.full((n,), 3, device=device, dtype=torch.long)
    drive_skill = torch.ones(n, device=device, dtype=torch.long)
    hold_skill = torch.zeros(n, device=device, dtype=torch.long)

    wheel_ids = []
    for names in (
        ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"],
        ["FL_foot_wheel_joint", "FR_foot_wheel_joint", "RL_foot_wheel_joint", "RR_foot_wheel_joint"],
    ):
        try:
            ids, _ = robot.find_joints(names, preserve_order=True)
        except ValueError:
            continue
        if len(ids) == 4:
            wheel_ids = ids
            break
    if len(wheel_ids) != 4:
        raise RuntimeError("Could not resolve four B2-W wheel joints")

    start_pos = robot.data.root_pos_w[:, :2].clone()
    start_yaw = yaw_from_quat_wxyz(robot.data.root_quat_w).clone()
    failed = torch.zeros(n, device=device, dtype=torch.bool)
    max_tilt = torch.zeros(n, device=device)
    max_wheel = torch.zeros(n, device=device)
    reasons = [set() for _ in range(n)]

    segment_metrics: dict[str, dict[str, torch.Tensor]] = {}

    def run_segment(
        name: str, task_ids: torch.Tensor, skill_ids: torch.Tensor, steps: int
    ) -> None:
        actions = option_action(n, device, task_ids, skill_ids)
        measured_peak = torch.zeros(n, device=device)
        target_peak = torch.zeros(n, device=device)
        reset_count = torch.zeros(n, device=device)
        skill_match_count = torch.zeros(n, device=device)
        task_match_count = torch.zeros(n, device=device)
        turn_adapter_count = torch.zeros(n, device=device)
        selected_raw_peak = torch.zeros(n, device=device)
        selected_clip_peak = torch.zeros(n, device=device)
        for _ in range(int(steps)):
            with torch.inference_mode():
                _, _, dones, _ = env.step(actions)
            gravity = robot.data.projected_gravity_b
            tilt = torch.acos((-gravity[:, 2]).clamp(-1.0, 1.0))
            max_tilt.copy_(torch.maximum(max_tilt, tilt))
            max_wheel.copy_(
                torch.maximum(
                    max_wheel, robot.data.joint_vel[:, wheel_ids].abs().amax(dim=1)
                )
            )
            measured_peak.copy_(
                torch.maximum(
                    measured_peak,
                    robot.data.joint_vel[:, wheel_ids].abs().amax(dim=1),
                )
            )
            target = getattr(base, "tandem_hrl_wheel_velocity_target", None)
            if torch.is_tensor(target):
                target_peak.copy_(torch.maximum(target_peak, target.abs().amax(dim=1)))
            reset = getattr(base, "tandem_hrl_skill_switch_history_reset", None)
            if torch.is_tensor(reset):
                reset_count.add_(reset)
            actual_skill = getattr(base, "tandem_hrl_skill_id", None)
            if torch.is_tensor(actual_skill):
                skill_match_count.add_((actual_skill == skill_ids).float())
            actual_task = getattr(base, "tandem_hrl_task_id", None)
            if torch.is_tensor(actual_task):
                task_match_count.add_((actual_task == task_ids).float())
            left_active = getattr(
                base, "tandem_hrl_left_turn_command_adapter_active", None
            )
            right_active = getattr(
                base, "tandem_hrl_right_turn_command_adapter_active", None
            )
            if torch.is_tensor(left_active) and torch.is_tensor(right_active):
                turn_adapter_count.add_(torch.maximum(left_active, right_active))
            raw_peak = getattr(base, "tandem_hrl_raw_skill_action_max", None)
            if torch.is_tensor(raw_peak):
                selected_raw_peak.copy_(torch.maximum(selected_raw_peak, raw_peak))
            clip_peak = getattr(
                base, "tandem_hrl_skill_action_clipped_fraction", None
            )
            if torch.is_tensor(clip_peak):
                selected_clip_peak.copy_(torch.maximum(selected_clip_peak, clip_peak))
            done_ids = torch.nonzero(dones, as_tuple=False).flatten().tolist()
            for idx in done_ids:
                for name in ("reached", "bad_contact", "tilt", "time_out"):
                    try:
                        active = base.termination_manager.get_term(name)
                    except KeyError:
                        continue
                    if bool(active[idx].item()):
                        reasons[idx].add(name)
                if not reasons[idx]:
                    reasons[idx].add("unknown")
            failed.logical_or_(dones)
        segment_metrics[name] = {
            "measured_wheel_peak_radps": measured_peak.clone(),
            "target_wheel_peak_radps": target_peak.clone(),
            "history_reset_count": reset_count.clone(),
            "skill_match_fraction": skill_match_count / max(int(steps), 1),
            "task_match_fraction": task_match_count / max(int(steps), 1),
            "turn_adapter_active_fraction": turn_adapter_count / max(int(steps), 1),
            "selected_raw_action_peak": selected_raw_peak.clone(),
            "selected_clipped_fraction_peak": selected_clip_peak.clone(),
        }

    run_segment("forward", drive_task, drive_skill, args.forward_steps)
    preturn_pos = robot.data.root_pos_w[:, :2].clone()
    preturn_yaw = yaw_from_quat_wxyz(robot.data.root_quat_w).clone()
    run_segment("turn", align_task, turn_skill, args.turn_steps)
    postturn_pos = robot.data.root_pos_w[:, :2].clone()
    postturn_yaw = yaw_from_quat_wxyz(robot.data.root_quat_w).clone()
    run_segment("post_forward", drive_task, drive_skill, args.post_forward_steps)
    prehold_pos = robot.data.root_pos_w[:, :2].clone()
    run_segment("hold", hold_task, hold_skill, args.hold_steps)

    end_pos = robot.data.root_pos_w[:, :2].clone()
    signed_yaw = direction * wrap_angle(postturn_yaw - preturn_yaw)
    turn_displacement = torch.linalg.vector_norm(postturn_pos - preturn_pos, dim=1)
    first_progress = torch.linalg.vector_norm(preturn_pos - start_pos, dim=1)
    post_vec = prehold_pos - postturn_pos
    heading = torch.stack((torch.cos(postturn_yaw), torch.sin(postturn_yaw)), dim=1)
    post_heading_progress = (post_vec * heading).sum(dim=1)
    hold_displacement = torch.linalg.vector_norm(end_pos - prehold_pos, dim=1)
    final_speed = torch.linalg.vector_norm(robot.data.root_lin_vel_b[:, :2], dim=1)
    final_yaw_rate = robot.data.root_ang_vel_b[:, 2].abs()

    passed = (
        ~failed
        & (first_progress >= 0.35)
        & (signed_yaw >= 0.30)
        & (turn_displacement <= 0.55)
        & (post_heading_progress >= 0.25)
        & (hold_displacement <= 0.30)
        & (final_speed <= 0.25)
        & (final_yaw_rate <= 0.20)
        & (max_tilt <= 0.35)
    )

    rows = []
    for i in range(n):
        rows.append(
            {
                "env": i,
                "direction": "left" if i < half else "right",
                "passed": bool(passed[i].item()),
                "termination": "+".join(sorted(reasons[i])) if reasons[i] else "none",
                "first_progress_m": float(first_progress[i].item()),
                "signed_turn_yaw_rad": float(signed_yaw[i].item()),
                "turn_displacement_m": float(turn_displacement[i].item()),
                "post_heading_progress_m": float(post_heading_progress[i].item()),
                "hold_displacement_m": float(hold_displacement[i].item()),
                "final_speed_mps": float(final_speed[i].item()),
                "final_abs_yaw_rate_radps": float(final_yaw_rate[i].item()),
                "max_tilt_rad": float(max_tilt[i].item()),
                "max_abs_wheel_radps": float(max_wheel[i].item()),
                "start_yaw_rad": float(start_yaw[i].item()),
                "segments": {
                    name: {
                        metric: float(values[i].item())
                        for metric, values in metrics.items()
                    }
                    for name, metrics in segment_metrics.items()
                },
            }
        )
    payload = {
        "schema_version": 1,
        "seed": int(args.seed),
        "task": args.task,
        "sequence": ["rough_forward", "align_left_or_right", "rough_forward", "hold"],
        "control_dt_s": float(cfg.sim.dt * cfg.decimation),
        "steps": {
            "forward": int(args.forward_steps),
            "turn": int(args.turn_steps),
            "post_forward": int(args.post_forward_steps),
            "hold": int(args.hold_steps),
        },
        "pass_criteria": {
            "no_termination": True,
            "first_progress_m_min": 0.35,
            "signed_turn_yaw_rad_min": 0.30,
            "turn_displacement_m_max": 0.55,
            "post_heading_progress_m_min": 0.25,
            "hold_displacement_m_max": 0.30,
            "final_speed_mps_max": 0.25,
            "final_abs_yaw_rate_radps_max": 0.20,
            "max_tilt_rad_max": 0.35,
            "wheel_speed": "reported_only_pending_hardware_limit",
        },
        "summary": {
            "left_pass": int(passed[:half].sum().item()),
            "left_total": half,
            "right_pass": int(passed[half:].sum().item()),
            "right_total": half,
            "overall_pass": int(passed.sum().item()),
            "overall_total": n,
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("TASK_A_SKILL_SEQUENCE " + json.dumps(payload["summary"]), flush=True)
    print(f"REPORT {args.out.resolve()}", flush=True)
finally:
    env.close()
    app.close()
