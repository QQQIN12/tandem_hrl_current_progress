"""Seeded command-to-skill regression through the frozen BASE_V2 adapter.

This is an integration test, not a PPO training run.  The 20-D upper action is
zeroed so task/arm outputs stay frozen while the TANDEM-HRL command term drives
the already validated lower executor.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument("--release_steps", type=int, default=120)
parser.add_argument("--settle_steps", type=int, default=0)
parser.add_argument("--reanchor_reference", action="store_true")
parser.add_argument("--only_scenario", type=str, default="")
parser.add_argument("--disable_base_feedback", action="store_true")
parser.add_argument("--use_lower_actuator_envelope", action="store_true")
parser.add_argument("--use_lower_all_positive_wheel_signs", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from quadruped_arm.tasks.manager_based.TANDEM_HRL.locomotion_skill_env_cfg import (  # noqa: E402
    TANDEMLocomotionSkillEnvCfg,
)


def _command_tensor(env):
    term = env.command_manager.get_term("locomotion")
    command = getattr(term, "_command", None)
    if not torch.is_tensor(command):
        command = getattr(term, "vel_command_b", None)
    if not torch.is_tensor(command) or command.shape[-1] != 3:
        raise RuntimeError("locomotion command tensor is not a 3-D tensor")
    return term, command


def _set_command(env, value):
    term, command = _command_tensor(env)
    command[:] = command.new_tensor(value).view(1, 3)
    tau_up = getattr(term, "tau_up_packet", None)
    if torch.is_tensor(tau_up) and tau_up.shape[-1] >= 14:
        tau_up[:, 12] = command[:, 0]
        tau_up[:, 13] = command[:, 2]
    hierarchy_context = getattr(term, "hierarchy_context", None)
    if torch.is_tensor(hierarchy_context) and hierarchy_context.shape[-1] >= 11:
        hierarchy_context[:, 9] = command[:, 0]
        hierarchy_context[:, 10] = command[:, 2]


def _tilt_from_quat_wxyz(quat):
    # IsaacLab's root quaternion is wxyz; this is the body-up z component.
    _, x, y, _ = quat.unbind(dim=-1)
    up_z = (1.0 - 2.0 * (x * x + y * y)).clamp(-1.0, 1.0)
    return torch.acos(up_z)


def _run_scenario(
    env, actions, wheel_ids, name, command, steps, release_steps, settle_steps
):
    env.reset()
    for _ in range(int(settle_steps)):
        _set_command(env, (0.0, 0.0, 0.0))
        env.step(actions)
    if args.reanchor_reference:
        term = env.action_manager.get_term("leg_pos")
        if getattr(term, "_wbc", None) is None:
            raise RuntimeError("WBC was not initialized during settle")
        term._wbc.reset_reference()
    _set_command(env, command)
    robot = env.scene["robot"]
    start_pos = robot.data.root_pos_w[:, :2].detach().clone()
    release_pos = None
    max_actual = torch.zeros(env.num_envs, device=env.device)
    max_target = torch.zeros(env.num_envs, device=env.device)
    max_clip = torch.zeros(env.num_envs, device=env.device)
    max_tilt = torch.zeros(env.num_envs, device=env.device)
    safety_rows = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    heading_integral = torch.zeros(env.num_envs, device=env.device)
    vx_trace = []
    wz_trace = []
    actual_trace = []
    joint_target_trace = []
    total_steps = int(steps)
    if name == "stop_release":
        total_steps = int(steps) + int(release_steps)

    for step in range(total_steps):
        current = command
        if name == "stop_release" and step >= int(steps):
            if release_pos is None:
                release_pos = robot.data.root_pos_w[:, :2].detach().clone()
            current = (0.0, 0.0, 0.0)
        _set_command(env, current)
        _, _, terminated, truncated, _ = env.step(actions)
        actual = robot.data.joint_vel[:, wheel_ids]
        target = env.tandem_base_wheel_target
        clip = env.tandem_base_command_clip_magnitude
        max_actual = torch.maximum(max_actual, actual.abs().amax(dim=1))
        max_target = torch.maximum(max_target, target.abs().amax(dim=1))
        max_clip = torch.maximum(max_clip, clip)
        max_tilt = torch.maximum(max_tilt, _tilt_from_quat_wxyz(robot.data.root_quat_w))
        safety_rows += (terminated | truncated).to(dtype=torch.long)
        heading_integral += robot.data.root_ang_vel_b[:, 2] * float(env.step_dt)
        vx_trace.append(robot.data.root_lin_vel_b[:, 0].detach().clone())
        wz_trace.append(robot.data.root_ang_vel_b[:, 2].detach().clone())
        actual_trace.append(actual.detach().clone())
        joint_target_trace.append(
            env.tandem_base_joint_velocity_target.detach().clone()
        )

    final_pos = robot.data.root_pos_w[:, :2].detach().clone()
    displacement = (final_pos - start_pos).norm(dim=1)
    post_release_drift = torch.zeros(env.num_envs, device=env.device)
    if release_pos is not None:
        post_release_drift = (final_pos - release_pos).norm(dim=1)

    vx = torch.stack(vx_trace)
    wz = torch.stack(wz_trace)
    actual_all = torch.stack(actual_trace)
    joint_target_all = torch.stack(joint_target_trace)
    tail = min(30, vx.shape[0])
    tail_vx = vx[-tail:].abs().mean(dim=(0, 1))
    tail_wz = wz[-tail:].abs().mean(dim=(0, 1))
    tail_signed_wz = wz[-tail:].mean(dim=(0, 1))
    over3 = (actual_all.abs().amax(dim=-1) > 3.0).sum(dim=0)
    peak_per_env, peak_step = actual_all.abs().amax(dim=-1).max(dim=0)
    warmup_start = min(30, actual_all.shape[0])
    post_warmup_max = actual_all[warmup_start:].abs().amax(dim=(0, 2))

    print(
        "TANDEM_HRL_COMMAND_REGRESSION "
        f"scenario={name} command={command} settle_steps={settle_steps} "
        f"reanchor_reference={int(args.reanchor_reference)} "
        f"steps={total_steps} status=0 "
        f"safety_rows={int(safety_rows.sum().item())} "
        f"max_actual_wheel={float(max_actual.max().item()):.6f} "
        f"max_target={float(max_target.max().item()):.6f} "
        f"max_tilt={float(max_tilt.max().item()):.6f} "
        f"tail_abs_vx={float(tail_vx.item()):.6f} "
        f"tail_abs_wz={float(tail_wz.item()):.6f} "
        f"tail_signed_wz={float(tail_signed_wz.item()):.6f} "
        f"heading_integral_min={float(heading_integral.min().item()):.6f} "
        f"heading_integral_max={float(heading_integral.max().item()):.6f} "
        f"max_actual_after30={float(post_warmup_max.max().item()):.6f} "
        f"max_over3_samples={int(over3.max().item())}",
        flush=True,
    )
    for env_id in range(env.num_envs):
        print(
            "TANDEM_HRL_COMMAND_REGRESSION_ENV "
            f"scenario={name} env={env_id} "
            f"displacement={displacement[env_id].item():.6f} "
            f"post_release_drift={post_release_drift[env_id].item():.6f} "
            f"heading_integral={heading_integral[env_id].item():.6f} "
            f"max_actual_wheel={max_actual[env_id].item():.6f} "
            f"max_target={max_target[env_id].item():.6f} "
            f"peak_step={int(peak_step[env_id].item())} "
            f"max_actual_after30={post_warmup_max[env_id].item():.6f} "
            f"peak_actual={actual_all[peak_step[env_id], env_id].tolist()} "
            f"peak_joint_target={joint_target_all[peak_step[env_id], env_id].tolist()} "
            f"max_clip={max_clip[env_id].item():.6f} "
            f"max_tilt={max_tilt[env_id].item():.6f} "
            f"over3_samples={int(over3[env_id].item())} "
            f"safety_rows={int(safety_rows[env_id].item())}",
            flush=True,
        )


cfg = TANDEMLocomotionSkillEnvCfg()
cfg.seed = 42
if args.use_lower_actuator_envelope:
    # Reuse the already validated PhysicalSafeLower contract for this A/B.
    # This is not a new sweep: it checks whether TANDEM-HRL accidentally runs
    # the frozen command adapter with a different actuator envelope.
    cfg.scene.robot.actuators["wheels"].effort_limit_sim = 8.0
    cfg.scene.robot.actuators["wheels"].velocity_limit_sim = 4.0
    cfg.scene.robot.actuators["wheels"].damping = 6.0
    cfg.scene.robot.actuators["M107-24-2"].stiffness = 300.0
    cfg.scene.robot.actuators["M107-24-2"].damping = 10.0
    cfg.scene.robot.actuators["2"].stiffness = 300.0
    cfg.scene.robot.actuators["2"].damping = 10.0
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
env = ManagerBasedRLEnv(cfg)

try:
    if args.disable_base_feedback:
        term = env.action_manager.get_term("leg_pos")
        if getattr(term, "_frozen_base_adapter", None) is None:
            raise RuntimeError("frozen BASE_V2 adapter is unavailable")
        term._frozen_base_adapter.vx_feedback_gain = 0.0
        term._frozen_base_adapter.wz_feedback_gain = 0.0
        print(
            "TANDEM_HRL_COMMAND_REGRESSION_MARKER base_feedback=disabled",
            flush=True,
        )
    if args.use_lower_all_positive_wheel_signs:
        term = env.action_manager.get_term("leg_pos")
        term._wheel_dir_signs[:] = term._wheel_dir_signs.new_tensor(
            (1.0, 1.0, 1.0, 1.0)
        )
        print(
            "TANDEM_HRL_COMMAND_REGRESSION_MARKER wheel_signs=(1,1,1,1)",
            flush=True,
        )
    env.reset()
    actions = torch.zeros(
        env.num_envs,
        env.action_manager.total_action_dim,
        device=env.device,
    )
    wheel_ids, wheel_names = env.scene["robot"].find_joints(
        cfg.actions.leg_pos.wheel_joint_names, preserve_order=True
    )
    print(
        f"TANDEM_HRL_COMMAND_REGRESSION_WHEEL_MAPPING ids={wheel_ids} "
        f"names={wheel_names} signs={cfg.actions.leg_pos.wheel_dir_signs} "
        f"lower_actuator_envelope={int(args.use_lower_actuator_envelope)}",
        flush=True,
    )
    scenarios = (
        ("stand", (0.0, 0.0, 0.0)),
        ("forward", (0.25, 0.0, 0.0)),
        ("turn_plus", (0.25, 0.0, 0.10)),
        ("turn_minus", (0.25, 0.0, -0.10)),
        ("stop_release", (0.25, 0.0, 0.0)),
    )
    if args.only_scenario:
        scenarios = tuple(
            item for item in scenarios if item[0] == args.only_scenario
        )
        if not scenarios:
            raise ValueError(f"unknown scenario: {args.only_scenario}")
    for name, command in scenarios:
        _run_scenario(
            env,
            actions,
            wheel_ids,
            name,
            command,
            args.steps,
            args.release_steps,
            args.settle_steps,
        )
finally:
    env.close()
    app.close()
