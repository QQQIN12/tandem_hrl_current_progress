"""Fixed-seed learned Forward-to-Hold transition gate on nominal flat ground."""

import argparse
import copy
import csv
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--forward_checkpoint", type=Path, required=True)
parser.add_argument("--hold_checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--forward_steps", type=int, default=150)
parser.add_argument("--hold_steps", type=int, default=150)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out_csv", type=Path, required=True)
parser.add_argument("--out_json", type=Path, required=True)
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


def yaw_from_quat_wxyz(quat):
    return torch.atan2(
        2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
        1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
    )


cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.seed = int(args.seed)
for event_name in (
    "logic_randomize_material",
    "logic_randomize_base_mass",
    "logic_randomize_other_mass",
    "logic_randomize_com",
    "logic_external_wrench",
    "logic_randomize_gains",
    "logic_push",
):
    if hasattr(cfg.events, event_name):
        setattr(cfg.events, event_name, None)
total_steps = int(args.forward_steps) + int(args.hold_steps)
cfg.episode_length_s = max(
    float(cfg.episode_length_s),
    total_steps * float(cfg.decimation) * float(cfg.sim.dt) + 1.0,
)

raw = gym.make(args.task, cfg=cfg)
env = RslRlVecEnvWrapper(raw, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
runner.load(str(args.forward_checkpoint.resolve()), load_optimizer=False)
forward_policy_nn = runner.alg.policy
forward_policy_nn.eval()
hold_policy_nn = copy.deepcopy(forward_policy_nn)
hold_payload = torch.load(args.hold_checkpoint.resolve(), map_location="cpu", weights_only=False)
hold_state = hold_payload.get("model_state_dict", hold_payload)
target = hold_policy_nn.state_dict()
missing = sorted(set(target) - set(hold_state))
extra = sorted(set(hold_state) - set(target))
mismatched = sorted(
    key for key in set(target) & set(hold_state) if target[key].shape != hold_state[key].shape
)
if missing or extra or mismatched:
    raise RuntimeError(
        "Hold checkpoint contract mismatch: "
        f"missing={missing}, extra={extra}, mismatched={mismatched}"
    )
hold_policy_nn.load_state_dict(hold_state, strict=True)
hold_policy_nn.eval()

base = env.unwrapped
robot = base.scene["robot"]
wheel_ids, wheel_names = robot.find_joints(
    list(cfg.actions.wheel_vel.joint_names), preserve_order=True
)
if len(wheel_ids) != 4:
    raise RuntimeError(f"Expected four wheels, got {wheel_names}")
obs, _ = env.reset()
command_term = base.command_manager.get_term("locomotion")
command = getattr(command_term, "vel_command_b", None)
if not torch.is_tensor(command) or tuple(command.shape) != (base.num_envs, 3):
    raise RuntimeError("locomotion command tensor is unavailable")

initial_pos = robot.data.root_pos_w[:, :2].clone()
alive = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
failed = torch.zeros_like(alive)
failure_stage = torch.full((base.num_envs,), -1, dtype=torch.long, device=base.device)
failure_step = torch.full((base.num_envs,), -1, dtype=torch.long, device=base.device)
forward_vx = torch.full(
    (base.num_envs, int(args.forward_steps)), float("nan"), device=base.device
)

try:
    for step in range(int(args.forward_steps)):
        command.zero_()
        command[:, 0] = 0.4
        standing = getattr(command_term, "is_standing_env", None)
        if torch.is_tensor(standing):
            standing[:] = False
        before = alive.clone()
        with torch.inference_mode():
            obs = env.get_observations()
            action = forward_policy_nn.act_inference(obs)
            obs, _, dones, _ = env.step(action)
            forward_policy_nn.reset(dones)
            hold_policy_nn.reset(dones)
        survived = before & ~dones.bool()
        forward_vx[survived, step] = robot.data.root_lin_vel_b[survived, 0]
        newly_done = before & dones.bool()
        failed |= newly_done
        failure_stage[newly_done] = 0
        failure_step[newly_done] = step + 1
        alive &= ~newly_done

    transition_pos = robot.data.root_pos_w[:, :2].clone()
    transition_yaw = yaw_from_quat_wxyz(robot.data.root_quat_w).clone()
    max_hold_displacement = torch.zeros(base.num_envs, device=base.device)
    max_hold_lateral = torch.zeros(base.num_envs, device=base.device)
    max_hold_yaw = torch.zeros(base.num_envs, device=base.device)
    max_hold_tilt = torch.zeros(base.num_envs, device=base.device)
    hold_speed = torch.full(
        (base.num_envs, int(args.hold_steps)), float("nan"), device=base.device
    )
    wheel_samples = torch.full(
        (base.num_envs, int(args.hold_steps), 4), float("nan"), device=base.device
    )
    below_counter = torch.zeros(base.num_envs, dtype=torch.long, device=base.device)
    stop_latency_steps = torch.full(
        (base.num_envs,), -1, dtype=torch.long, device=base.device
    )

    for step in range(int(args.hold_steps)):
        command.zero_()
        standing = getattr(command_term, "is_standing_env", None)
        if torch.is_tensor(standing):
            standing[:] = True
        before = alive.clone()
        with torch.inference_mode():
            obs = env.get_observations()
            action = hold_policy_nn.act_inference(obs)
            obs, _, dones, _ = env.step(action)
            forward_policy_nn.reset(dones)
            hold_policy_nn.reset(dones)
        survived = before & ~dones.bool()
        planar_speed = torch.linalg.vector_norm(robot.data.root_lin_vel_b[:, :2], dim=1)
        hold_speed[survived, step] = planar_speed[survived]
        wheel_samples[survived, step] = robot.data.joint_vel[survived][:, wheel_ids].abs()
        delta = robot.data.root_pos_w[:, :2] - transition_pos
        displacement = torch.linalg.vector_norm(delta, dim=1)
        yaw_delta = torch.atan2(
            torch.sin(yaw_from_quat_wxyz(robot.data.root_quat_w) - transition_yaw),
            torch.cos(yaw_from_quat_wxyz(robot.data.root_quat_w) - transition_yaw),
        ).abs()
        tilt = torch.asin(
            torch.linalg.vector_norm(robot.data.projected_gravity_b[:, :2], dim=1).clamp(0.0, 1.0)
        )
        max_hold_displacement[survived] = torch.maximum(
            max_hold_displacement[survived], displacement[survived]
        )
        max_hold_lateral[survived] = torch.maximum(
            max_hold_lateral[survived], delta[survived, 1].abs()
        )
        max_hold_yaw[survived] = torch.maximum(max_hold_yaw[survived], yaw_delta[survived])
        max_hold_tilt[survived] = torch.maximum(max_hold_tilt[survived], tilt[survived])
        below = survived & (planar_speed <= 0.05)
        below_counter = torch.where(below, below_counter + 1, torch.zeros_like(below_counter))
        newly_stopped = alive & (stop_latency_steps < 0) & (below_counter >= 10)
        stop_latency_steps[newly_stopped] = step - 8
        newly_done = before & dones.bool()
        failed |= newly_done
        failure_stage[newly_done] = 1
        failure_step[newly_done] = step + 1
        alive &= ~newly_done

    final_pos = robot.data.root_pos_w[:, :2].clone()
    final_speed = torch.nanmean(hold_speed[:, -10:], dim=1)
    forward_mean_vx = torch.nanmean(forward_vx[:, -25:], dim=1)
    forward_displacement = transition_pos[:, 0] - initial_pos[:, 0]
    hold_net_displacement = torch.linalg.vector_norm(final_pos - transition_pos, dim=1)
    wheel_flat = wheel_samples.reshape(base.num_envs, -1)
    wheel_p99 = torch.nanquantile(wheel_flat, 0.99, dim=1)
    wheel_peak = torch.nan_to_num(wheel_flat, nan=0.0).amax(dim=1)
    stop_latency_s = stop_latency_steps.float() * float(cfg.decimation) * float(cfg.sim.dt)
    gate = (
        ~failed
        & (forward_mean_vx >= 0.25)
        & (forward_displacement >= 0.80)
        & (stop_latency_steps >= 0)
        & (stop_latency_s <= 1.0)
        & (final_speed <= 0.05)
        & (hold_net_displacement <= 0.30)
        & (max_hold_lateral <= 0.20)
        & (max_hold_yaw <= 0.20)
        & (max_hold_tilt <= 0.35)
        & (wheel_p99 <= 12.0)
    )
    rows = []
    for env_id in range(base.num_envs):
        rows.append(
            {
                "seed": int(args.seed),
                "env_id": env_id,
                "failed": int(failed[env_id].item()),
                "failure_stage": int(failure_stage[env_id].item()),
                "failure_step": int(failure_step[env_id].item()),
                "forward_mean_vx_last25_mps": float(forward_mean_vx[env_id].item()),
                "forward_displacement_m": float(forward_displacement[env_id].item()),
                "stop_latency_s": float(stop_latency_s[env_id].item()),
                "final_planar_speed_mps": float(final_speed[env_id].item()),
                "hold_net_displacement_m": float(hold_net_displacement[env_id].item()),
                "hold_max_displacement_m": float(max_hold_displacement[env_id].item()),
                "hold_max_lateral_m": float(max_hold_lateral[env_id].item()),
                "hold_max_yaw_rad": float(max_hold_yaw[env_id].item()),
                "hold_max_tilt_rad": float(max_hold_tilt[env_id].item()),
                "hold_wheel_p99_radps": float(wheel_p99[env_id].item()),
                "hold_wheel_peak_radps": float(wheel_peak[env_id].item()),
                "pass": int(gate[env_id].item()),
            }
        )
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "schema": "tandem.task_a.unified_forward_to_hold_eval.v1",
        "task": args.task,
        "forward_checkpoint": str(args.forward_checkpoint),
        "hold_checkpoint": str(args.hold_checkpoint),
        "scope": {
            "seed": int(args.seed), "num_envs": base.num_envs,
            "forward_steps": int(args.forward_steps), "hold_steps": int(args.hold_steps),
            "command_vx_mps": 0.4, "domain_randomization": False,
        },
        "gates": {
            "forward_mean_vx_last25_min_mps": 0.25,
            "forward_displacement_min_m": 0.80,
            "stop_sustained_steps_below_0p05": 10,
            "stop_latency_max_s": 1.0,
            "final_planar_speed_max_mps": 0.05,
            "hold_net_displacement_max_m": 0.30,
            "hold_max_lateral_m": 0.20,
            "hold_max_yaw_rad": 0.20,
            "hold_max_tilt_rad": 0.35,
            "hold_wheel_p99_max_radps": 12.0,
        },
        "results": {
            "pass": int(gate.sum().item()),
            "fail": int((~gate).sum().item()),
            "failures": int(failed.sum().item()),
            "total": base.num_envs,
            "forward_entry_pass": int(((forward_mean_vx >= 0.25) & (forward_displacement >= 0.80)).sum().item()),
            "sustained_stop_found": int((stop_latency_steps >= 0).sum().item()),
            "wheel_p99_pass": int((wheel_p99 <= 12.0).sum().item()),
        },
        "rows_csv": str(args.out_csv),
        "accepted": False,
        "interpretation_limit": "A fixed-seed nominal transition gate is necessary but not sufficient for Skill acceptance, learned upper termination, route success, robustness, or Task A completion.",
    }
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print("UNIFIED_FORWARD_TO_HOLD " + json.dumps(summary), flush=True)
finally:
    env.close()
    app.close()
