"""Fixed-command student-only evaluation for a learned 12-D PureLegSkill."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--task_id",
    type=str,
    default="TANDEM-HRL-ATEC-PureLegSkill-v0",
)
parser.add_argument("--scenario", choices=("stand", "forward", "turn"), required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--command_vx", type=float, default=0.25)
parser.add_argument("--command_wz", type=float, default=0.35)
parser.add_argument("--max_init_terrain_level", type=int, default=None)
parser.add_argument("--out_dir", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("ATEC_PURE_LEG_EVAL_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import quadruped_arm.tasks  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.agents.bounded_actor_critic import TANDEMBoundedMeanActorCritic  # noqa: E402,F401
from quadruped_arm.tasks.manager_based.TANDEM_HRL.mdp.observations import contact_loads  # noqa: E402
import rsl_rl.runners.on_policy_runner as rsl_on_policy_runner  # noqa: E402
setattr(rsl_on_policy_runner, "TANDEMBoundedMeanActorCritic", TANDEMBoundedMeanActorCritic)


def _set_command(env, value: tuple[float, float, float]) -> None:
    term = env.command_manager.get_term("locomotion")
    command = getattr(term, "vel_command_b", None)
    if not torch.is_tensor(command) or command.shape[-1] != 3:
        raise RuntimeError("locomotion command tensor is unavailable")
    command[:] = command.new_tensor(value).view(1, 3)


task_id = args.task_id
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
if args.max_init_terrain_level is not None:
    cfg.scene.terrain.max_init_terrain_level = int(args.max_init_terrain_level)
cfg.seed = int(args.seed)
cfg.sim.device = runner_cfg.device
cfg.log_dir = str(args.out_dir)
# Keep the evaluation inside one physical episode.  Landing exactly on an
# environment timeout resets root state before terminal metrics are sampled.
evaluation_horizon_s = (
    float(args.steps) * float(cfg.sim.dt) * float(cfg.decimation)
)
cfg.episode_length_s = max(float(cfg.episode_length_s), evaluation_horizon_s + 2.0)
manual_stage_success_params = None
if hasattr(cfg, "terminations"):
    stage_term_cfg = getattr(cfg.terminations, "first_step_success", None)
    if stage_term_cfg is not None:
        manual_stage_success_params = dict(stage_term_cfg.params)
        cfg.terminations.first_step_success = None

raw_env = gym.make(task_id, cfg=cfg)
env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
runner.load(str(args.checkpoint), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
base_env = env.unwrapped
robot = base_env.scene["robot"]
terrain_levels = getattr(base_env.scene.terrain, "terrain_levels", None)
if not torch.is_tensor(terrain_levels):
    terrain_levels = torch.full(
        (base_env.num_envs,), -1, device=base_env.device, dtype=torch.long
    )
terrain_types = getattr(base_env.scene.terrain, "terrain_types", None)
if not torch.is_tensor(terrain_types):
    terrain_types = torch.full(
        (base_env.num_envs,), -1, device=base_env.device, dtype=torch.long
    )
wheel_ids, _ = robot.find_joints(
    [
        "FL_foot_wheel_joint", "FR_foot_wheel_joint",
        "RL_foot_wheel_joint", "RR_foot_wheel_joint",
    ],
    preserve_order=True,
)
command = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (float(args.command_vx), 0.0, 0.0),
    "turn": (0.0, 0.0, float(args.command_wz)),
}[args.scenario]

try:
    obs = env.get_observations()
    _set_command(base_env, command)
    start_xy = robot.data.root_pos_w[:, :2].detach().clone()
    start_z = robot.data.root_pos_w[:, 2].detach().clone()
    height_hits = base_env.scene["height_scanner"].data.ray_hits_w[..., 2]
    env_origins = base_env.scene.env_origins
    print(
        "ATEC_SPAWN_DIAG "
        f"root_xyz={robot.data.root_pos_w[0].detach().cpu().tolist()} "
        f"env_origin={env_origins[0].detach().cpu().tolist()} "
        f"hit_z_min={float(torch.nan_to_num(height_hits[0], nan=1.0e9).min().item()):.6f} "
        f"hit_z_max={float(torch.nan_to_num(height_hits[0], nan=-1.0e9).max().item()):.6f}",
        flush=True,
    )

    termination_rows = torch.zeros(base_env.num_envs, dtype=torch.long, device=base_env.device)
    termination_names = list(base_env.termination_manager.active_terms)
    termination_term_rows = {
        name: torch.zeros_like(termination_rows) for name in termination_names
    }
    first_done_step = torch.full_like(termination_rows, -1)
    first_done_terms = {
        name: torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device)
        for name in termination_names
    }
    stage_success_seen = torch.zeros(
        base_env.num_envs, dtype=torch.bool, device=base_env.device
    )
    trial_active = torch.ones_like(stage_success_seen)
    max_tilt = torch.zeros(base_env.num_envs, device=base_env.device)
    max_wheel_speed = torch.zeros_like(max_tilt)
    max_height_gain = torch.zeros_like(max_tilt)
    max_abs_local_lateral_offset = torch.zeros_like(max_tilt)
    vx_sum = torch.zeros_like(max_tilt)
    vx_abs_error_sum = torch.zeros_like(max_tilt)
    wz_sum = torch.zeros_like(max_tilt)
    wz_abs_error_sum = torch.zeros_like(max_tilt)
    final_window_vx_sum = torch.zeros_like(max_tilt)
    final_window_wz_sum = torch.zeros_like(max_tilt)
    final_window_count = 0
    trace_rows = []

    for step in range(int(args.steps)):
        _set_command(base_env, command)
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
        done_mask = dones.to(dtype=torch.bool)
        new_done = done_mask & (first_done_step < 0)
        first_done_step[new_done] = step
        last_episode_dones = getattr(
            base_env.termination_manager, "_last_episode_dones", None
        )
        for term_index, name in enumerate(termination_names):
            if torch.is_tensor(last_episode_dones):
                term_value = last_episode_dones[:, term_index].to(dtype=torch.bool)
            else:
                term_value = base_env.termination_manager.get_term(name).to(
                    dtype=torch.bool
                )
            termination_term_rows[name] += (term_value & done_mask).to(dtype=torch.long)
            first_done_terms[name][new_done] = term_value[new_done]
        vx = robot.data.root_lin_vel_b[:, 0]
        wz = robot.data.root_ang_vel_b[:, 2]
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        wheel_speed = robot.data.joint_vel[:, wheel_ids].abs().amax(dim=1)
        local_lateral_offset = (
            robot.data.root_pos_w[:, 1] - base_env.scene.env_origins[:, 1]
        )
        if manual_stage_success_params is not None:
            forward = robot.data.root_pos_w[:, 0] - start_xy[:, 0]
            height_gain = robot.data.root_pos_w[:, 2] - start_z
            loads = contact_loads(base_env)
            supported = (loads > 1.0).sum(dim=1) >= int(
                manual_stage_success_params.get("minimum_support_contacts", 2)
            )
            maximum_lateral_offset = manual_stage_success_params.get(
                "maximum_lateral_offset"
            )
            if maximum_lateral_offset is None:
                within_corridor = torch.ones_like(supported)
            else:
                within_corridor = local_lateral_offset.abs() <= float(
                    maximum_lateral_offset
                )
            reached = (
                (forward >= float(manual_stage_success_params.get(
                    "minimum_forward_displacement", 0.20
                )))
                & (height_gain >= float(manual_stage_success_params.get(
                    "minimum_height_gain", 0.012
                )))
                & (tilt <= float(manual_stage_success_params.get(
                    "maximum_tilt", 0.45
                )))
                & supported
                & within_corridor
            )
            new_success = trial_active & reached
            stage_success_seen |= new_success
            first_done_step[new_success] = step
            trial_active &= ~(new_success | done_mask)
        termination_rows += dones.to(dtype=torch.long)
        max_tilt = torch.maximum(max_tilt, tilt)
        max_wheel_speed = torch.maximum(max_wheel_speed, wheel_speed)
        max_height_gain = torch.maximum(
            max_height_gain, robot.data.root_pos_w[:, 2] - start_z
        )
        max_abs_local_lateral_offset = torch.maximum(
            max_abs_local_lateral_offset, local_lateral_offset.abs()
        )
        vx_sum += vx
        vx_abs_error_sum += (vx - command[0]).abs()
        wz_sum += wz
        wz_abs_error_sum += (wz - command[2]).abs()
        if step >= max(0, int(args.steps) - 60):
            final_window_vx_sum += vx
            final_window_wz_sum += wz
            final_window_count += 1
        if step % 5 == 0:
            trace_rows.append(
                {
                    "step": step,
                    "env_id": 0,
                    "scenario": args.scenario,
                    "command_vx": command[0],
                    "command_wz": command[2],
                    "base_vx": float(vx[0].item()),
                    "base_wz": float(wz[0].item()),
                    "tilt": float(tilt[0].item()),
                    "wheel_speed_max": float(wheel_speed[0].item()),
                    "root_x": float(robot.data.root_pos_w[0, 0].item()),
                    "root_y": float(robot.data.root_pos_w[0, 1].item()),
                    "root_z": float(robot.data.root_pos_w[0, 2].item()),
                    "done": int(dones[0].item()),
                }
            )

    delta_xy = robot.data.root_pos_w[:, :2] - start_xy
    displacement = torch.linalg.vector_norm(delta_xy, dim=1)
    forward_displacement = delta_xy[:, 0]
    lateral_displacement = delta_xy[:, 1]
    mean_vx = vx_sum / float(args.steps)
    mean_abs_error = vx_abs_error_sum / float(args.steps)
    mean_wz = wz_sum / float(args.steps)
    mean_abs_wz_error = wz_abs_error_sum / float(args.steps)
    final_mean_vx = final_window_vx_sum / float(max(final_window_count, 1))
    final_mean_wz = final_window_wz_sum / float(max(final_window_count, 1))
    stage_success = stage_success_seen.clone()
    if manual_stage_success_params is None:
        stage_success = first_done_terms.get(
            "first_step_success",
            torch.zeros(base_env.num_envs, dtype=torch.bool, device=base_env.device),
        )
    first_failure = torch.zeros_like(stage_success)
    for name in ("bad_contact", "tilt"):
        if name in first_done_terms:
            first_failure |= first_done_terms[name]
    stage_success &= ~first_failure
    if args.scenario == "stand":
        success = (
            ~first_failure
            & (max_tilt < 0.35)
            & (mean_vx.abs() < 0.08)
            & (displacement < 0.15)
        )
    elif args.scenario == "forward":
        success = (
            ~first_failure
            & (max_tilt < 0.35)
            & (final_mean_vx > 0.12)
            & (mean_abs_error < 0.18)
        )
    else:
        target_wz = abs(float(command[2]))
        minimum_signed_wz = max(0.75 * target_wz, target_wz - 0.05)
        turn_direction_ok = (
            final_mean_wz > minimum_signed_wz
            if command[2] > 0.0
            else final_mean_wz < -minimum_signed_wz
        )
        success = (
            ~first_failure
            & (max_tilt < 0.35)
            & turn_direction_ok
            & (mean_abs_wz_error < max(0.04, 0.35 * target_wz))
            & (displacement < 0.40)
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / f"{args.scenario}_seed{args.seed}_per_env.csv"
    trace_path = args.out_dir / f"{args.scenario}_seed{args.seed}_trace.csv"
    rows = []
    for env_id in range(base_env.num_envs):
        rows.append(
            {
                "scenario": args.scenario,
                "seed": args.seed,
                "env_id": env_id,
                "terrain_level": int(terrain_levels[env_id].item()),
                "terrain_type": int(terrain_types[env_id].item()),
                "checkpoint": str(args.checkpoint),
                "steps": args.steps,
                "command_vx": command[0],
                "command_wz": command[2],
                "success": int(success[env_id].item()),
                "termination_rows": int(termination_rows[env_id].item()),
                "stage_success": int(stage_success[env_id].item()),
                "first_done_step": int(first_done_step[env_id].item()),
                **{
                    f"first_done_{name}": int(first_done_terms[name][env_id].item())
                    for name in termination_names
                },
                **{
                    f"termination_rows_{name}": int(termination_term_rows[name][env_id].item())
                    for name in termination_names
                },
                "mean_vx": float(mean_vx[env_id].item()),
                "final_mean_vx": float(final_mean_vx[env_id].item()),
                "mean_abs_vx_error": float(mean_abs_error[env_id].item()),
                "mean_wz": float(mean_wz[env_id].item()),
                "final_mean_wz": float(final_mean_wz[env_id].item()),
                "mean_abs_wz_error": float(mean_abs_wz_error[env_id].item()),
                "displacement": float(displacement[env_id].item()),
                "forward_displacement": float(forward_displacement[env_id].item()),
                "lateral_displacement": float(lateral_displacement[env_id].item()),
                "max_abs_local_lateral_offset": float(
                    max_abs_local_lateral_offset[env_id].item()
                ),
                "max_height_gain": float(max_height_gain[env_id].item()),
                "max_tilt": float(max_tilt[env_id].item()),
                "max_wheel_speed": float(max_wheel_speed[env_id].item()),
            }
        )
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace_rows[0]))
        writer.writeheader()
        writer.writerows(trace_rows)

    first_done_summary = "".join(
        f"first_done_{name}={int(first_done_terms[name].sum().item())} "
        for name in termination_names
    )
    print(
        "ATEC_PURE_LEG_EVAL status=0 "
        f"scenario={args.scenario} seed={args.seed} envs={base_env.num_envs} "
        f"success={int(success.sum().item())}/{base_env.num_envs} "
        f"termination_rows={int(termination_rows.sum().item())} "
        f"stage_success={int(stage_success.sum().item())}/{base_env.num_envs} "
        f"{first_done_summary}"
        f"mean_vx_min={float(mean_vx.min().item()):.6f} "
        f"mean_vx_max={float(mean_vx.max().item()):.6f} "
        f"final_mean_vx_min={float(final_mean_vx.min().item()):.6f} "
        f"final_mean_vx_max={float(final_mean_vx.max().item()):.6f} "
        f"mean_abs_error_max={float(mean_abs_error.max().item()):.6f} "
        f"mean_wz_min={float(mean_wz.min().item()):.6f} "
        f"mean_wz_max={float(mean_wz.max().item()):.6f} "
        f"final_mean_wz_min={float(final_mean_wz.min().item()):.6f} "
        f"final_mean_wz_max={float(final_mean_wz.max().item()):.6f} "
        f"mean_abs_wz_error_max={float(mean_abs_wz_error.max().item()):.6f} "
        f"displacement_max={float(displacement.max().item()):.6f} "
        f"forward_displacement_min={float(forward_displacement.min().item()):.6f} "
        f"forward_displacement_max={float(forward_displacement.max().item()):.6f} "
        f"lateral_displacement_abs_max={float(lateral_displacement.abs().max().item()):.6f} "
        f"local_lateral_offset_abs_max={float(max_abs_local_lateral_offset.max().item()):.6f} "
        f"max_height_gain={float(max_height_gain.max().item()):.6f} "
        f"max_tilt={float(max_tilt.max().item()):.6f} "
        f"max_wheel_speed={float(max_wheel_speed.max().item()):.6f} "
        f"summary={summary_path} trace={trace_path}",
        flush=True,
    )
except BaseException:
    import traceback

    traceback.print_exc()
    raise
finally:
    env.close()
    app.close()
