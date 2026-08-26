"""Fixed-command student-only evaluation for a learned 12-D PureLegSkill."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--switch_checkpoint",
    type=Path,
    default=None,
    help=(
        "Optional second learned policy loaded at the midpoint of "
        "turn_then_stop_bidir; used to test Turn-to-Hold Skill switching."
    ),
)
parser.add_argument(
    "--pre_checkpoint",
    type=Path,
    default=None,
    help=(
        "Optional learned recovery policy used before the primary Turn policy "
        "in turn_then_stop_bidir; diagnostic Skill-composition test only."
    ),
)
parser.add_argument(
    "--pre_steps",
    type=int,
    default=0,
    help="Number of initial steps assigned to --pre_checkpoint.",
)
parser.add_argument(
    "--actor_only",
    action="store_true",
    help="Load exact actor tensors while leaving the target-environment critic fresh.",
)
parser.add_argument(
    "--canonical_actions",
    action="store_true",
    help=(
        "Diagnostic only: mirror negative-yaw leg and wheel actions while "
        "preserving the registered task's dimensions, names, scale, and clip."
    ),
)
parser.add_argument(
    "--task_id",
    type=str,
    default="TANDEM-HRL-ATEC-PureLegSkill-v0",
)
parser.add_argument(
    "--scenario",
    choices=(
        "stand",
        "forward",
        "turn",
        "turn_bidir",
        "turn_then_stop_bidir",
        "omni_gate",
    ),
    required=True,
)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument("--command_vx", type=float, default=0.25)
parser.add_argument("--command_wz", type=float, default=0.10)
parser.add_argument(
    "--source_wheel_action_override_values",
    type=float,
    nargs=4,
    default=None,
    metavar=("FL", "FR", "RL", "RR"),
    help="Diagnostic source-policy wheel coordinates; never used by deployment.",
)
parser.add_argument(
    "--zero_leg_actions",
    action="store_true",
    help="Diagnostic default-pose hold while probing wheel sign conventions.",
)
parser.add_argument("--policy_command_vx", type=float, default=None)
parser.add_argument("--policy_command_vy", type=float, default=None)
parser.add_argument("--policy_command_wz", type=float, default=None)
parser.add_argument(
    "--yaw_command_kp",
    type=float,
    default=0.0,
    help="Bounded yaw-rate feedback applied to the frozen PPO command input.",
)
parser.add_argument(
    "--policy_command_wz_abs_max",
    type=float,
    default=0.30,
    help="Absolute bound for the feedback-adjusted PPO yaw command.",
)
parser.add_argument(
    "--max_wheel_speed",
    type=float,
    default=12.0,
    help="Hard B2-W wheel-speed safety gate in rad/s.",
)
parser.add_argument(
    "--wheel_target_clip",
    type=float,
    default=None,
    help="Optional symmetric final wheel-velocity target clip in rad/s.",
)
parser.add_argument(
    "--wheel_velocity_limit_sim",
    type=float,
    default=None,
    help="Optional hard simulator velocity limit for the B2-W wheel actuator.",
)
parser.add_argument(
    "--wheel_damping",
    type=float,
    default=None,
    help="Optional B2-W implicit wheel-drive damping for contact-speed control.",
)
parser.add_argument(
    "--turn_mean_tracking_fraction",
    type=float,
    default=0.80,
    help="Minimum signed whole-window yaw-rate fraction for turn acceptance.",
)
parser.add_argument(
    "--turn_final_tracking_fraction",
    type=float,
    default=0.70,
    help="Minimum signed final-window yaw-rate fraction for turn acceptance.",
)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--reset_yaw_range",
    type=float,
    default=0.0,
    help="Symmetric initial yaw perturbation used by robustness gates.",
)
parser.add_argument(
    "--reset_roll_pitch_range",
    type=float,
    default=0.0,
    help="Symmetric initial roll/pitch perturbation used by robustness gates.",
)
parser.add_argument(
    "--reset_velocity_range",
    type=float,
    default=0.0,
    help="Symmetric six-axis initial velocity perturbation.",
)
parser.add_argument(
    "--reset_planar_velocity_range",
    type=float,
    default=None,
    help="Optional symmetric x/y velocity perturbation overriding the six-axis value.",
)
parser.add_argument(
    "--reset_vertical_velocity_range",
    type=float,
    default=None,
    help="Optional symmetric z velocity perturbation overriding the six-axis value.",
)
parser.add_argument(
    "--reset_roll_pitch_velocity_range",
    type=float,
    default=None,
    help="Optional symmetric roll/pitch rate perturbation.",
)
parser.add_argument(
    "--reset_yaw_velocity_range",
    type=float,
    default=None,
    help="Optional symmetric yaw-rate perturbation.",
)
parser.add_argument("--max_init_terrain_level", type=int, default=None)
parser.add_argument(
    "--flat_terrain",
    action="store_true",
    help="Replace the registered terrain generator with a deterministic plane.",
)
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
from quadruped_arm.tasks.manager_based.TANDEM_HRL import mdp as tandem_mdp  # noqa: E402


class MJLabB2WActionOrderVecEnvWrapper(RslRlVecEnvWrapper):
    """Convert source FL/FR/RL/RR grouped actions to the ATEC manager."""

    def step(self, actions: torch.Tensor):
        order = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14)
        return super().step(actions[:, order])


def _set_command(
    env, value: tuple[float, float, float] | torch.Tensor
) -> None:
    term = env.command_manager.get_term("locomotion")
    command = getattr(term, "vel_command_b", None)
    if not torch.is_tensor(command) or command.shape[-1] != 3:
        raise RuntimeError("locomotion command tensor is unavailable")
    if torch.is_tensor(value):
        if value.shape != command.shape:
            raise RuntimeError(
                f"command override expects {tuple(command.shape)}, got {tuple(value.shape)}"
            )
        command[:] = value
    else:
        command[:] = command.new_tensor(value).view(1, 3)
    # ModeBasedVelocityCommand tracks a separate stand-mode mask and applies
    # it after the raw command tensor is written.  An explicit fixed-command
    # gate must clear that sampler state or roughly 5% of environments are
    # silently re-zeroed despite receiving a non-zero test command.
    standing_mask = getattr(term, "is_standing_env", None)
    if torch.is_tensor(standing_mask):
        standing_mask[:] = False


def _load_exact_actor_only(runner: OnPolicyRunner, checkpoint: Path) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = payload.get("model_state_dict", payload)
    policy = runner.alg.policy
    target = policy.state_dict()
    required = {
        key for key in target if key.startswith("actor.")
    }
    copied = set()
    for key in required:
        if key not in source:
            continue
        if source[key].shape != target[key].shape:
            raise RuntimeError(
                f"actor-only shape mismatch for {key}: "
                f"{tuple(source[key].shape)} -> {tuple(target[key].shape)}"
            )
        target[key] = source[key].to(dtype=target[key].dtype)
        copied.add(key)
    missing = sorted(required - copied)
    if missing:
        raise RuntimeError(f"actor-only checkpoint missing tensors: {missing}")
    policy.load_state_dict(target, strict=True)
    print(
        f"[INFO] Exact actor-only evaluation load: {checkpoint} "
        f"({len(copied)} tensors)",
        flush=True,
    )


task_id = args.task_id
cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
runner_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = int(args.num_envs)
cfg.scene.env_spacing = 4.0
if args.canonical_actions:
    cfg.actions.leg_pos.class_type = tandem_mdp.TANDEMCanonicalYawLegPositionAction
    cfg.actions.wheel_vel.class_type = tandem_mdp.TANDEMCanonicalYawWheelVelocityAction
    print(
        "[INFO] Diagnostic canonical action reflection enabled; "
        "all registered action names/scales/clips are preserved.",
        flush=True,
    )
if args.flat_terrain:
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    if hasattr(cfg, "curriculum") and hasattr(cfg.curriculum, "terrain_levels"):
        cfg.curriculum.terrain_levels = None
    # A deterministic locomotion gate must not inherit rough-training resets
    # that sample roll/pitch over the full +/-pi range.  Keep only the normal
    # default-joint and upright-root resets, and remove training corruption.
    if hasattr(cfg.observations, "policy"):
        cfg.observations.policy.enable_corruption = False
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
    if hasattr(cfg.events, "logic_reset_base"):
        yaw_range = abs(float(args.reset_yaw_range))
        roll_pitch_range = abs(float(args.reset_roll_pitch_range))
        velocity_range = abs(float(args.reset_velocity_range))
        planar_velocity_range = (
            velocity_range
            if args.reset_planar_velocity_range is None
            else abs(float(args.reset_planar_velocity_range))
        )
        vertical_velocity_range = (
            velocity_range
            if args.reset_vertical_velocity_range is None
            else abs(float(args.reset_vertical_velocity_range))
        )
        roll_pitch_velocity_range = (
            velocity_range
            if args.reset_roll_pitch_velocity_range is None
            else abs(float(args.reset_roll_pitch_velocity_range))
        )
        yaw_velocity_range = (
            velocity_range
            if args.reset_yaw_velocity_range is None
            else abs(float(args.reset_yaw_velocity_range))
        )
        cfg.events.logic_reset_base.params["pose_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (-roll_pitch_range, roll_pitch_range),
            "pitch": (-roll_pitch_range, roll_pitch_range),
            "yaw": (-yaw_range, yaw_range),
        }
        cfg.events.logic_reset_base.params["velocity_range"] = {
            "x": (-planar_velocity_range, planar_velocity_range),
            "y": (-planar_velocity_range, planar_velocity_range),
            "z": (-vertical_velocity_range, vertical_velocity_range),
            "roll": (-roll_pitch_velocity_range, roll_pitch_velocity_range),
            "pitch": (-roll_pitch_velocity_range, roll_pitch_velocity_range),
            "yaw": (-yaw_velocity_range, yaw_velocity_range),
        }
if args.max_init_terrain_level is not None:
    cfg.scene.terrain.max_init_terrain_level = int(args.max_init_terrain_level)
cfg.seed = int(args.seed)
cfg.sim.device = runner_cfg.device
cfg.log_dir = str(args.out_dir)
# The gate intentionally observes a long steady-state window.  Keep the
# training episode horizon from injecting a normal timeout reset that would
# otherwise be misclassified as a locomotion failure.
gate_duration = float(args.steps) * float(cfg.sim.dt) * int(cfg.decimation)
cfg.episode_length_s = max(float(cfg.episode_length_s), gate_duration + 1.0)
if args.wheel_target_clip is not None:
    wheel_target_clip = abs(float(args.wheel_target_clip))
    wheel_action_scale = cfg.actions.wheel_vel.scale
    if not isinstance(wheel_action_scale, (int, float)):
        raise TypeError(
            "--wheel_target_clip currently requires a scalar wheel action scale"
        )
    wheel_raw_clip = wheel_target_clip / abs(float(wheel_action_scale))
    cfg.actions.wheel_vel.clip = {
        ".*": (-wheel_raw_clip, wheel_raw_clip)
    }
if args.wheel_velocity_limit_sim is not None:
    cfg.scene.robot.actuators["wheels"].velocity_limit_sim = abs(
        float(args.wheel_velocity_limit_sim)
    )
if args.wheel_damping is not None:
    cfg.scene.robot.actuators["wheels"].damping = max(
        0.0, float(args.wheel_damping)
    )
# Make fixed-command gates authoritative at environment construction time so
# every observation generated by CommandManager contains the requested value.
# Runtime tensor overrides are insufficient because the returned observation
# may already contain the command sampled inside the preceding env step.
if args.scenario in ("stand", "forward", "turn"):
    fixed_command = {
        "stand": (0.0, 0.0, 0.0),
        "forward": (float(args.command_vx), 0.0, 0.0),
        "turn": (0.0, 0.0, float(args.command_wz)),
    }[args.scenario]
    # The deployment executor may adapt the task-level command before passing
    # it to a frozen locomotion policy.  Configure CommandManager with that
    # effective policy command from construction time as well; otherwise the
    # policy observation contains the task command sampled during env.step()
    # and this gate does not actually exercise the adapter being evaluated.
    fixed_policy_command = tuple(
        fixed_command[axis] if value is None else float(value)
        for axis, value in enumerate(
            (args.policy_command_vx, args.policy_command_vy, args.policy_command_wz)
        )
    )
    command_cfg = cfg.commands.locomotion
    command_cfg.heading_command = False
    command_cfg.rel_standing_envs = 0.0
    command_cfg.rel_heading_envs = 0.0
    command_cfg.ranges.lin_vel_x = (fixed_policy_command[0], fixed_policy_command[0])
    command_cfg.ranges.lin_vel_y = (fixed_policy_command[1], fixed_policy_command[1])
    command_cfg.ranges.ang_vel_z = (fixed_policy_command[2], fixed_policy_command[2])

raw_env = gym.make(task_id, cfg=cfg)
if getattr(cfg, "tandem_mjlab_b2w_action_order", False):
    env = MJLabB2WActionOrderVecEnvWrapper(
        raw_env, clip_actions=runner_cfg.clip_actions
    )
else:
    env = RslRlVecEnvWrapper(raw_env, clip_actions=runner_cfg.clip_actions)
runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=runner_cfg.device)
if args.actor_only:
    _load_exact_actor_only(runner, args.checkpoint)
else:
    runner.load(str(args.checkpoint), load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
policy_nn = runner.alg.policy
primary_state = {
    key: value.detach().clone() for key, value in policy_nn.state_dict().items()
}


def _validated_policy_state(path: Path, label: str):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    target_state = policy_nn.state_dict()
    missing = sorted(set(target_state) - set(state))
    extra = sorted(set(state) - set(target_state))
    mismatched = sorted(
        key
        for key in set(target_state) & set(state)
        if target_state[key].shape != state[key].shape
    )
    if missing or extra or mismatched:
        raise RuntimeError(
            f"{label} checkpoint contract mismatch: "
            f"missing={missing}, extra={extra}, mismatched={mismatched}"
        )
    return state


if args.pre_checkpoint is not None or args.switch_checkpoint is not None:
    if args.scenario != "turn_then_stop_bidir":
        raise ValueError(
            "policy switching is only valid for turn_then_stop_bidir"
        )
if args.pre_checkpoint is not None and not (
    0 < int(args.pre_steps) < int(args.steps) // 2
):
    raise ValueError("--pre_steps must be between zero and the midpoint")
if args.pre_checkpoint is None and int(args.pre_steps) != 0:
    raise ValueError("--pre_steps requires --pre_checkpoint")
pre_state = None
if args.pre_checkpoint is not None:
    pre_state = _validated_policy_state(args.pre_checkpoint, "pre")
    policy_nn.load_state_dict(pre_state, strict=True)
    print(
        f"[INFO] Preloaded initial recovery checkpoint: {args.pre_checkpoint}",
        flush=True,
    )
switch_state = None
if args.switch_checkpoint is not None:
    switch_state = _validated_policy_state(args.switch_checkpoint, "switch")
    print(
        f"[INFO] Preloaded midpoint switch checkpoint: {args.switch_checkpoint}",
        flush=True,
    )
base_env = env.unwrapped
robot = base_env.scene["robot"]
termination_names = list(base_env.termination_manager.active_terms)
termination_counts = {
    name: torch.zeros(base_env.num_envs, dtype=torch.long, device=base_env.device)
    for name in termination_names
}
terrain_levels = getattr(base_env.scene.terrain, "terrain_levels", None)
if not torch.is_tensor(terrain_levels) or terrain_levels.numel() != base_env.num_envs:
    terrain_levels = torch.full(
        (base_env.num_envs,), -1, dtype=torch.long, device=base_env.device
    )
else:
    terrain_levels = terrain_levels.reshape(-1).to(dtype=torch.long)
legacy_wheel_names = [
    "FL_foot_wheel_joint", "FR_foot_wheel_joint",
    "RL_foot_wheel_joint", "RR_foot_wheel_joint",
]
official_wheel_names = [
    "FL_foot_joint", "FR_foot_joint",
    "RL_foot_joint", "RR_foot_joint",
]
# Isaac Lab raises before returning an empty match for unmatched literal
# patterns, so select the asset ABI from the authoritative joint-name list.
joint_name_set = set(robot.joint_names)
wheel_names = (
    legacy_wheel_names
    if all(name in joint_name_set for name in legacy_wheel_names)
    else official_wheel_names
)
wheel_ids, _ = robot.find_joints(wheel_names, preserve_order=True)
if len(wheel_ids) != 4:
    raise RuntimeError(f"expected four B2-W wheel joints, got {wheel_ids}")
command_tuple = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (float(args.command_vx), 0.0, 0.0),
    "turn": (0.0, 0.0, float(args.command_wz)),
    "turn_bidir": (0.0, 0.0, float(args.command_wz)),
    "turn_then_stop_bidir": (0.0, 0.0, float(args.command_wz)),
    "omni_gate": (0.0, 0.0, 0.0),
}[args.scenario]
command = torch.zeros(base_env.num_envs, 3, device=base_env.device)
command[:] = command.new_tensor(command_tuple).view(1, 3)
if args.scenario in ("turn_bidir", "turn_then_stop_bidir"):
    # Even environment ids exercise +yaw and odd ids exercise -yaw in the
    # same simulator instance.  This preserves fixed-seed paired evidence and
    # makes asymmetric candidates fail visibly instead of hiding in an average.
    signs = torch.where(
        torch.arange(base_env.num_envs, device=base_env.device) % 2 == 0,
        1.0,
        -1.0,
    )
    command[:, 2] = abs(float(args.command_wz)) * signs
elif args.scenario == "omni_gate":
    # Repeat a balanced command matrix in one simulator instance so one
    # frozen checkpoint must own every locomotion mode.  There is no scripted
    # switching during a rollout: each environment receives one fixed command.
    patterns = command.new_tensor(
        (
            (0.0, 0.0, 0.0),
            (0.20, 0.0, 0.0),
            (-0.20, 0.0, 0.0),
            (0.0, 0.0, 0.10),
            (0.0, 0.0, -0.10),
            (0.18, 0.0, 0.08),
            (0.18, 0.0, -0.08),
        )
    )
    command[:] = patterns[
        torch.arange(base_env.num_envs, device=base_env.device)
        % patterns.shape[0]
    ]
policy_command = command.clone()
for axis, value in enumerate(
    (args.policy_command_vx, args.policy_command_vy, args.policy_command_wz)
):
    if value is not None:
        policy_command[:, axis] = float(value)
base_policy_command = policy_command.clone()
initial_command = command.clone()
if pre_state is not None:
    command.zero_()
    policy_command.zero_()

try:
    obs = env.get_observations()
    _set_command(base_env, policy_command)
    # Refresh once so the first inference action observes the explicit gate
    # command rather than the command sampled during reset.
    obs = env.get_observations()
    start_xy = robot.data.root_pos_w[:, :2].detach().clone()
    termination_rows = torch.zeros(base_env.num_envs, dtype=torch.long, device=base_env.device)
    max_tilt = torch.zeros(base_env.num_envs, device=base_env.device)
    max_wheel_speed = torch.zeros_like(max_tilt)
    max_wheel_speed_step = torch.full(
        (base_env.num_envs,), -1, dtype=torch.long, device=base_env.device
    )
    max_wheel_speed_joint_index = torch.full_like(max_wheel_speed_step, -1)
    max_wheel_speed_base_wz = torch.zeros_like(max_tilt)
    max_wheel_speed_actions = torch.zeros(
        base_env.num_envs, 4, device=base_env.device
    )
    pre_max_wheel_speed = torch.zeros_like(max_tilt)
    motion_max_wheel_speed = torch.zeros_like(max_tilt)
    stop_max_wheel_speed = torch.zeros_like(max_tilt)
    vx_sum = torch.zeros_like(max_tilt)
    vy_sum = torch.zeros_like(max_tilt)
    vx_abs_error_sum = torch.zeros_like(max_tilt)
    vy_abs_error_sum = torch.zeros_like(max_tilt)
    wz_sum = torch.zeros_like(max_tilt)
    wz_abs_error_sum = torch.zeros_like(max_tilt)
    final_window_vx_sum = torch.zeros_like(max_tilt)
    final_window_vy_sum = torch.zeros_like(max_tilt)
    final_window_wz_sum = torch.zeros_like(max_tilt)
    final_window_count = 0
    support_amplitude_sum = torch.zeros_like(max_tilt)
    support_amplitude_max = torch.zeros_like(max_tilt)
    raw_support_positive_sum = torch.zeros_like(max_tilt)
    motion_wz_sum = torch.zeros_like(max_tilt)
    motion_wz_abs_error_sum = torch.zeros_like(max_tilt)
    motion_count = 0
    stop_start_xy = start_xy.clone()
    trace_rows = []

    for step in range(int(args.steps)):
        if pre_state is not None and step == int(args.pre_steps):
            policy_nn.load_state_dict(primary_state, strict=True)
            policy_nn.reset(
                torch.ones(
                    base_env.num_envs,
                    dtype=torch.bool,
                    device=base_env.device,
                )
            )
            command.copy_(initial_command)
            policy_command.copy_(base_policy_command)
        if (
            args.scenario == "turn_then_stop_bidir"
            and step == int(args.steps) // 2
        ):
            if switch_state is not None:
                policy_nn.load_state_dict(switch_state, strict=True)
                policy_nn.reset(
                    torch.ones(
                        base_env.num_envs,
                        dtype=torch.bool,
                        device=base_env.device,
                    )
                )
            stop_start_xy = robot.data.root_pos_w[:, :2].detach().clone()
            command.zero_()
            policy_command.zero_()
        if args.scenario == "turn" and float(args.yaw_command_kp) != 0.0:
            measured_wz = robot.data.root_ang_vel_b[:, 2]
            policy_command[:, 2] = (
                base_policy_command[:, 2]
                + float(args.yaw_command_kp) * (command[:, 2] - measured_wz)
            ).clamp(
                min=-abs(float(args.policy_command_wz_abs_max)),
                max=abs(float(args.policy_command_wz_abs_max)),
            )
        _set_command(base_env, policy_command)
        with torch.inference_mode():
            actions = policy(obs)
            if args.zero_leg_actions:
                actions[:, :12] = 0.0
            if args.source_wheel_action_override_values is not None:
                actions[:, 12:16] = actions.new_tensor(
                    args.source_wheel_action_override_values
                ).view(1, 4)
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
        for name in termination_names:
            termination_counts[name] += base_env.termination_manager.get_term(name).to(torch.long)
        vx = robot.data.root_lin_vel_b[:, 0]
        vy = robot.data.root_lin_vel_b[:, 1]
        wz = robot.data.root_ang_vel_b[:, 2]
        tilt = torch.asin(
            torch.linalg.vector_norm(
                robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        wheel_speed_by_joint = robot.data.joint_vel[:, wheel_ids].abs()
        wheel_speed, wheel_speed_joint_index = wheel_speed_by_joint.max(dim=1)
        leg_action_rms = actions[:, :12].square().mean(dim=1).sqrt()
        wheel_action_abs_mean = actions[:, 12:16].abs().mean(dim=1)
        contact_loads = []
        for sensor_name in (
            "FL_foot_contact",
            "FR_foot_contact",
            "RL_foot_contact",
            "RR_foot_contact",
        ):
            sensor = base_env.scene[sensor_name]
            forces = sensor.data.force_matrix_w
            if forces is None:
                forces = sensor.data.net_forces_w
            contact_loads.append(
                torch.linalg.vector_norm(
                    forces.reshape(forces.shape[0], -1, 3), dim=-1
                ).amax(dim=1)
            )
        contact_loads = torch.stack(contact_loads, dim=1)
        contact_fraction = (contact_loads > 1.0).float().mean(dim=1)
        contact_load_mean = contact_loads.mean(dim=1)
        hits_z = base_env.scene["height_scanner"].data.ray_hits_w[..., 2]
        hits_z = hits_z.reshape(base_env.num_envs, -1)
        terrain_relief = torch.nan_to_num(
            hits_z.amax(dim=1) - hits_z.amin(dim=1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        projected_support = getattr(
            base_env,
            "tandem_support_coordinates_projected",
            torch.zeros(base_env.num_envs, 4, device=base_env.device),
        )
        raw_support = getattr(
            base_env,
            "tandem_support_coordinates_raw",
            torch.zeros_like(projected_support),
        )
        support_amplitude = projected_support.amax(dim=1)
        raw_support_positive = raw_support.clamp(0.0, 1.0).mean(dim=1)
        termination_rows += dones.to(dtype=torch.long)
        max_tilt = torch.maximum(max_tilt, tilt)
        wheel_peak_is_new = wheel_speed > max_wheel_speed
        max_wheel_speed_step = torch.where(
            wheel_peak_is_new,
            torch.full_like(max_wheel_speed_step, step),
            max_wheel_speed_step,
        )
        max_wheel_speed_joint_index = torch.where(
            wheel_peak_is_new,
            wheel_speed_joint_index,
            max_wheel_speed_joint_index,
        )
        max_wheel_speed_base_wz = torch.where(
            wheel_peak_is_new, wz, max_wheel_speed_base_wz
        )
        max_wheel_speed_actions = torch.where(
            wheel_peak_is_new.unsqueeze(1),
            actions[:, 12:16],
            max_wheel_speed_actions,
        )
        max_wheel_speed = torch.maximum(max_wheel_speed, wheel_speed)
        if args.scenario == "turn_then_stop_bidir":
            if step < int(args.pre_steps):
                pre_max_wheel_speed = torch.maximum(
                    pre_max_wheel_speed, wheel_speed
                )
            elif step < int(args.steps) // 2:
                motion_max_wheel_speed = torch.maximum(
                    motion_max_wheel_speed, wheel_speed
                )
            else:
                stop_max_wheel_speed = torch.maximum(
                    stop_max_wheel_speed, wheel_speed
                )
        vx_sum += vx
        vy_sum += vy
        vx_abs_error_sum += (vx - command[:, 0]).abs()
        vy_abs_error_sum += (vy - command[:, 1]).abs()
        wz_sum += wz
        wz_abs_error_sum += (wz - command[:, 2]).abs()
        if (
            args.scenario == "turn_then_stop_bidir"
            and step >= int(args.pre_steps)
            and step < int(args.steps) // 2
        ):
            motion_wz_sum += wz
            motion_wz_abs_error_sum += (wz - initial_command[:, 2]).abs()
            motion_count += 1
        support_amplitude_sum += support_amplitude
        support_amplitude_max = torch.maximum(
            support_amplitude_max, support_amplitude
        )
        raw_support_positive_sum += raw_support_positive
        if step >= max(0, int(args.steps) - 60):
            final_window_vx_sum += vx
            final_window_vy_sum += vy
            final_window_wz_sum += wz
            final_window_count += 1
        if step % 5 == 0:
            for env_id in range(base_env.num_envs):
                trace_rows.append(
                    {
                        "step": step,
                        "env_id": env_id,
                        "terrain_level": int(terrain_levels[env_id].item()),
                        "scenario": args.scenario,
                        "command_vx": float(command[env_id, 0].item()),
                        "command_wz": float(command[env_id, 2].item()),
                        "policy_command_vx": float(
                            policy_command[env_id, 0].item()
                        ),
                        "policy_command_vy": float(
                            policy_command[env_id, 1].item()
                        ),
                        "policy_command_wz": float(
                            policy_command[env_id, 2].item()
                        ),
                        "base_vx": float(vx[env_id].item()),
                        "base_vy": float(vy[env_id].item()),
                        "base_wz": float(wz[env_id].item()),
                        "world_dx": float(
                            (robot.data.root_pos_w[env_id, 0] - start_xy[env_id, 0]).item()
                        ),
                        "world_dy": float(
                            (robot.data.root_pos_w[env_id, 1] - start_xy[env_id, 1]).item()
                        ),
                        "tilt": float(tilt[env_id].item()),
                        "wheel_speed_max": float(wheel_speed[env_id].item()),
                        "leg_action_rms": float(leg_action_rms[env_id].item()),
                        "wheel_action_abs_mean": float(
                            wheel_action_abs_mean[env_id].item()
                        ),
                        "wheel_action_0": float(actions[env_id, 12].item()),
                        "wheel_action_1": float(actions[env_id, 13].item()),
                        "wheel_action_2": float(actions[env_id, 14].item()),
                        "wheel_action_3": float(actions[env_id, 15].item()),
                        "contact_fraction": float(contact_fraction[env_id].item()),
                        "contact_load_mean": float(contact_load_mean[env_id].item()),
                        "terrain_relief": float(terrain_relief[env_id].item()),
                        "support_amplitude": float(support_amplitude[env_id].item()),
                        "raw_support_positive": float(raw_support_positive[env_id].item()),
                        "done": int(dones[env_id].item()),
                    }
                )

    displacement_xy = robot.data.root_pos_w[:, :2] - start_xy
    displacement = torch.linalg.vector_norm(displacement_xy, dim=1)
    stop_displacement_xy = robot.data.root_pos_w[:, :2] - stop_start_xy
    stop_displacement = torch.linalg.vector_norm(stop_displacement_xy, dim=1)
    mean_vx = vx_sum / float(args.steps)
    mean_vy = vy_sum / float(args.steps)
    mean_abs_error = vx_abs_error_sum / float(args.steps)
    mean_abs_vy_error = vy_abs_error_sum / float(args.steps)
    mean_wz = wz_sum / float(args.steps)
    mean_abs_wz_error = wz_abs_error_sum / float(args.steps)
    final_mean_vx = final_window_vx_sum / float(max(final_window_count, 1))
    final_mean_vy = final_window_vy_sum / float(max(final_window_count, 1))
    final_mean_wz = final_window_wz_sum / float(max(final_window_count, 1))
    motion_mean_wz = motion_wz_sum / float(max(motion_count, 1))
    motion_mean_abs_wz_error = motion_wz_abs_error_sum / float(
        max(motion_count, 1)
    )
    mean_support_amplitude = support_amplitude_sum / float(args.steps)
    mean_raw_support_positive = raw_support_positive_sum / float(args.steps)
    wheel_speed_ok = max_wheel_speed <= float(args.max_wheel_speed)
    if args.scenario == "omni_gate":
        linear_active = command[:, 0].abs() > 0.04
        yaw_active = command[:, 2].abs() > 0.04
        standing = ~(linear_active | yaw_active)
        linear_ok = (
            ~linear_active
            | (
                (final_mean_vx.abs() > 0.5 * command[:, 0].abs())
                & (final_mean_vx * command[:, 0] > 0.0)
                & (mean_abs_error < 0.18)
            )
        )
        yaw_ok = (
            ~yaw_active
            | (
                (final_mean_wz.abs() > 0.5 * command[:, 2].abs())
                & (final_mean_wz * command[:, 2] > 0.0)
                & (mean_abs_wz_error < 0.10)
            )
        )
        standing_ok = ~standing | (
            (mean_vx.abs() < 0.08)
            & (mean_wz.abs() < 0.08)
            & (displacement < 0.15)
        )
        pure_yaw = yaw_active & ~linear_active
        drift_ok = ~pure_yaw | (displacement < 0.25)
        success = (
            (termination_rows == 0)
            & (max_tilt < 0.35)
            & wheel_speed_ok
            & linear_ok
            & yaw_ok
            & standing_ok
            & drift_ok
        )
    elif args.scenario == "stand":
        success = (
            (termination_rows == 0)
            & (max_tilt < 0.35)
            & wheel_speed_ok
            & (mean_abs_error < 0.08)
            & (mean_abs_vy_error < 0.08)
            & (mean_abs_wz_error < 0.08)
            & (final_mean_vx.abs() < 0.08)
            & (final_mean_vy.abs() < 0.08)
            & (final_mean_wz.abs() < 0.08)
            & (displacement < 0.15)
        )
    elif args.scenario == "forward":
        success = (
            (termination_rows == 0)
            & (max_tilt < 0.35)
            & wheel_speed_ok
            & (final_mean_vx > 0.12)
            & (mean_abs_error < 0.18)
        )
    elif args.scenario == "turn_then_stop_bidir":
        success = (
            (termination_rows == 0)
            & (max_tilt < 0.35)
            & wheel_speed_ok
            & (
                motion_mean_wz.abs()
                >= float(args.turn_mean_tracking_fraction)
                * initial_command[:, 2].abs()
            )
            & (motion_mean_wz * initial_command[:, 2] > 0.0)
            & (motion_mean_abs_wz_error < 0.08)
            & (final_mean_vx.abs() < 0.08)
            & (final_mean_vy.abs() < 0.08)
            & (final_mean_wz.abs() < 0.08)
            & (stop_displacement < 0.15)
        )
    else:
        success = (
            (termination_rows == 0)
            & (max_tilt < 0.35)
            & wheel_speed_ok
            & (
                mean_wz.abs()
                >= float(args.turn_mean_tracking_fraction) * command[:, 2].abs()
            )
            & (
                final_mean_wz.abs()
                >= float(args.turn_final_tracking_fraction) * command[:, 2].abs()
            )
            & (mean_wz * command[:, 2] > 0.0)
            & (final_mean_wz * command[:, 2] > 0.0)
            & (mean_abs_wz_error < max(0.08, abs(float(args.command_wz))))
            & (displacement < 0.40)
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / f"{args.scenario}_seed{args.seed}_per_env.csv"
    trace_path = args.out_dir / f"{args.scenario}_seed{args.seed}_trace.csv"
    rows = []
    for env_id in range(base_env.num_envs):
        row = {
                "scenario": args.scenario,
                "seed": args.seed,
                "reset_yaw_range": abs(float(args.reset_yaw_range)),
                "reset_roll_pitch_range": abs(
                    float(args.reset_roll_pitch_range)
                ),
                "reset_planar_velocity_range": (
                    abs(float(args.reset_velocity_range))
                    if args.reset_planar_velocity_range is None
                    else abs(float(args.reset_planar_velocity_range))
                ),
                "reset_vertical_velocity_range": (
                    abs(float(args.reset_velocity_range))
                    if args.reset_vertical_velocity_range is None
                    else abs(float(args.reset_vertical_velocity_range))
                ),
                "reset_roll_pitch_velocity_range": (
                    abs(float(args.reset_velocity_range))
                    if args.reset_roll_pitch_velocity_range is None
                    else abs(float(args.reset_roll_pitch_velocity_range))
                ),
                "reset_yaw_velocity_range": (
                    abs(float(args.reset_velocity_range))
                    if args.reset_yaw_velocity_range is None
                    else abs(float(args.reset_yaw_velocity_range))
                ),
                "env_id": env_id,
                "terrain_level": int(terrain_levels[env_id].item()),
                "checkpoint": str(args.checkpoint),
                "pre_checkpoint": (
                    "" if args.pre_checkpoint is None else str(args.pre_checkpoint)
                ),
                "pre_steps": int(args.pre_steps),
                "switch_checkpoint": (
                    "" if args.switch_checkpoint is None else str(args.switch_checkpoint)
                ),
                "steps": args.steps,
                "command_vx": float(command[env_id, 0].item()),
                "command_wz": float(initial_command[env_id, 2].item()),
                "policy_command_vx": float(policy_command[env_id, 0].item()),
                "policy_command_vy": float(policy_command[env_id, 1].item()),
                "policy_command_wz": float(base_policy_command[env_id, 2].item()),
                "success": int(success[env_id].item()),
                "termination_rows": int(termination_rows[env_id].item()),
                "mean_vx": float(mean_vx[env_id].item()),
                "mean_vy": float(mean_vy[env_id].item()),
                "final_mean_vx": float(final_mean_vx[env_id].item()),
                "final_mean_vy": float(final_mean_vy[env_id].item()),
                "mean_abs_vx_error": float(mean_abs_error[env_id].item()),
                "mean_abs_vy_error": float(
                    mean_abs_vy_error[env_id].item()
                ),
                "mean_wz": float(mean_wz[env_id].item()),
                "final_mean_wz": float(final_mean_wz[env_id].item()),
                "motion_mean_wz": float(motion_mean_wz[env_id].item()),
                "motion_mean_abs_wz_error": float(
                    motion_mean_abs_wz_error[env_id].item()
                ),
                "mean_abs_wz_error": float(mean_abs_wz_error[env_id].item()),
                "displacement": float(displacement[env_id].item()),
                "displacement_world_x": float(displacement_xy[env_id, 0].item()),
                "displacement_world_y": float(displacement_xy[env_id, 1].item()),
                "stop_displacement": float(stop_displacement[env_id].item()),
                "stop_displacement_world_x": float(
                    stop_displacement_xy[env_id, 0].item()
                ),
                "stop_displacement_world_y": float(
                    stop_displacement_xy[env_id, 1].item()
                ),
                "max_tilt": float(max_tilt[env_id].item()),
                "max_wheel_speed": float(max_wheel_speed[env_id].item()),
                "max_wheel_speed_step": int(
                    max_wheel_speed_step[env_id].item()
                ),
                "max_wheel_speed_phase": (
                    "pre_hold"
                    if args.scenario == "turn_then_stop_bidir"
                    and int(max_wheel_speed_step[env_id].item())
                    < int(args.pre_steps)
                    else (
                        "turn"
                        if args.scenario == "turn_then_stop_bidir"
                        and int(max_wheel_speed_step[env_id].item())
                        < int(args.steps) // 2
                        else (
                            "hold"
                            if args.scenario == "turn_then_stop_bidir"
                            else "full_window"
                        )
                    )
                ),
                "pre_max_wheel_speed": float(
                    pre_max_wheel_speed[env_id].item()
                ),
                "motion_max_wheel_speed": float(
                    motion_max_wheel_speed[env_id].item()
                ),
                "stop_max_wheel_speed": float(
                    stop_max_wheel_speed[env_id].item()
                ),
                "max_wheel_speed_joint_index": int(
                    max_wheel_speed_joint_index[env_id].item()
                ),
                "max_wheel_speed_base_wz": float(
                    max_wheel_speed_base_wz[env_id].item()
                ),
                "max_wheel_speed_action_0": float(
                    max_wheel_speed_actions[env_id, 0].item()
                ),
                "max_wheel_speed_action_1": float(
                    max_wheel_speed_actions[env_id, 1].item()
                ),
                "max_wheel_speed_action_2": float(
                    max_wheel_speed_actions[env_id, 2].item()
                ),
                "max_wheel_speed_action_3": float(
                    max_wheel_speed_actions[env_id, 3].item()
                ),
                "mean_support_amplitude": float(
                    mean_support_amplitude[env_id].item()
                ),
                "max_support_amplitude": float(
                    support_amplitude_max[env_id].item()
                ),
                "mean_raw_support_positive": float(
                    mean_raw_support_positive[env_id].item()
                ),
            }
        for name in termination_names:
            row[f"termination_{name}"] = int(termination_counts[name][env_id].item())
        rows.append(row)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace_rows[0]))
        writer.writeheader()
        writer.writerows(trace_rows)

    print(
        "ATEC_PURE_LEG_EVAL status=0 "
        f"scenario={args.scenario} seed={args.seed} envs={base_env.num_envs} "
        f"success={int(success.sum().item())}/{base_env.num_envs} "
        f"termination_rows={int(termination_rows.sum().item())} "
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
        f"max_tilt={float(max_tilt.max().item()):.6f} "
        f"max_wheel_speed={float(max_wheel_speed.max().item()):.6f} "
        f"mean_support_amplitude_min={float(mean_support_amplitude.min().item()):.6f} "
        f"mean_support_amplitude_max={float(mean_support_amplitude.max().item()):.6f} "
        f"support_amplitude_peak={float(support_amplitude_max.max().item()):.6f} "
        f"termination_causes={{{', '.join(f'{name}:{int(values.sum().item())}' for name, values in termination_counts.items())}}} "
        f"summary={summary_path} trace={trace_path}",
        flush=True,
    )
finally:
    env.close()
    app.close()
