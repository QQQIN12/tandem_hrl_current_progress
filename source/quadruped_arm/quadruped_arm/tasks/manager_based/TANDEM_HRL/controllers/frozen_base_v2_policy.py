"""Frozen BASE_V2 policy provider for the two-level TANDEM action graph."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from isaaclab.managers import ObservationTermCfg

from quadruped_arm.tasks.manager_based.maniploco.mdp.observations import (
    VbcPolicyObsTerm,
)
LEG_JOINTS = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
)
WHEEL_JOINTS = (
    "FL_foot_wheel_joint", "FR_foot_wheel_joint",
    "RL_foot_wheel_joint", "RR_foot_wheel_joint",
)
OBS_JOINTS = LEG_JOINTS + WHEEL_JOINTS + (
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6",
)


class FrozenBaseV2PolicyProvider:
    """Run the accepted 16-D lower policy behind a zero-D action boundary.

    The provider intentionally instantiates the same leg and wheel action
    classes used by ``PhysicalSafeCommandBaseV2StudentLowerEnvCfg``.  This
    avoids reinterpreting the checkpoint through the TANDEM WBC action path.
    """

    observation_dim = 876
    action_dim = 16

    def __init__(self, env, checkpoint_path: str) -> None:
        self.env = env
        self.device = env.device
        self.checkpoint_path = self._resolve_checkpoint(checkpoint_path)
        self._last_action = torch.zeros(
            env.num_envs, self.action_dim, device=self.device
        )
        env.tandem_lower_policy_action = self._last_action

        self._observation = VbcPolicyObsTerm(
            ObservationTermCfg(
                func=VbcPolicyObsTerm,
                params={
                    "asset_name": "robot",
                    "obs_joint_names": list(OBS_JOINTS),
                    "contact_body_names": [
                        "FL_foot", "FR_foot", "RL_foot", "RR_foot"
                    ],
                    "history_len": 10,
                    "use_priv": True,
                    "arm_base_offset": (-0.3, 0.0, 0.09),
                    "physical_action_dim": self.action_dim,
                    "last_action_source_attr": "tandem_lower_policy_action",
                },
            ),
            env,
        )
        self._actor, self._obs_mean, self._obs_std = self._load_actor()
        self._robot = env.scene["robot"]
        self._leg_ids, resolved_legs = self._robot.find_joints(
            list(LEG_JOINTS), preserve_order=True
        )
        self._wheel_ids, resolved_wheels = self._robot.find_joints(
            list(WHEEL_JOINTS), preserve_order=True
        )
        if len(self._leg_ids) != 12 or tuple(resolved_legs) != LEG_JOINTS:
            raise RuntimeError(
                "BASE_V2 leg order mismatch: " + str(tuple(resolved_legs))
            )
        if len(self._wheel_ids) != 4 or tuple(resolved_wheels) != WHEEL_JOINTS:
            raise RuntimeError(
                "BASE_V2 wheel order mismatch: " + str(tuple(resolved_wheels))
            )
        self._leg_scale = torch.tensor(
            (0.4, 0.45, 0.45) * 4, device=self.device
        ).view(1, 12)
        self._left_leg_ids = torch.tensor(
            (3, 4, 5, 9, 10, 11), device=self.device, dtype=torch.long
        )
        self._right_leg_ids = torch.tensor(
            (0, 1, 2, 6, 7, 8), device=self.device, dtype=torch.long
        )
        self._leg_target = self._robot.data.default_joint_pos[
            :, self._leg_ids
        ].clone()
        self._wheel_target = torch.zeros(
            env.num_envs, 4, device=self.device
        )
        self._last_wheel_target = torch.zeros_like(self._wheel_target)
        env.tandem_lower_policy_checkpoint = str(self.checkpoint_path)
        env.tandem_lower_policy_observation_dim = torch.full(
            (env.num_envs,), self.observation_dim, device=self.device
        )
        self._first_step_pending = True

    def _resolve_checkpoint(self, value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"BASE_V2 checkpoint not found: {path}")
        return path

    def _load_actor(self) -> tuple[nn.Sequential, torch.Tensor, torch.Tensor]:
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        state = checkpoint.get("model_state_dict")
        if not isinstance(state, dict):
            raise RuntimeError("BASE_V2 checkpoint has no model_state_dict")
        expected_shapes = {
            "actor.0.weight": (256, self.observation_dim),
            "actor.0.bias": (256,),
            "actor.2.weight": (128, 256),
            "actor.2.bias": (128,),
            "actor.4.weight": (self.action_dim, 128),
            "actor.4.bias": (self.action_dim,),
            "actor_obs_normalizer._mean": (1, self.observation_dim),
            "actor_obs_normalizer._std": (1, self.observation_dim),
        }
        for key, shape in expected_shapes.items():
            value = state.get(key)
            if not torch.is_tensor(value) or tuple(value.shape) != shape:
                actual = None if value is None else tuple(value.shape)
                raise RuntimeError(
                    f"BASE_V2 checkpoint contract mismatch for {key}: "
                    f"expected {shape}, got {actual}"
                )
        actor = nn.Sequential(
            nn.Linear(self.observation_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.action_dim),
        ).to(self.device)
        actor.load_state_dict(
            {
                key.removeprefix("actor."): value
                for key, value in state.items()
                if key.startswith("actor.")
            },
            strict=True,
        )
        actor.eval()
        for parameter in actor.parameters():
            parameter.requires_grad_(False)
        mean = state["actor_obs_normalizer._mean"].to(self.device)
        std = state["actor_obs_normalizer._std"].to(self.device)
        return actor, mean, std

    def _process_leg_target(
        self, action: torch.Tensor, command: torch.Tensor
    ) -> None:
        residual = (action * self._leg_scale).clamp(-0.22, 0.22)
        left = residual[:, self._left_leg_ids]
        right = residual[:, self._right_leg_ids]
        common = 0.5 * (left + right)
        raw_differential = 0.5 * (left - right)
        turn_signal = (command[:, 2] / 0.10).clamp(-1.0, 1.0)
        active_turn = turn_signal.abs() >= 0.01
        projected_differential = (
            raw_differential.abs()
            * turn_signal.sign().unsqueeze(-1)
            * turn_signal.abs().unsqueeze(-1)
        )
        projected_differential = torch.where(
            active_turn.unsqueeze(-1),
            projected_differential,
            torch.zeros_like(projected_differential),
        )
        projected = residual.clone()
        projected[:, self._left_leg_ids] = common + projected_differential
        projected[:, self._right_leg_ids] = common - projected_differential
        command_active = command[:, :3].abs().amax(dim=1) >= 0.01
        projected = torch.where(
            command_active.unsqueeze(-1), projected, torch.zeros_like(projected)
        )

        tilt = torch.asin(
            torch.linalg.vector_norm(
                self._robot.data.projected_gravity_b[:, :2], dim=1
            ).clamp(0.0, 1.0)
        )
        tilt_gate = torch.sigmoid((0.10 - tilt) / 0.03)
        height_gate = torch.sigmoid(
            (self._robot.data.root_pos_w[:, 2] - 0.30) / 0.04
        )
        rate_error = (
            self._robot.data.root_ang_vel_b[:, 2] - command[:, 2]
        ).abs()
        rate_gate = torch.sigmoid((0.25 - rate_error) / 0.08)
        authority = (tilt_gate * height_gate * rate_gate).clamp(0.0, 1.0)
        default = self._robot.data.default_joint_pos[:, self._leg_ids]
        target = default + authority.unsqueeze(-1) * projected
        limits = self._robot.data.soft_joint_pos_limits[:, self._leg_ids]
        self._leg_target[:] = torch.maximum(
            torch.minimum(target, limits[..., 1] - 0.02),
            limits[..., 0] + 0.02,
        )
        self.env.base_v2_turn_signal = turn_signal.detach().clone()
        self.env.base_v2_raw_asymmetry = (
            raw_differential.abs().mean(dim=1).detach()
        )
        self.env.base_v2_projected_asymmetry = (
            projected_differential.abs().mean(dim=1).detach()
        )
        self.env.safe_leg_safety_gate = (tilt_gate * height_gate).detach()
        self.env.safe_leg_command_rate_gate = rate_gate.detach()

    def _process_wheel_target(self, command: torch.Tensor) -> None:
        vx = command[:, 0].clamp(-0.25, 0.25)
        wz = command[:, 2].clamp(-0.10, 0.10)
        body_vx = self._robot.data.root_lin_vel_b[:, 0]
        body_wz = self._robot.data.root_ang_vel_b[:, 2]
        vx = (vx + 0.35 * (vx - body_vx)).clamp(-0.25, 0.25)
        wz = (wz + 0.20 * (wz - body_wz)).clamp(-0.10, 0.10)
        left = (vx - 0.5 * 0.4693 * (8.0 * wz)) / 0.11
        right = (vx + 0.5 * 0.4693 * (8.0 * wz)) / 0.11
        feedforward = torch.stack((left, right, left, right), dim=-1)
        gravity_xy = torch.linalg.vector_norm(
            self._robot.data.projected_gravity_b[:, :2], dim=1
        )
        height_gate = torch.sigmoid(
            (self._robot.data.root_pos_w[:, 2] - 0.24) / 0.045
        )
        wheel_gate = (height_gate * torch.exp(-1.5 * gravity_xy.square())).clamp(
            0.0, 1.0
        )
        feedforward = (feedforward * wheel_gate.unsqueeze(-1)).clamp(-3.0, 3.0)
        max_delta = 4.0 * float(self.env.step_dt)
        target = torch.maximum(
            torch.minimum(feedforward, self._last_wheel_target + max_delta),
            self._last_wheel_target - max_delta,
        )
        self._wheel_target[:] = target
        self._last_wheel_target[:] = target
        self.env.safe_wheel_feedforward = feedforward.detach().clone()
        self.env.safe_wheel_target = target.detach().clone()

    @torch.inference_mode()
    def process_actions(self) -> torch.Tensor:
        first = self._first_step_pending
        if first:
            print("TANDEM_BASE_V2_PROVIDER_MARKER process_begin", flush=True)
            # The registered VBC observation term is evaluated once by
            # ``env.reset()`` before the fixed command override is applied.
            # This private observer is outside ObservationManager, so replay
            # that single history update here before producing the policy
            # observation.  Without it the 780-D history block is shifted by
            # one frame relative to the checkpoint's training/eval contract.
            self._observation(self.env)
            print("TANDEM_BASE_V2_PROVIDER_MARKER history_prefilled", flush=True)
        observation = self._observation(self.env)
        if first:
            print(
                "TANDEM_BASE_V2_PROVIDER_MARKER observation_ready "
                f"shape={tuple(observation.shape)}",
                flush=True,
            )
        if observation.shape != (self.env.num_envs, self.observation_dim):
            raise RuntimeError(
                "BASE_V2 observation contract mismatch: "
                f"expected {(self.env.num_envs, self.observation_dim)}, "
                f"got {tuple(observation.shape)}"
            )
        normalized = (observation - self._obs_mean) / (self._obs_std + 1.0e-2)
        action = self._actor(normalized)
        self.env.tandem_lower_policy_observation = observation.detach().clone()
        self.env.tandem_lower_policy_normalized_observation = (
            normalized.detach().clone()
        )
        if first:
            print(
                "TANDEM_BASE_V2_PROVIDER_MARKER actor_ready "
                f"max_abs={float(action.abs().max().item()):.6f}",
                flush=True,
            )
        if not torch.isfinite(action).all():
            raise RuntimeError("BASE_V2 actor produced non-finite actions")
        self._last_action[:] = action
        command = self.env.command_manager.get_command("locomotion")
        self._process_leg_target(action[:, :12], command)
        if first:
            print("TANDEM_BASE_V2_PROVIDER_MARKER leg_processed", flush=True)
        self._process_wheel_target(command)
        if first:
            print("TANDEM_BASE_V2_PROVIDER_MARKER wheel_processed", flush=True)

        wheel_target = self._wheel_target.detach().clone()
        self.env.tandem_base_command_requested = command[:, (0, 2)].detach().clone()
        self.env.tandem_base_command_clipped = command[:, (0, 2)].detach().clone()
        self.env.tandem_base_command_clip_magnitude = torch.zeros(
            self.env.num_envs, device=self.device
        )
        self.env.tandem_base_wheel_target = wheel_target
        self.env.tandem_base_wheel_target_pre_slew = (
            self.env.safe_wheel_feedforward.detach().clone()
        )
        self.env.tandem_base_joint_velocity_target = wheel_target
        self.env.tandem_wheel_target = wheel_target
        self.env.tandem_wheel_policy_ignored = torch.ones(
            self.env.num_envs, device=self.device
        )
        if first:
            print("TANDEM_BASE_V2_PROVIDER_MARKER process_end", flush=True)
        return action

    def apply_actions(self) -> None:
        first = self._first_step_pending
        if first:
            print("TANDEM_BASE_V2_PROVIDER_MARKER apply_begin", flush=True)
        self._robot.set_joint_position_target(
            self._leg_target, joint_ids=self._leg_ids
        )
        if first:
            print("TANDEM_BASE_V2_PROVIDER_MARKER leg_applied", flush=True)
        self._robot.set_joint_velocity_target(
            self._wheel_target, joint_ids=self._wheel_ids
        )
        if first:
            print("TANDEM_BASE_V2_PROVIDER_MARKER apply_end", flush=True)
            self._first_step_pending = False

    def reset(self, env_ids=None) -> None:
        self._observation.reset(env_ids)
        if env_ids is None:
            self._last_action.zero_()
            self._last_wheel_target.zero_()
            self._wheel_target.zero_()
            self._leg_target[:] = self._robot.data.default_joint_pos[
                :, self._leg_ids
            ]
        else:
            self._last_action[env_ids] = 0.0
            self._last_wheel_target[env_ids] = 0.0
            self._wheel_target[env_ids] = 0.0
            self._leg_target[env_ids] = self._robot.data.default_joint_pos[
                env_ids
            ][:, self._leg_ids]
        self._first_step_pending = True
