"""Training action term for learned B2W locomotion under support WBC."""

from __future__ import annotations

from collections.abc import Sequence
import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from ..controllers import PayloadAwareSupportWBC
from ..controllers.frozen_base_adapter import FrozenBaseCommandAdapter
from ..controllers.frozen_base_v2_policy import FrozenBaseV2PolicyProvider
from ..controllers.frozen_direct_wheel_leg_policy import (
    FrozenDirectWheelLegPolicyProvider,
)
from ..controllers.frozen_unified_locomotion_policy import (
    FrozenUnifiedLocomotionPolicyProvider,
)


class SupportWBCAction(ActionTerm):
    """Apply learned leg residuals and wheel commands through support WBC."""

    cfg: SupportWBCActionCfg

    def __init__(self, cfg: SupportWBCActionCfg, env) -> None:
        super().__init__(cfg, env)
        self._joint_ids, self._joint_names = self._asset.find_joints(
            cfg.leg_joint_names, preserve_order=True
        )
        self._wheel_ids, self._wheel_names = self._asset.find_joints(
            cfg.wheel_joint_names, preserve_order=True
        )
        if len(self._joint_ids) != 12 or len(self._wheel_ids) != 4:
            raise RuntimeError("B2W action contract requires 12 legs and 4 wheels")
        if len(cfg.leg_action_scales) != 12:
            raise ValueError("leg_action_scales must have 12 entries")

        self._scale = torch.tensor(
            cfg.leg_action_scales, device=self.device
        ).view(1, 12).repeat(self.num_envs, 1)
        if len(cfg.wheel_dir_signs) != 4:
            raise ValueError("wheel_dir_signs must have four entries")
        self._wheel_dir_signs = torch.tensor(
            cfg.wheel_dir_signs, device=self.device
        ).view(1, 4)
        self._offset = self._asset.data.default_joint_pos[
            :, self._joint_ids
        ].clone()
        # Keep the original ZYB-v0 12-leg + 4-wheel action contract in the
        # first 16 channels.  The final four channels are a separate learned
        # support-allocation head for the WBC; they must not replace wheel
        # commands or change their ordering.  In ``executor_only`` mode those
        # 20 channels are internal controller state rather than PPO outputs:
        # the upper policy owns only the command action term and this lower
        # executor contributes zero policy dimensions.
        self._executor_only = bool(cfg.executor_only)
        self._compact_policy_actions = bool(cfg.compact_policy_actions)
        self._action_dim = (
            0
            if self._executor_only
            else (16 if self._compact_policy_actions else 20)
        )
        self._raw_actions = torch.zeros(
            self.num_envs, self._action_dim, device=self.device
        )
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._policy_raw_actions = torch.zeros(
            self.num_envs, 20, device=self.device
        )
        self._policy_processed_actions = torch.zeros_like(
            self._policy_raw_actions
        )
        self._wbc: PayloadAwareSupportWBC | None = None
        self._reference_pending = torch.ones(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        if cfg.wheel_executor_mode not in (
            "learned", "frozen_base_v2", "frozen_direct_policy"
        ):
            raise ValueError(
                "wheel_executor_mode must be 'learned', 'frozen_base_v2', "
                "or 'frozen_direct_policy'"
            )
        if cfg.leg_executor_mode not in (
            "learned",
            "frozen_default",
            "frozen_base_v2_policy",
            "frozen_unified_policy",
            "frozen_direct_policy",
        ):
            raise ValueError(
                "leg_executor_mode must be 'learned', 'frozen_default', "
                "'frozen_base_v2_policy', 'frozen_unified_policy', or "
                "'frozen_direct_policy'"
            )
        if cfg.support_projection_mode not in (
            "independent", "yaw_diagonal", "yaw_diagonal_pair"
        ):
            raise ValueError(
                "support_projection_mode must be 'independent', "
                "'yaw_diagonal', or 'yaw_diagonal_pair'"
            )
        frozen_direct_pair = (
            cfg.wheel_executor_mode == "frozen_direct_policy"
            and cfg.leg_executor_mode == "frozen_direct_policy"
        )
        frozen_adapter_pair = (
            cfg.wheel_executor_mode == "frozen_base_v2"
            and cfg.leg_executor_mode in (
                "frozen_default",
                "frozen_base_v2_policy",
                "frozen_unified_policy",
            )
        )
        if self._executor_only and not (frozen_direct_pair or frozen_adapter_pair):
            raise ValueError(
                "executor_only requires one matching frozen lower boundary"
            )
        if (
            cfg.leg_executor_mode in (
                "frozen_base_v2_policy", "frozen_unified_policy",
                "frozen_direct_policy",
            )
            and not (
                cfg.lower_policy_checkpoint
                or cfg.lower_skill_policy_checkpoints
            )
        ):
            raise ValueError(
                "frozen policy mode requires lower_policy_checkpoint"
            )
        self._leg_executor_mode = cfg.leg_executor_mode
        self._env.tandem_leg_policy_ignored = torch.zeros(
            self.num_envs, device=self.device
        )
        if cfg.leg_executor_mode == "frozen_base_v2_policy":
            self._frozen_policy_provider = FrozenBaseV2PolicyProvider(
                self._env, cfg.lower_policy_checkpoint
            )
        elif cfg.leg_executor_mode == "frozen_direct_policy":
            self._frozen_policy_provider = FrozenDirectWheelLegPolicyProvider(
                self._env,
                cfg.lower_policy_checkpoint,
                cfg.lower_skill_policy_checkpoints,
                cfg.lower_policy_canonical,
                cfg.lower_skill_policy_canonical,
            )
        else:
            self._frozen_policy_provider = None
        self._frozen_compact_policy_provider = (
            FrozenUnifiedLocomotionPolicyProvider(
                self._env, cfg.lower_policy_checkpoint
            )
            if cfg.leg_executor_mode == "frozen_unified_policy"
            else None
        )
        self._frozen_base_adapter = (
            FrozenBaseCommandAdapter(self._env)
            if (
                cfg.wheel_executor_mode == "frozen_base_v2"
                and self._frozen_policy_provider is None
            )
            else None
        )

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def _project_support_coordinates(
        self, support_coordinates: torch.Tensor
    ) -> torch.Tensor:
        """Project learned support magnitude onto the measured yaw diagonals.

        Direct probes on this robot establish that positive yaw needs FL/RR
        unloading and negative yaw needs FR/RL unloading.  PPO still owns the
        non-negative unloading magnitude and its timing; the command supplies
        only the symmetry/sign convention, just as a differential-drive action
        basis supplies wheel signs without scripting a task sequence.
        """

        self._env.tandem_support_coordinates_raw = (
            support_coordinates.detach().clone()
        )
        if self.cfg.support_projection_mode == "independent":
            projected = support_coordinates
        elif self.cfg.support_projection_mode == "yaw_diagonal":
            command = self._env.command_manager.get_command(
                self.cfg.support_projection_command_name
            )
            wz = command[:, 2]
            max_wz = max(float(self.cfg.support_projection_max_wz), 1.0e-6)
            strength = (wz.abs() / max_wz).clamp(0.0, 1.0)
            active = wz.abs() >= float(self.cfg.support_projection_deadband)
            # Zero deterministic action means zero unloading.  Positive PPO
            # coordinates provide a smooth learnable magnitude; negative
            # exploration cannot invert the validated diagonal convention.
            amplitude = (
                support_coordinates.clamp(0.0, 1.0).mean(dim=1)
                * float(self.cfg.support_projection_gain)
            ).clamp(0.0, 1.0)
            amplitude = amplitude * strength * active.to(amplitude.dtype)
            positive_pattern = support_coordinates.new_tensor(
                (1.0, 0.0, 0.0, 1.0)
            ).view(1, 4)
            negative_pattern = support_coordinates.new_tensor(
                (0.0, 1.0, 1.0, 0.0)
            ).view(1, 4)
            projected = amplitude.unsqueeze(1) * torch.where(
                (wz >= 0.0).unsqueeze(1), positive_pattern, negative_pattern
            )
        else:
            command = self._env.command_manager.get_command(
                self.cfg.support_projection_command_name
            )
            wz = command[:, 2]
            max_wz = max(float(self.cfg.support_projection_max_wz), 1.0e-6)
            strength = (wz.abs() / max_wz).clamp(0.0, 1.0)
            active = wz.abs() >= float(self.cfg.support_projection_deadband)
            # Two independent PPO magnitudes retain enough authority for a
            # periodic diagonal load-transfer gait.  The command sign only
            # mirrors which physical diagonal is called primary.
            primary = support_coordinates[:, :2].clamp(0.0, 1.0).mean(dim=1)
            secondary = support_coordinates[:, 2:4].clamp(0.0, 1.0).mean(dim=1)
            gain = float(self.cfg.support_projection_gain)
            primary = (primary * gain).clamp(0.0, 1.0) * strength
            secondary = (secondary * gain).clamp(0.0, 1.0) * strength
            minimum = min(
                max(float(self.cfg.support_projection_min_primary), 0.0), 1.0
            )
            if minimum > 0.0:
                primary = torch.where(
                    active,
                    primary.clamp_min(minimum * strength),
                    torch.zeros_like(primary),
                )
            positive = torch.stack(
                (primary, secondary, secondary, primary), dim=1
            )
            negative = torch.stack(
                (secondary, primary, primary, secondary), dim=1
            )
            projected = torch.where(
                (wz >= 0.0).unsqueeze(1), positive, negative
            )
            projected = projected * active.to(projected.dtype).unsqueeze(1)
            if self.cfg.terrain_adaptation_enabled:
                terrain_strength = self._terrain_adaptation_strength()
                terrain_support = (
                    support_coordinates.clamp(0.0, 1.0)
                    * terrain_strength.unsqueeze(1)
                )
                projected = torch.where(
                    active.unsqueeze(1), projected, terrain_support
                )
        self._env.tandem_support_coordinates_projected = (
            projected.detach().clone()
        )
        return projected

    def _terrain_adaptation_strength(self) -> torch.Tensor:
        """Continuous terrain-relief gate for learned lower-body authority."""

        if not self.cfg.terrain_adaptation_enabled:
            return torch.zeros(self.num_envs, device=self.device)
        scanner = self._env.scene[self.cfg.terrain_height_sensor_name]
        hits = scanner.data.ray_hits_w[..., 2].reshape(self.num_envs, -1)
        hits = torch.nan_to_num(hits, nan=0.0, posinf=0.0, neginf=0.0)
        high = torch.quantile(hits, 0.90, dim=1)
        low = torch.quantile(hits, 0.10, dim=1)
        relief = (high - low).abs()
        start = max(float(self.cfg.terrain_relief_gate_start_m), 0.0)
        span = max(float(self.cfg.terrain_relief_gate_full_m) - start, 1.0e-4)
        strength = ((relief - start) / span).clamp(0.0, 1.0)
        self._env.tandem_terrain_relief_m = relief.detach().clone()
        self._env.tandem_terrain_adaptation_strength = strength.detach().clone()
        return strength

    def _project_leg_residual(self, residual: torch.Tensor) -> torch.Tensor:
        """Map one canonical learned leg action into either physical yaw sign."""

        self._env.tandem_leg_residual_raw = residual.detach().clone()
        if not self.cfg.leg_symmetry_projection_enabled:
            projected = residual
        else:
            command = self._env.command_manager.get_command(
                self.cfg.leg_symmetry_command_name
            )
            wz = command[:, 2]
            active = wz.abs() >= float(self.cfg.leg_symmetry_deadband)
            # Exact sagittal reflection in the resolved FR,FL,RR,RL order.
            # The old common/abs-difference projection was not an equivariant
            # mapping: it destroyed PPO signs and omitted hip ab/ad reflection.
            # Keep the canonical action unchanged for positive yaw and mirror
            # it once, here at the physical action boundary, for negative yaw.
            mirror_indices = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
            mirror_signs = residual.new_tensor(
                (-1.0, 1.0, 1.0) * 4
            ).view(1, 12)
            mirrored = residual[:, mirror_indices] * mirror_signs
            symmetric = torch.where((wz < 0.0).unsqueeze(1), mirrored, residual)
            projected = torch.where(active.unsqueeze(1), symmetric, residual)
            if self.cfg.leg_residual_yaw_gate_enabled:
                # The learned leg head was initialized from a yaw-only policy.
                # Apply it continuously in proportion to requested curvature;
                # straight rolling stays on the validated default support pose.
                yaw_strength = (
                    wz.abs() / max(float(self.cfg.leg_symmetry_max_wz), 1.0e-6)
                ).clamp(0.0, 1.0)
                authority = yaw_strength
                if self.cfg.terrain_adaptation_enabled:
                    authority = torch.maximum(
                        authority, self._terrain_adaptation_strength()
                    )
                projected = projected * authority.unsqueeze(1)
            else:
                command_active = command[:, :3].abs().amax(dim=1) >= float(
                    self.cfg.leg_symmetry_deadband
                )
                projected = torch.where(
                    command_active.unsqueeze(1),
                    projected,
                    torch.zeros_like(projected),
                )
        self._env.tandem_leg_residual_projected = projected.detach().clone()
        return projected

    def _ensure_wbc(self) -> PayloadAwareSupportWBC:
        if self._wbc is None:
            self._wbc = PayloadAwareSupportWBC(
                self._env,
                support_gain=self.cfg.support_gain,
                wheel_slew_per_step=self.cfg.wheel_slew_per_step,
                max_policy_joint_residual=(
                    self.cfg.max_policy_joint_residual
                ),
                max_turn_xy_relaxation=self.cfg.max_turn_xy_relaxation,
                support_xy_tracking_scale=(
                    self.cfg.support_xy_tracking_scale
                ),
                max_learned_unload_shift_m=(
                    self.cfg.max_learned_unload_shift_m
                ),
                max_learned_support_relaxation=(
                    self.cfg.max_learned_support_relaxation
                ),
                max_learned_unload_joint_correction=(
                    self.cfg.max_learned_unload_joint_correction
                ),
                action_term_name=self.cfg.wbc_action_term_name,
            )
        return self._wbc

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape[-1] != self._action_dim:
            raise ValueError(
                f"Expected {self._action_dim} lower action dimensions, got {actions.shape[-1]}"
            )
        # Match ZYB-v0's action interface: leg residuals are normalized, but
        # wheel velocity actions retain the wrapper's [-100, 100] range and
        # are converted to rad/s only by wheel_velocity_scale below.
        if self._executor_only:
            self._policy_raw_actions.zero_()
        elif self._compact_policy_actions:
            # Compact learned boundary: 12 leg residuals + 4 support channels.
            # Wheel targets are exclusively owned by frozen_base_v2, so do not
            # expose four PPO outputs that are overwritten later in this method.
            self._policy_raw_actions.zero_()
            self._policy_raw_actions[:, :12] = actions[:, :12].clamp(-1.0, 1.0)
            self._policy_raw_actions[:, 16:20] = actions[:, 12:16].clamp(
                -1.0, 1.0
            )
            self._raw_actions[:] = actions.clamp(-1.0, 1.0)
        else:
            self._policy_raw_actions[:, :12] = actions[:, :12].clamp(-1.0, 1.0)
            self._policy_raw_actions[:, 12:16] = actions[:, 12:16].clamp(
                -100.0, 100.0
            )
            self._policy_raw_actions[:, 16:20] = actions[:, 16:20].clamp(
                -1.0, 1.0
            )
            self._raw_actions[:] = self._policy_raw_actions
        if self._frozen_policy_provider is not None:
            lower_action = self._frozen_policy_provider.process_actions()
            self._policy_raw_actions[:, :16] = lower_action
            self._policy_raw_actions[:, 16:20] = 0.0
            self._policy_processed_actions.zero_()
            self._env.tandem_leg_policy_ignored.zero_()
            return
        if self._frozen_compact_policy_provider is not None:
            lower_action = self._frozen_compact_policy_provider.process_actions()
            if lower_action.shape[1] == 20:
                self._policy_raw_actions.copy_(lower_action)
            else:
                self._policy_raw_actions.zero_()
                self._policy_raw_actions[:, :12] = lower_action[:, :12]
                self._policy_raw_actions[:, 16:20] = lower_action[:, 12:16]
        if self._leg_executor_mode == "frozen_default":
            # Explicit engineering fallback: the wheel command adapter remains
            # active, while learned leg/support ownership is removed.  This is
            # an action-ownership gate, not a physical-parameter adjustment.
            self._policy_raw_actions[:, :12] = 0.0
            self._policy_raw_actions[:, 16:20] = 0.0
            self._env.tandem_leg_policy_ignored.fill_(1.0)
        else:
            self._env.tandem_leg_policy_ignored.zero_()
        wbc = self._ensure_wbc()
        pending_ids = self._reference_pending.nonzero(
            as_tuple=False
        ).flatten()
        if pending_ids.numel() > 0:
            wbc.reset_reference(pending_ids)
            self._reference_pending[pending_ids] = False
        wheel_coordinates = self._policy_raw_actions[:, 12:16]
        support_coordinates = self._project_support_coordinates(
            self._policy_raw_actions[:, 16:20]
        )
        if self.cfg.wheel_executor_mode == "frozen_base_v2":
            if self._frozen_base_adapter is None:
                raise RuntimeError("Frozen BASE_V2 adapter was not initialized")
            command = self._env.command_manager.get_command(
                self.cfg.base_command_name
            )
            physical_target, base_diagnostics = self._frozen_base_adapter.compute(
                command
            )
            if self.cfg.wheel_residual_enabled:
                residual_gate = torch.ones(self.num_envs, device=self.device)
                if self.cfg.terrain_adaptation_enabled:
                    residual_gate = self._terrain_adaptation_strength()
                wheel_residual = (
                    wheel_coordinates.clamp(-1.0, 1.0)
                    * float(self.cfg.max_wheel_residual_rad_s)
                    * residual_gate.unsqueeze(1)
                )
                physical_target = physical_target + wheel_residual
                self._env.tandem_learned_wheel_residual = (
                    wheel_residual.detach().clone()
                )
            wheel_target = physical_target / max(
                float(self.cfg.wheel_velocity_scale), 1.0e-6
            )
            self._env.tandem_base_command_requested = (
                base_diagnostics["requested"]
            )
            self._env.tandem_base_command_clipped = (
                base_diagnostics["clipped"]
            )
            self._env.tandem_base_command_clip_magnitude = (
                base_diagnostics["clipped_magnitude"]
            )
            self._env.tandem_base_wheel_target = base_diagnostics[
                "wheel_target"
            ]
            self._env.tandem_base_wheel_target_pre_slew = base_diagnostics[
                "wheel_target_pre_slew"
            ]
            self._env.tandem_wheel_policy_ignored = torch.ones(
                self.num_envs, device=self.device
            )
        elif self.cfg.wheel_coordinate_mode == "independent":
            wheel_target = wheel_coordinates.clone()
        elif self.cfg.wheel_coordinate_mode == "structured":
            drive = wheel_coordinates[:, 0]
            turn = wheel_coordinates[:, 1]
            front_rear = 0.25 * wheel_coordinates[:, 2]
            diagonal = 0.25 * wheel_coordinates[:, 3]
            wheel_target = torch.stack(
                (
                    drive - turn + front_rear + diagonal,
                    drive + turn + front_rear - diagonal,
                    drive - turn - front_rear - diagonal,
                    drive + turn - front_rear + diagonal,
                ),
                dim=1,
            ).clamp(-1.0, 1.0)
        elif self.cfg.wheel_coordinate_mode == "structured_support":
            # Compatibility/debug mode: the first two wheel channels encode
            # drive and turn, while support remains a separate four-channel
            # head at the end of the action vector.
            drive = wheel_coordinates[:, 0]
            turn = wheel_coordinates[:, 1]
            wheel_target = torch.stack(
                (
                    drive - turn,
                    drive + turn,
                    drive - turn,
                    drive + turn,
                ),
                dim=1,
            ).clamp(-1.0, 1.0)
        elif self.cfg.wheel_coordinate_mode == "independent_support":
            # This is the mainline mode.  It preserves the four independent
            # wheel references used by ZYB-v0 and appends learned support
            # allocation without reparameterising the locomotion command.
            wheel_target = wheel_coordinates.clone()
        else:
            raise ValueError(
                f"Unknown wheel coordinate mode: {self.cfg.wheel_coordinate_mode}"
            )
        if self.cfg.wheel_coordinate_mode in (
            "structured",
            "structured_support",
        ):
            wheel_target = wheel_target * self.cfg.wheel_policy_limit
        self._env.tandem_wheel_coordinates = wheel_coordinates.detach().clone()
        self._env.tandem_wheel_target = wheel_target.detach().clone()
        # ZYB-v0's leg action is position control with per-joint scales
        # (0.4/0.45/0.45).  Convert the normalized policy output once here;
        # the WBC then adds only its bounded support correction in radians.
        leg_residual = self._project_leg_residual(
            self._policy_raw_actions[:, :12] * self._scale
        )
        processed, diagnostics = wbc.compute(
            wheel_target,
            policy_leg_residual=leg_residual,
            learned_support_coordinates=support_coordinates,
        )
        processed[:, 16:20] = support_coordinates
        self._policy_processed_actions[:] = processed
        if not self._executor_only and self._compact_policy_actions:
            self._processed_actions[:, :12] = processed[:, :12]
            self._processed_actions[:, 12:16] = processed[:, 16:20]
        elif not self._executor_only:
            self._processed_actions[:] = processed
        self._env.tandem_wbc_diagnostics = diagnostics

    def apply_actions(self) -> None:
        if self._frozen_policy_provider is not None:
            self._frozen_policy_provider.apply_actions()
            return
        leg_target = (
            self._offset
            + self._policy_processed_actions[:, :12] * self._scale
        )
        wheel_target = (
            self._policy_processed_actions[:, 12:16]
            * self.cfg.wheel_velocity_scale
        )
        if self.cfg.wheel_executor_mode == "frozen_base_v2":
            # The adapter emits physical FL,FR,RL,RR joint-axis targets.  The
            # configurable signs remain for compatibility with older tasks;
            # unified locomotion uses identity signs after physical basis probes.
            wheel_target = wheel_target * self._wheel_dir_signs
        self._env.tandem_base_joint_velocity_target = wheel_target.detach().clone()
        self._asset.set_joint_position_target(
            leg_target, joint_ids=self._joint_ids
        )
        self._asset.set_joint_velocity_target(
            wheel_target, joint_ids=self._wheel_ids
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        self._policy_raw_actions[env_ids] = 0.0
        self._policy_processed_actions[env_ids] = 0.0
        if env_ids is None:
            ids = torch.arange(
                self.num_envs, device=self.device, dtype=torch.long
            )
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._reference_pending[ids] = True
        if self._frozen_base_adapter is not None:
            self._frozen_base_adapter.reset(ids)
        if self._frozen_policy_provider is not None:
            self._frozen_policy_provider.reset(ids)
        if self._frozen_compact_policy_provider is not None:
            self._frozen_compact_policy_provider.reset(ids)

@configclass
class SupportWBCActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = SupportWBCAction
    leg_joint_names: list[str] = None  # type: ignore[assignment]
    wheel_joint_names: list[str] = None  # type: ignore[assignment]
    leg_action_scales: tuple[float, ...] = ()
    wheel_velocity_scale: float = 0.1
    wheel_policy_limit: float = 100.0
    wheel_slew_per_step: float = 100.0
    # PhysicalSafeLower's current asset contract is positive joint velocity
    # for forward rolling on all four wheel joints.
    wheel_dir_signs: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    support_gain: float = 0.55
    # ``learned`` preserves the historical upper Skill contract.  The
    # mainline integration uses ``frozen_base_v2`` so upper HRL outputs cannot
    # write independent wheel velocities into the validated lower executor.
    wheel_executor_mode: str = "learned"
    # ``frozen_default`` is the explicit stable-chassis engineering fallback:
    # it removes learned leg/support ownership while retaining wheel commands.
    leg_executor_mode: str = "learned"
    # Frozen lower checkpoint used by either frozen learned-policy mode.  The
    # checkpoint actor remains internal and contributes no upper PPO actions.
    lower_policy_checkpoint: str = ""
    # Optional six-entry frozen PPO option bank indexed by the learned upper
    # hierarchy's Skill id.  An empty tuple preserves the single-policy path.
    lower_skill_policy_checkpoints: tuple[str, ...] = ()
    # Frame contract for one checkpoint or each of the six option policies.
    # Canonical policies mirror negative yaw; signed policies own physical
    # left/right compensation directly.
    lower_policy_canonical: bool = True
    lower_skill_policy_canonical: tuple[bool, ...] = ()
    # Keep this lower controller in the action graph while assigning it zero
    # PPO dimensions.  The upper HRL policy then owns only the command term.
    executor_only: bool = False
    # Remove the four wheel-policy coordinates when the frozen BASE_V2 adapter
    # owns wheel targets.  The resulting policy action is 12 leg + 4 support.
    compact_policy_actions: bool = False
    # Registry key used by PayloadAwareSupportWBC to recover the leg target
    # scale/offset.  Keep the legacy default for the original Skill task.
    wbc_action_term_name: str = "leg_pos"
    base_command_name: str = "locomotion"
    # Zero means preserve the per-joint ZYB-v0 action scale and let the
    # articulation's soft joint limits perform the final projection.
    max_policy_joint_residual: float = 0.0
    max_turn_xy_relaxation: float = 0.0
    support_xy_tracking_scale: float = 1.0
    wheel_coordinate_mode: str = "independent_support"
    max_learned_unload_shift_m: float = 0.0
    max_learned_support_relaxation: float = 0.0
    max_learned_unload_joint_correction: float = 0.0
    # ``yaw_diagonal`` uses one empirically validated diagonal.  The paired
    # variant exposes both mirrored diagonal magnitudes so PPO can learn a
    # sustained phase-dependent load-transfer gait.
    support_projection_mode: str = "independent"
    support_projection_command_name: str = "locomotion"
    support_projection_max_wz: float = 0.10
    support_projection_deadband: float = 0.01
    support_projection_gain: float = 1.0
    support_projection_min_primary: float = 0.0
    leg_symmetry_projection_enabled: bool = False
    leg_residual_yaw_gate_enabled: bool = False
    leg_symmetry_command_name: str = "locomotion"
    leg_symmetry_max_wz: float = 0.10
    leg_symmetry_deadband: float = 0.01
    # Terrain relief opens learned leg/support authority continuously while
    # preserving the validated default pose on an actually flat scan.
    terrain_adaptation_enabled: bool = False
    terrain_height_sensor_name: str = "height_scanner"
    terrain_relief_gate_start_m: float = 0.015
    terrain_relief_gate_full_m: float = 0.12
    # Optional learned residual around the measured physical wheel basis.
    # The feed-forward base remains authoritative on flat terrain.
    wheel_residual_enabled: bool = False
    max_wheel_residual_rad_s: float = 2.5
