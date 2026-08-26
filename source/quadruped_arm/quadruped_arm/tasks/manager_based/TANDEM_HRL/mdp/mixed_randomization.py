"""Deterministic environment partitions for nominal/DR rehearsal batches."""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.events import randomize_actuator_gains
from isaaclab.managers import ManagerTermBase, SceneEntityCfg


class TANDEMPartitionedActuatorGains(ManagerTermBase):
    """Apply upstream gain randomization only to a fixed env-id partition."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._delegate = randomize_actuator_gains(cfg, env)

    @staticmethod
    def _record_realized_ratios(env, asset) -> None:
        """Expose per-environment realized gain bounds for gate diagnostics."""

        stiffness_min = torch.full(
            (env.num_envs,), torch.inf, device=asset.device
        )
        stiffness_max = torch.full(
            (env.num_envs,), -torch.inf, device=asset.device
        )
        damping_min = torch.full_like(stiffness_min, torch.inf)
        damping_max = torch.full_like(stiffness_max, -torch.inf)

        def accumulate(current, default, lower, upper):
            valid = default.abs() > 1.0e-8
            ratio = current / torch.where(valid, default, torch.ones_like(default))
            local_min = torch.where(valid, ratio, torch.inf).amin(dim=1)
            local_max = torch.where(valid, ratio, -torch.inf).amax(dim=1)
            lower[:] = torch.minimum(lower, local_min)
            upper[:] = torch.maximum(upper, local_max)

        for actuator in asset.actuators.values():
            if isinstance(actuator.joint_indices, slice):
                default_stiffness = asset.data.default_joint_stiffness
                default_damping = asset.data.default_joint_damping
            else:
                joint_ids = actuator.joint_indices.to(asset.device)
                default_stiffness = asset.data.default_joint_stiffness[:, joint_ids]
                default_damping = asset.data.default_joint_damping[:, joint_ids]
            accumulate(
                actuator.stiffness,
                default_stiffness,
                stiffness_min,
                stiffness_max,
            )
            accumulate(
                actuator.damping,
                default_damping,
                damping_min,
                damping_max,
            )

        env.tandem_gain_stiffness_ratio_min = stiffness_min
        env.tandem_gain_stiffness_ratio_max = stiffness_max
        env.tandem_gain_damping_ratio_min = damping_min
        env.tandem_gain_damping_ratio_max = damping_max

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        stiffness_distribution_params: tuple[float, float] | None = None,
        damping_distribution_params: tuple[float, float] | None = None,
        operation: str = "abs",
        distribution: str = "uniform",
        partition_modulus: int = 2,
        randomized_remainders: tuple[int, ...] = (1,),
    ) -> None:
        if partition_modulus <= 0:
            raise ValueError("partition_modulus must be positive")
        asset = env.scene[asset_cfg.name]
        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, device=asset.device)
        remainder_mask = torch.zeros_like(env_ids, dtype=torch.bool)
        for remainder in randomized_remainders:
            if remainder < 0 or remainder >= partition_modulus:
                raise ValueError(
                    f"Invalid remainder {remainder} for modulus {partition_modulus}"
                )
            remainder_mask |= (env_ids % partition_modulus) == remainder
        randomized_env_ids = env_ids[remainder_mask]
        if randomized_env_ids.numel() == 0:
            return
        self._delegate(
            env,
            randomized_env_ids,
            asset_cfg=asset_cfg,
            stiffness_distribution_params=stiffness_distribution_params,
            damping_distribution_params=damping_distribution_params,
            operation=operation,
            distribution=distribution,
        )
        full_env_ids = torch.arange(env.num_envs, device=asset.device)
        randomized_mask = torch.zeros(
            env.num_envs, dtype=torch.bool, device=asset.device
        )
        for remainder in randomized_remainders:
            randomized_mask |= (full_env_ids % partition_modulus) == remainder
        env.tandem_gain_randomized_mask = randomized_mask
        self._record_realized_ratios(env, asset)
