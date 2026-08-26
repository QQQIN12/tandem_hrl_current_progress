"""Left-right symmetry for the Task-A 246-D route-aware wheel-leg PPO.

The transform is deliberately limited to the registered ForwardSurfaceRoute
contract.  It mirrors one rollout sample into the opposite lateral direction;
it does not select terrain, switch Skills, or alter commands at inference.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict


_LEG_MIRROR = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
_LEG_SIGNS = (-1.0, 1.0, 1.0) * 4
_WHEEL_MIRROR = (1, 0, 3, 2)


def _mirror_legs(values: torch.Tensor) -> torch.Tensor:
    signs = values.new_tensor(_LEG_SIGNS).view(1, 12)
    return values[:, _LEG_MIRROR] * signs


def _mirror_wheels(values: torch.Tensor) -> torch.Tensor:
    return values[:, _WHEEL_MIRROR]


def _mirror_height_scan(values: torch.Tensor) -> torch.Tensor:
    if values.shape[1] != 187:
        raise ValueError(f"Task-A height scan must be 187-D, got {values.shape}")
    # Isaac Lab GridPatternCfg(size=[1.6, 1.0], resolution=0.1) is flattened
    # as 11 lateral rows by 17 longitudinal columns.  Reflect lateral rows.
    return values.view(-1, 11, 17).flip(dims=(1,)).reshape(-1, 187)


def _mirror_actor_route246(values: torch.Tensor) -> torch.Tensor:
    if values.shape[1] != 246:
        raise ValueError(f"Task-A route actor must be 246-D, got {values.shape}")
    out = values.clone()
    # canonical53 = angular velocity3, gravity3, command3, leg position12,
    # leg velocity12, wheel velocity4, previous leg action12,
    # previous wheel action4.
    out[:, 0:3] = values[:, 0:3] * values.new_tensor((-1.0, 1.0, -1.0))
    out[:, 3:6] = values[:, 3:6] * values.new_tensor((1.0, -1.0, 1.0))
    out[:, 6:9] = values[:, 6:9] * values.new_tensor((1.0, -1.0, -1.0))
    out[:, 9:21] = _mirror_legs(values[:, 9:21])
    out[:, 21:33] = _mirror_legs(values[:, 21:33])
    out[:, 33:37] = _mirror_wheels(values[:, 33:37])
    out[:, 37:49] = _mirror_legs(values[:, 37:49])
    out[:, 49:53] = _mirror_wheels(values[:, 49:53])
    out[:, 53:56] = values[:, 53:56] * values.new_tensor((1.0, -1.0, 1.0))
    out[:, 56:243] = _mirror_height_scan(values[:, 56:243])
    # normalized route lateral, sin(route yaw), cos(route yaw)-1.
    out[:, 243] = -values[:, 243]
    out[:, 244] = -values[:, 244]
    out[:, 245] = values[:, 245]
    return out


def _mirror_critic243(values: torch.Tensor) -> torch.Tensor:
    if values.shape[1] != 243:
        raise ValueError(f"Task-A Logic-TARS critic must be 243-D, got {values.shape}")
    out = values.clone()
    # body linear velocity3 followed by the uncanonicalized 53-D proprioceptive
    # contract and the same 187-D scan.
    out[:, 0:3] = values[:, 0:3] * values.new_tensor((1.0, -1.0, 1.0))
    out[:, 3:6] = values[:, 3:6] * values.new_tensor((-1.0, 1.0, -1.0))
    out[:, 6:9] = values[:, 6:9] * values.new_tensor((1.0, -1.0, 1.0))
    out[:, 9:12] = values[:, 9:12] * values.new_tensor((1.0, -1.0, -1.0))
    out[:, 12:24] = _mirror_legs(values[:, 12:24])
    out[:, 24:36] = _mirror_legs(values[:, 24:36])
    out[:, 36:40] = _mirror_wheels(values[:, 36:40])
    out[:, 40:52] = _mirror_legs(values[:, 40:52])
    out[:, 52:56] = _mirror_wheels(values[:, 52:56])
    out[:, 56:243] = _mirror_height_scan(values[:, 56:243])
    return out


def _mirror_actions16(values: torch.Tensor) -> torch.Tensor:
    if values.shape[1] != 16:
        raise ValueError(f"Task-A wheel-leg action must be 16-D, got {values.shape}")
    out = values.clone()
    out[:, :12] = _mirror_legs(values[:, :12])
    out[:, 12:16] = _mirror_wheels(values[:, 12:16])
    return out


@torch.no_grad()
def compute_forward_surface_route_left_right_symmetric_states(
    env,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    """Return original plus one left-right mirrored augmentation."""

    if obs is not None:
        obs_aug = obs.repeat(2)
        batch_size = obs.batch_size[0]
        if "policy" not in obs.keys():
            raise KeyError("Task-A symmetry requires the policy observation group")
        obs_aug["policy"][:batch_size] = obs["policy"]
        obs_aug["policy"][batch_size:] = _mirror_actor_route246(obs["policy"])
        if "critic" in obs.keys():
            obs_aug["critic"][:batch_size] = obs["critic"]
            obs_aug["critic"][batch_size:] = _mirror_critic243(obs["critic"])
    else:
        obs_aug = None

    if actions is not None:
        batch_size = actions.shape[0]
        actions_aug = actions.new_empty((2 * batch_size, 16))
        actions_aug[:batch_size] = actions
        actions_aug[batch_size:] = _mirror_actions16(actions)
    else:
        actions_aug = None
    return obs_aug, actions_aug


__all__ = ["compute_forward_surface_route_left_right_symmetric_states"]
