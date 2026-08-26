"""Frozen BASE_V2 command adapter for the TANDEM-HRL upper interface.

The upper Task/Skill policy may keep its historical action width, but it must
not regain direct ownership of four independent wheel velocities.  This
adapter is the versioned lower boundary: it accepts a body command, clamps it
to the validated BASE_V2 working envelope, applies the same bounded body-rate
feedback and differential projection, and returns a rate-limited wheel target.

The values here are action-contract values copied from the validated BASE_V2
executor.  They are not a new physical-parameter candidate.
"""

from __future__ import annotations

import torch


def apply_validated_lower_actuator_envelope(robot_cfg) -> None:
    """Reuse the already validated PhysicalSafeLower actuator contract.

    This is deliberately a contract copy, not a tuning hook.  The values are
    the lower candidate's existing envelope and keep the upper HRL skill from
    silently running the same wheel adapter with a different actuator model.
    """

    # The prior 8 N*m / 4 rad/s envelope could not overcome four-wheel scrub:
    # direct probes measured less than 0.03 rad/s yaw.  The asset-rated
    # 23.5 N*m envelope with a bounded 6 rad/s target crosses the yaw gate
    # while the learned diagonal unloading keeps tilt below 0.15 rad.
    robot_cfg.actuators["wheels"].effort_limit_sim = 23.5
    robot_cfg.actuators["wheels"].velocity_limit_sim = 6.0
    robot_cfg.actuators["wheels"].damping = 2.0
    robot_cfg.actuators["M107-24-2"].stiffness = 300.0
    robot_cfg.actuators["M107-24-2"].damping = 10.0
    robot_cfg.actuators["2"].stiffness = 300.0
    robot_cfg.actuators["2"].damping = 10.0


def apply_atec_direct_actuator_envelope(robot_cfg) -> None:
    """Apply the public B2W PPO actuator contract to direct learned control.

    The BASE_V2 adapter above deliberately limits wheel targets to 6 rad/s,
    but that boundary must not leak into a 16-D PPO whose wheel action scale
    is 5.0 and whose public reference allows 50 rad/s.  Keeping the contracts
    separate prevents an upstream action from becoming indistinguishable
    after hidden actuator saturation.
    """

    wheels = robot_cfg.actuators["wheels"]
    wheels.effort_limit_sim = 20.0
    wheels.velocity_limit_sim = 50.0
    wheels.damping = 1.0
    wheels.friction = 0.01
    if hasattr(wheels, "armature"):
        wheels.armature = 0.01

    for name in ("M107-24-2", "2"):
        actuator = robot_cfg.actuators[name]
        actuator.stiffness = 160.0
        actuator.damping = 5.0
        actuator.friction = 0.01
        if hasattr(actuator, "armature"):
            actuator.armature = 0.01

    articulation = robot_cfg.spawn.articulation_props
    articulation.enabled_self_collisions = False
    articulation.solver_position_iteration_count = 4
    articulation.solver_velocity_iteration_count = 1


class FrozenBaseCommandAdapter:
    """Command-conditioned wheel provider used by upper HRL skills."""

    def __init__(
        self,
        env,
        *,
        wheel_radius: float = 0.11,
        track_width: float = 0.4693,
        turn_speed_gain: float = 28.0,
        max_ref_vx: float = 0.25,
        max_ref_wz: float = 0.10,
        max_wheel_speed: float = 6.0,
        max_wheel_accel: float = 4.0,
        vx_feedback_gain: float = 0.35,
        wz_feedback_gain: float = 0.20,
    ) -> None:
        self.env = env
        self.wheel_radius = float(wheel_radius)
        self.track_width = float(track_width)
        self.turn_speed_gain = float(turn_speed_gain)
        self.max_ref_vx = float(max_ref_vx)
        self.max_ref_wz = float(max_ref_wz)
        self.max_wheel_speed = float(max_wheel_speed)
        self.max_wheel_accel = float(max_wheel_accel)
        self.vx_feedback_gain = float(vx_feedback_gain)
        self.wz_feedback_gain = float(wz_feedback_gain)
        self._last_target = torch.zeros(
            env.num_envs, 4, device=env.device
        )

    def compute(self, command: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if command.shape != (self.env.num_envs, 3):
            raise ValueError(
                f"FrozenBaseCommandAdapter expects (N,3), got {tuple(command.shape)}"
            )
        robot = self.env.scene["robot"]
        requested = command[:, (0, 2)]
        vx = command[:, 0].clamp(-self.max_ref_vx, self.max_ref_vx)
        wz = command[:, 2].clamp(-self.max_ref_wz, self.max_ref_wz)
        clipped = torch.stack((vx, wz), dim=1)
        clipped_mask = (clipped - requested).abs().amax(dim=1)

        body_vx = robot.data.root_lin_vel_b[:, 0]
        body_wz = robot.data.root_ang_vel_b[:, 2]
        vx = (
            vx + self.vx_feedback_gain * (vx - body_vx)
        ).clamp(-self.max_ref_vx, self.max_ref_vx)
        wz = (
            wz + self.wz_feedback_gain * (wz - body_wz)
        ).clamp(-self.max_ref_wz, self.max_ref_wz)

        # Direct physical probes establish two independent joint-space bases:
        # forward=[+,+,+,+], positive-yaw=[+,-,-,+] in FL,FR,RL,RR order.
        # A single rear-axis sign flip cannot represent both bases: it made the
        # front and rear wheels fight during straight rolling.  Compose the
        # measured bases directly and keep this tensor in physical joint axes.
        forward = vx / self.wheel_radius
        turn = (
            0.5
            * self.track_width
            * self.turn_speed_gain
            * wz
            / self.wheel_radius
        )
        target = torch.stack(
            (
                forward + turn,
                forward - turn,
                forward - turn,
                forward + turn,
            ),
            dim=-1,
        )
        target = target.clamp(-self.max_wheel_speed, self.max_wheel_speed)
        target_pre_slew = target.detach().clone()

        max_delta = self.max_wheel_accel * float(self.env.step_dt)
        target = torch.maximum(
            torch.minimum(target, self._last_target + max_delta),
            self._last_target - max_delta,
        )
        self._last_target[:] = target
        diagnostics = {
            "requested": requested.detach(),
            "clipped": clipped.detach(),
            "clipped_magnitude": clipped_mask.detach(),
            "wheel_target_pre_slew": target_pre_slew,
            "wheel_target": target.detach(),
        }
        return target, diagnostics

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._last_target.zero_()
        else:
            self._last_target[env_ids] = 0.0
