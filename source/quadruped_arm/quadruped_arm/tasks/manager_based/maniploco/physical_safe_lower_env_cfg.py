"""Physically scaled, bounded lower-body teacher for TANDEM.

This task is intentionally separate from the earlier gain-8/gain-12
diagnostics.  The command box is mapped with ordinary differential-drive
kinematics, while the wheel actuator is given conservative simulation guards
so a reference-speed limit is not mistaken for an actual-speed guarantee.
"""

from isaaclab.utils import configclass

from .mobility_lower_env_cfg import MobilityLowerEnvCfg


@configclass
class PhysicalSafeLowerEnvCfg(MobilityLowerEnvCfg):
    """Low-speed physical wheel teacher with bounded actuation."""

    def __post_init__(self):
        super().__post_init__()

        # Freeze the arm and leg residual while identifying the safe wheel
        # command path.  Leg posture remains a strong support anchor.
        self.actions.arm_ik.max_joint_delta = 0.0
        self.actions.leg_pos.max_policy_residual = 0.0
        self.actions.leg_pos.posture_feedback_enabled = False
        self.actions.leg_pos.safety_gate_enabled = True
        self.actions.leg_pos.turn_coordination_enabled = False

        # Current asset calibration: positive joint velocity is the forward
        # direction for all four wheels.  Use the measured track width.
        self.actions.wheel_vel.wheel_dir_signs = (1.0, 1.0, 1.0, 1.0)
        self.actions.wheel_vel.track_width = 0.4693
        self.actions.wheel_vel.turn_speed_gain = 1.0
        self.actions.wheel_vel.max_ref_vx = 0.25
        self.actions.wheel_vel.max_ref_wz = 0.10
        self.actions.wheel_vel.max_wheel_speed = 3.0
        self.actions.wheel_vel.max_wheel_accel = 4.0
        self.actions.wheel_vel.residual_scale = 0.05
        self.actions.wheel_vel.vx_feedback_gain = 0.0
        self.actions.wheel_vel.wz_feedback_gain = 0.0
        self.actions.wheel_vel.turn_breakaway_wz = 0.0

        # These are simulation safety envelopes, not claims about the real
        # motor limits.  The physical reference is <=2.49 rad/s; the small
        # margin allows tracking without retaining the old 5 rad/s clamp.
        self.scene.robot.actuators["wheels"].effort_limit_sim = 8.0
        self.scene.robot.actuators["wheels"].velocity_limit_sim = 4.0
        self.scene.robot.actuators["wheels"].damping = 6.0

        # Keep the support joints at the stable-teacher gains during this
        # actuator identification stage.
        self.scene.robot.actuators["M107-24-2"].stiffness = 300.0
        self.scene.robot.actuators["M107-24-2"].damping = 10.0
        self.scene.robot.actuators["2"].stiffness = 300.0
        self.scene.robot.actuators["2"].damping = 10.0

        self.rewards.wheel_forward_use.params["wheel_dir_signs"] = (
            1.0,
            1.0,
            1.0,
            1.0,
        )
        self.rewards.wheel_turn_support.params["wheel_dir_signs"] = (
            1.0,
            1.0,
            1.0,
            1.0,
        )
        self.rewards.wheel_turn_support.params["track_width"] = 0.4693
        self.rewards.wheel_turn_support.params["wz_sign"] = 1.0
        self.rewards.teacher_ensemble_match.weight = 0.0

        self.commands.locomotion.ranges.lin_vel_x = (-0.25, 0.25)
        self.commands.locomotion.ranges.ang_vel_z = (-0.10, 0.10)


@configclass
class PhysicalSafeLearningLowerEnvCfg(PhysicalSafeLowerEnvCfg):
    """Safe teacher envelope with a small learnable leg residual."""

    def __post_init__(self):
        super().__post_init__()

        # Reintroduce only a bounded leg residual.  The safety gate blends
        # back to the default stance when tilt or height margin deteriorates.
        self.actions.leg_pos.max_policy_residual = 0.08
        self.actions.leg_pos.safety_gate_enabled = True
        self.actions.leg_pos.safety_tilt_soft_limit = 0.10
        self.actions.leg_pos.safety_tilt_gate_width = 0.03
        self.actions.leg_pos.safety_min_height = 0.30
        self.actions.leg_pos.safety_height_gate_width = 0.04

        # Keep the wheel residual smaller while the leg branch is learning;
        # the command-conditioned physical wheel teacher remains primary.
        self.actions.wheel_vel.residual_scale = 0.03


@configclass
class PhysicalSafeTeacherLearningLowerEnvCfg(PhysicalSafeLearningLowerEnvCfg):
    """Teacher-shielded safe student for bounded lower-body adaptation."""

    def __post_init__(self):
        super().__post_init__()
        # MultiTeacherVecEnv publishes the ZYB, conservative, and neutral
        # candidates.  This reward makes the shielded student stay near the
        # selected candidate while still allowing the base tracking rewards
        # to refine the residual policy.
        self.rewards.teacher_ensemble_match.weight = 0.25
        self.rewards.teacher_ensemble_match.params["sigma"] = 0.15


@configclass
class PhysicalSafeCommandTeacherLowerEnvCfg(PhysicalSafeLowerEnvCfg):
    """Deterministic four-wheel command teacher for the policy-path A/B.

    This changes only the action interpretation: the command is converted to
    bounded differential-wheel targets and PPO wheel residuals are disabled.
    The existing PhysicalSafe asset/actuator envelope is inherited unchanged.
    ``turn_speed_gain=8`` is one fixed migration hypothesis taken from the
    existing Stable/Mobility teacher profiles; it is not a parameter sweep.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_vel.turn_speed_gain = 8.0
        self.actions.wheel_vel.vx_feedback_gain = 0.35
        self.actions.wheel_vel.wz_feedback_gain = 0.20
        self.actions.wheel_vel.residual_scale = 0.0


@configclass
class PhysicalSafeCommandTeacherContactDiagLowerEnvCfg(
    PhysicalSafeCommandTeacherLowerEnvCfg
):
    """Command-teacher variant that records tangential contact forces.

    This is a read-only AUTH-CONTACT diagnostic.  It does not change the
    wheel executor, actuator limits, asset, or policy.  Isaac Lab's default
    ``net_forces_w`` contains normal forces only; enabling the optional
    friction-force buffer is required before diagnosing slip/contact authority.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.contact_forces.track_friction_forces = True
        self.scene.contact_forces.max_contact_data_count_per_prim = 8


@configclass
class PhysicalSafeCommandTeacherAssetGeometryLowerEnvCfg(
    PhysicalSafeCommandTeacherLowerEnvCfg
):
    """One bounded mixer A/B using the USD-derived nominal wheel track.

    The USD wheel joint anchors are at y=+/-0.19172999 m in the nominal
    asset, so this candidate uses 0.38346 m in the command mixer.  It does
    not alter the USD, contact material, actuator limits, or policy.  The
    candidate exists to test an action-geometry contract mismatch, not to
    sweep a physical parameter.
    """

    def __post_init__(self):
        super().__post_init__()
        asset_track_width = 0.38346
        self.actions.wheel_vel.track_width = asset_track_width
        self.rewards.wheel_turn_support.params["track_width"] = asset_track_width


@configclass
class PhysicalSafeCommandStudentLowerEnvCfg(
    PhysicalSafeTeacherLearningLowerEnvCfg
):
    """Frozen-support teacher/student bridge with bounded PPO residuals."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_vel.turn_speed_gain = 8.0
        self.actions.wheel_vel.vx_feedback_gain = 0.35
        self.actions.wheel_vel.wz_feedback_gain = 0.20
        self.actions.wheel_vel.residual_scale = 0.10


@configclass
class PhysicalSafeCommandJointStudentLowerEnvCfg(
    PhysicalSafeCommandStudentLowerEnvCfg
):
    """ATEC-inspired 12-leg + 4-wheel lower student.

    The deterministic command teacher remains the nominal wheel target, but
    PPO is allowed to learn the full lower-body coordination contract.  This
    is an action-capacity change, not a USD/actuator change: frozen arm and
    upper HRL layers remain outside the experiment, while legs may coordinate
    support and wheel residuals may correct the command response.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.leg_pos.max_policy_residual = 0.22
        self.actions.wheel_vel.residual_scale = 0.10

        # Fixed action-path shield for the joint student.  Keep the analytic
        # wheel command available, but attenuate learned leg/wheel residuals
        # when measured yaw rate runs materially beyond the command.  This is
        # a policy-safety rule, not a USD or actuator-parameter sweep.
        self.actions.leg_pos.command_rate_gate_enabled = True
        self.actions.leg_pos.command_rate_error_limit = 0.25
        self.actions.leg_pos.command_rate_gate_width = 0.08
        self.actions.wheel_vel.command_rate_gate_enabled = True
        self.actions.wheel_vel.command_rate_error_limit = 0.25
        self.actions.wheel_vel.command_rate_gate_width = 0.08


@configclass
class PhysicalSafeCommandLegOnlyStudentLowerEnvCfg(
    PhysicalSafeCommandJointStudentLowerEnvCfg
):
    """Policy-path ablation: learn leg coordination, keep wheel teacher fixed.

    This isolates whether the current student oscillation is introduced by
    the learned four-wheel residual.  The checkpoint/action shape is unchanged
    (12 leg + 4 wheel outputs), but the wheel residual is ignored by the
    command executor.  No USD, actuator, or physical-limit change is made.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_vel.residual_scale = 0.0


@configclass
class PhysicalSafeCommandBaseV2StudentLowerEnvCfg(
    PhysicalSafeCommandLegOnlyStudentLowerEnvCfg
):
    """Versioned lower action contract with command-signed leg symmetry.

    PPO learns the common stance and turn amplitude.  The executor projects
    left/right pairs into a yaw-command-signed differential subspace, so a
    wrong-quadrant sign cannot be memorized as a separate action convention.
    The wheel residual remains frozen and the USD/actuator envelope is
    inherited unchanged.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.leg_pos.base_v2_symmetry_projection_enabled = True
        self.actions.leg_pos.base_v2_command_name = "locomotion"
        self.actions.leg_pos.base_v2_command_basis = "wz"
        self.actions.leg_pos.base_v2_max_command_vx = 0.25
        self.actions.leg_pos.base_v2_max_command_wz = 0.10
        self.actions.leg_pos.base_v2_turn_sign = 1.0
        self.actions.leg_pos.base_v2_command_deadband = 0.01
        self.actions.leg_pos.base_v2_zero_command_freeze = True


@configclass
class PhysicalSafeCommandBaseV2CurvatureStudentLowerEnvCfg(
    PhysicalSafeCommandBaseV2StudentLowerEnvCfg
):
    """BASE_V2 structural A/B using the walking curvature command basis."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.leg_pos.base_v2_command_basis = "curvature"


@configclass
class PhysicalSafeCommandBaseV2ActualSpeedGuardLowerEnvCfg(
    PhysicalSafeCommandBaseV2StudentLowerEnvCfg
):
    """BASE_V2 with the existing measured-speed action safety guard.

    The current reference clamp limits the command target but does not
    guarantee the implicit drive's actual wheel velocity.  This candidate
    enables the already implemented measured-speed feedback brake at the
    action boundary.  It changes no USD, contact, actuator, damping, effort,
    stiffness, friction, or wheel geometry setting and requires no PPO
    retraining.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_vel.actual_speed_limit = 3.0
        self.actions.wheel_vel.actual_speed_brake_margin = 0.5


@configclass
class PhysicalSafeCommandBaseV2ProjectedJointAdaptLowerEnvCfg(
    PhysicalSafeCommandBaseV2StudentLowerEnvCfg
):
    """BASE_V2 support projection with a bounded symmetric wheel residual.

    The BASE_V2 acceptance run intentionally froze the wheel residual.  P1.3
    then showed that the analytic wheel command alone cannot remove all
    left/right yaw bias or braking transients.  This branch preserves the
    signed leg-pair projection and grants PPO only a side-averaged wheel
    residual, so it can learn a command-conditioned correction without
    reopening four independent wheel sign conventions.  No USD, contact,
    actuator, or physical-limit setting is changed here.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.teacher_ensemble_match.weight = 0.0
        self.actions.wheel_vel.residual_scale = 0.10
        self.actions.wheel_vel.residual_projection = "side_average"


@configclass
class PhysicalSafeCommandBaseV2TeacherWheelStudentLowerEnvCfg(
    PhysicalSafeCommandBaseV2StudentLowerEnvCfg
):
    """BASE_V2 with a privileged signed yaw teacher for wheel residuals.

    The failed side-average branch allowed PPO to inject common-mode wheel
    speed.  This branch instead uses a yaw-only action projection and a
    measured-rate teacher target during training.  The teacher is supplied by
    ``MultiTeacherVecEnv`` and is absent at deployment, so the resulting
    checkpoint is still evaluated as a student policy.  No USD/contact,
    actuator, or physical-limit setting is changed.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.teacher_ensemble_match.weight = 0.25
        self.rewards.teacher_ensemble_match.params["sigma"] = 0.15
        self.actions.wheel_vel.residual_scale = 0.03
        self.actions.wheel_vel.residual_projection = "yaw_only"
        self.actions.wheel_vel.teacher_residual_enabled = True


@configclass
class PhysicalSafeCommandBaseV2TeacherWheelStudentV2LowerEnvCfg(
    PhysicalSafeCommandBaseV2TeacherWheelStudentLowerEnvCfg
):
    """Yaw-authority continuation with a still-bounded learned differential.

    Multi-seed evaluation showed that the 0.03 rad/s residual scale was too
    small: positive yaw passed 9/12 but negative yaw only 3/12.  The policy
    remains restricted to the yaw-only symmetry subspace; this continuation
    only widens that learned residual to 0.12 rad/s and enables the existing
    measured-wheel-speed brake.  It does not change the robot asset, contacts,
    actuator effort limits, or the upper HRL contract.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_vel.residual_scale = 0.12
        self.actions.wheel_vel.actual_speed_limit = 4.0
        self.actions.wheel_vel.actual_speed_brake_margin = 0.75
        self.rewards.teacher_ensemble_match.weight = 0.50


@configclass
class PhysicalSafeCommandLegOnlyRateLimitedStudentLowerEnvCfg(
    PhysicalSafeCommandLegOnlyStudentLowerEnvCfg
):
    """Leg-only student with a fixed action-space target trust region."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.leg_pos.target_rate_limit_enabled = True
        self.actions.leg_pos.max_target_delta = 0.03


@configclass
class PhysicalSafeCommandLegOnlyCoordStudentLowerEnvCfg(
    PhysicalSafeCommandLegOnlyStudentLowerEnvCfg
):
    """Leg-only student plus a fixed command-conditioned hip symmetry term."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.leg_pos.turn_coordination_enabled = True
        self.actions.leg_pos.turn_hip_offset_gain = 0.08
        self.actions.leg_pos.turn_hip_offset_limit = 0.08
        self.actions.leg_pos.turn_signal_smoothing = 0.20


@configclass
class PhysicalSafeCommandProjectedJointStudentLowerEnvCfg(
    PhysicalSafeCommandJointStudentLowerEnvCfg
):
    """Joint student with a symmetry-preserving wheel residual projection."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_vel.residual_projection = "side_average"


@configclass
class PhysicalSafeGain3LowerEnvCfg(PhysicalSafeLowerEnvCfg):
    """Bounded yaw-authority ablation below the rejected gain-8 regime."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_vel.turn_speed_gain = 3.0


@configclass
class PhysicalSafeGain3ReverseYawLowerEnvCfg(PhysicalSafeGain3LowerEnvCfg):
    """Gain-3 sign ablation for the measured body-yaw convention."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_vel.wz_sign = -1.0


@configclass
class PhysicalSafeWheel5LowerEnvCfg(PhysicalSafeLowerEnvCfg):
    """Safety-instrumented diagnostic that permits a 5 rad/s wheel target."""

    def __post_init__(self):
        super().__post_init__()

        # Keep the measured low-level command box, but deliberately exercise
        # the requested 5 rad/s wheel-reference regime.  The gain is chosen
        # so the high wheel in the (+0.25 m/s, +0.10 rad/s) corner is about
        # 5 rad/s before the reference clamp.
        self.actions.wheel_vel.turn_speed_gain = 12.8
        self.actions.wheel_vel.max_wheel_speed = 5.0
        self.actions.wheel_vel.max_wheel_accel = 4.0
        self.actions.wheel_vel.residual_scale = 0.0
        self.actions.wheel_vel.actual_speed_limit = 5.0
        # Once measured speed crosses 5 rad/s, command zero effective wheel
        # speed until it comes back inside the envelope.  The previous 0.5
        # rad/s margin still allowed a loaded wheel to overshoot appreciably.
        self.actions.wheel_vel.actual_speed_brake_margin = 5.0

        # Keep the torque and posture envelope from PhysicalSafeLower, while
        # allowing the requested reference to reach the actuator path.  The
        # evaluator records actual velocity and applied torque separately.
        self.scene.robot.actuators["wheels"].velocity_limit_sim = 6.0


@configclass
class PhysicalSafeWheel5FeedbackLowerEnvCfg(PhysicalSafeWheel5LowerEnvCfg):
    """5-rad/s reference with bounded body-velocity feedback."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.wheel_vel.vx_feedback_gain = 0.15
        self.actions.wheel_vel.wz_feedback_gain = 0.50


@configclass
class PhysicalSafeWheel5CoordLowerEnvCfg(PhysicalSafeWheel5LowerEnvCfg):
    """5-rad/s wheel command with bounded command-conditioned hip support."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.leg_pos.turn_coordination_enabled = True
        self.actions.leg_pos.turn_command_name = "locomotion"
        self.actions.leg_pos.turn_max_vx = 0.25
        self.actions.leg_pos.turn_max_wz = 0.10
        self.actions.leg_pos.turn_hip_offset_gain = 0.08
        self.actions.leg_pos.turn_hip_offset_limit = 0.08
        self.actions.leg_pos.turn_hip_offset_sign = 1.0
        self.actions.leg_pos.turn_signal_smoothing = 0.20
        self.actions.leg_pos.turn_stiffness_enabled = False


@configclass
class PhysicalSafeWheel5LearningLowerEnvCfg(PhysicalSafeWheel5LowerEnvCfg):
    """Learnable lower body under the requested 5 rad/s wheel envelope."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.leg_pos.max_policy_residual = 0.08
        self.actions.leg_pos.safety_gate_enabled = True
        self.actions.leg_pos.safety_tilt_soft_limit = 0.10
        self.actions.leg_pos.safety_tilt_gate_width = 0.03
        self.actions.leg_pos.safety_min_height = 0.30
        self.actions.leg_pos.safety_height_gate_width = 0.04
        self.actions.wheel_vel.residual_scale = 0.03


@configclass
class PhysicalSafeWheel5TeacherLearningLowerEnvCfg(PhysicalSafeWheel5LearningLowerEnvCfg):
    """Multi-teacher student under the requested 5 rad/s envelope."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.teacher_ensemble_match.weight = 0.25
        self.rewards.teacher_ensemble_match.params["sigma"] = 0.15


@configclass
class PhysicalSafeWheel5WheelOnlyLearningLowerEnvCfg(PhysicalSafeWheel5LowerEnvCfg):
    """5-rad/s student with frozen support legs and learnable wheel residual."""

    def __post_init__(self):
        super().__post_init__()
        # Keep the leg branch at the explicitly frozen default posture.  Only
        # the four wheel residuals can adapt the command response.
        self.actions.leg_pos.max_policy_residual = 0.0
        self.actions.leg_pos.safety_gate_enabled = True
        self.actions.wheel_vel.residual_scale = 0.03


@configclass
class PhysicalSafeWheel5WheelOnlyTeacherLearningLowerEnvCfg(
    PhysicalSafeWheel5WheelOnlyLearningLowerEnvCfg
):
    """Teacher-shielded wheel-only student under the 5-rad/s envelope."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.teacher_ensemble_match.weight = 0.25
        self.rewards.teacher_ensemble_match.params["sigma"] = 0.15
