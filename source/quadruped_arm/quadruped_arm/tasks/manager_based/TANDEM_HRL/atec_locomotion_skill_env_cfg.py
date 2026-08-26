"""ATEC-inspired learned Skill stages for TANDEM Task/Skill decomposition."""

from __future__ import annotations

from isaaclab.envs.mdp.actions import (
    JointPositionActionCfg,
    JointVelocityActionCfg,
)
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp as loco_mdp

from quadruped_arm.tasks.manager_based.maniploco.maniploco_env_cfg import (
    ManipLocoEnvCfg,
)

from . import mdp
from .controllers.frozen_base_adapter import (
    apply_atec_direct_actuator_envelope,
    apply_validated_lower_actuator_envelope,
)
from .mdp.atec_skill import ARM_JOINTS, LEG_JOINTS, WHEEL_JOINTS


LEG_ACTION_SCALE = {
    ".*_hip_joint": 0.125,
    "^(?!.*_hip_joint).*": 0.25,
}


@configclass
class ATECPureLegActionsCfg:
    leg_pos = JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(LEG_JOINTS),
        scale=LEG_ACTION_SCALE,
        use_default_offset=True,
        preserve_order=True,
    )
    wheel_hold = mdp.TANDEMFixedJointTargetActionCfg(
        asset_name="robot",
        joint_names=list(WHEEL_JOINTS),
        control_mode="velocity",
        velocity_target=0.0,
    )
    arm_hold = mdp.TANDEMFixedJointTargetActionCfg(
        asset_name="robot",
        joint_names=list(ARM_JOINTS),
        control_mode="position",
    )


@configclass
class ATECWheelLegActionsCfg:
    leg_pos = JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(LEG_JOINTS),
        scale=LEG_ACTION_SCALE,
        use_default_offset=True,
        preserve_order=True,
    )
    wheel_vel = JointVelocityActionCfg(
        asset_name="robot",
        joint_names=list(WHEEL_JOINTS),
        scale=3.0,
        clip={".*": (-20.0, 20.0)},
        use_default_offset=False,
        preserve_order=True,
    )
    arm_hold = mdp.TANDEMFixedJointTargetActionCfg(
        asset_name="robot",
        joint_names=list(ARM_JOINTS),
        control_mode="position",
    )


@configclass
class ATECCanonicalWheelLegActionsCfg:
    leg_pos = mdp.TANDEMCanonicalYawLegPositionActionCfg(
        asset_name="robot",
        joint_names=list(LEG_JOINTS),
        scale=LEG_ACTION_SCALE,
        use_default_offset=True,
        preserve_order=True,
    )
    wheel_vel = mdp.TANDEMCanonicalYawWheelVelocityActionCfg(
        asset_name="robot",
        joint_names=list(WHEEL_JOINTS),
        scale=5.0,
        clip={".*": (-20.0, 20.0)},
        use_default_offset=False,
        preserve_order=True,
    )
    arm_hold = mdp.TANDEMFixedJointTargetActionCfg(
        asset_name="robot",
        joint_names=list(ARM_JOINTS),
        control_mode="position",
    )


@configclass
class ATECCanonicalWheelLegOfficialActionsCfg:
    """Yaw-equivariant action ABI preserving active official wheel scale."""

    leg_pos = mdp.TANDEMCanonicalYawLegPositionActionCfg(
        asset_name="robot",
        joint_names=list(LEG_JOINTS),
        scale=LEG_ACTION_SCALE,
        use_default_offset=True,
        preserve_order=True,
    )
    wheel_vel = mdp.TANDEMCanonicalYawWheelVelocityActionCfg(
        asset_name="robot",
        joint_names=list(WHEEL_JOINTS),
        scale=5.0,
        clip={".*": (-20.0, 20.0)},
        use_default_offset=False,
        preserve_order=True,
    )
    arm_hold = mdp.TANDEMFixedJointTargetActionCfg(
        asset_name="robot",
        joint_names=list(ARM_JOINTS),
        control_mode="position",
    )


@configclass
class ATECWheelTeacherActionsCfg:
    leg_hold = mdp.TANDEMFixedJointTargetActionCfg(
        asset_name="robot",
        joint_names=list(LEG_JOINTS),
        control_mode="position",
    )
    wheel_vel = JointVelocityActionCfg(
        asset_name="robot",
        joint_names=list(WHEEL_JOINTS),
        scale=3.0,
        use_default_offset=False,
        preserve_order=True,
    )
    arm_hold = mdp.TANDEMFixedJointTargetActionCfg(
        asset_name="robot",
        joint_names=list(ARM_JOINTS),
        control_mode="position",
    )


@configclass
class ATECPureLegObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_pure_leg_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_pure_leg_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ATECWheelLegObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ATECCanonicalWheelLegObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_canonical_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_leg_canonical_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ATECWheelTeacherObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_teacher_policy_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        state = ObsTerm(func=mdp.atec_wheel_teacher_critic_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ATECLocomotionRewardsCfg:
    velocity_tracking = RewTerm(
        func=mdp.locomotion_velocity_tracking, weight=6.0
    )
    yaw_tracking = RewTerm(func=mdp.locomotion_yaw_tracking, weight=4.0)
    command_alignment = RewTerm(
        func=mdp.locomotion_command_alignment, weight=1.5
    )
    support = RewTerm(func=mdp.support_fraction, weight=0.5)
    stability = RewTerm(func=mdp.base_stability, weight=-4.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class ATECWheelTeacherRewardsCfg(ATECLocomotionRewardsCfg):
    teacher_match = RewTerm(
        func=mdp.learned_wheel_teacher_match,
        weight=3.0,
        params={"wheel_action_start": 0},
    )


@configclass
class ATECWheelTeacherOmniRewardsCfg(ATECLocomotionRewardsCfg):
    """Operational yaw teacher after the straight wheel curriculum."""

    teacher_match = RewTerm(
        func=mdp.learned_wheel_teacher_match,
        weight=5.0,
        params={"wheel_action_start": 0, "yaw_gain": 8.0, "sigma": 0.16},
    )


@configclass
class ATECWheelLegWarmupRewardsCfg(ATECLocomotionRewardsCfg):
    """Preserve the 4-D wheel teacher while validating the 16-D interface."""

    teacher_match = RewTerm(
        func=mdp.learned_wheel_teacher_match,
        weight=3.0,
        params={"wheel_action_start": 12},
    )
    leg_residual = RewTerm(func=mdp.leg_residual_l2, weight=-0.02)


@configclass
class ATECDirectWheelLegOmniRewardsCfg(ATECLocomotionRewardsCfg):
    """Reference-style end-to-end locomotion objective without a teacher."""

    # Public B2W locomotion recipes reward survival and strongly penalize
    # physical failure.  Without these terms PPO can reduce a dense tracking
    # cost by deliberately tilting early and truncating the episode.
    alive = RewTerm(func=loco_mdp.is_alive, weight=1.0)
    failed_termination = RewTerm(
        func=loco_mdp.is_terminated, weight=-1000.0
    )

    planar_velocity_error = RewTerm(
        func=mdp.locomotion_planar_velocity_error_l2, weight=-20.0
    )
    yaw_error = RewTerm(func=mdp.locomotion_yaw_error_l2, weight=-30.0)
    relative_yaw_error = RewTerm(
        func=mdp.locomotion_relative_yaw_error_l2, weight=-2.0
    )
    leg_action = RewTerm(func=mdp.leg_residual_l2, weight=-0.005)
    wheel_action = RewTerm(func=mdp.wheel_coordinate_l2, weight=-0.001)
    standing_action = RewTerm(
        func=mdp.locomotion_standing_action_l2, weight=-0.05
    )


@configclass
class ATECFixedTurnRewardsCfg(ATECDirectWheelLegOmniRewardsCfg):
    """Fixed-yaw objective with an explicit cost for unstable short options."""


@configclass
class TANDEMWheelTeacherSkillEnvCfg(ManipLocoEnvCfg):
    """4-D learned wheel Skill; analytic differential drive is training-only."""

    actions: ATECWheelTeacherActionsCfg = ATECWheelTeacherActionsCfg()
    observations: ATECWheelTeacherObservationsCfg = ATECWheelTeacherObservationsCfg()
    rewards: ATECWheelTeacherRewardsCfg = ATECWheelTeacherRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        apply_validated_lower_actuator_envelope(self.scene.robot)
        self.scene.num_envs = 512
        self.episode_length_s = 12.0
        self.commands.ee_goal = None
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(6.0, 10.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.20,
            yaw_only_fraction=0.0,
            straight_fraction=0.80,
            minimum_linear_speed=0.12,
            minimum_yaw_speed=0.0,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.12, 0.45),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
        self.events.init_priv = None
        self.events.reset_rewards = None
        self.rewards.action_rate.weight = -0.01


@configclass
class TANDEMWheelTeacherOmniSkillEnvCfg(TANDEMWheelTeacherSkillEnvCfg):
    """Learned 4-D wheel policy for the validated low-speed omni envelope."""

    rewards: ATECWheelTeacherOmniRewardsCfg = ATECWheelTeacherOmniRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.15
        self.commands.locomotion.yaw_only_fraction = 0.35
        self.commands.locomotion.straight_fraction = 0.25
        self.commands.locomotion.minimum_linear_speed = 0.10
        self.commands.locomotion.minimum_yaw_speed = 0.06
        self.commands.locomotion.ranges.lin_vel_x = (-0.25, 0.25)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.12, 0.12)
        self.rewards.action_rate.weight = -0.02


@configclass
class TANDEMPureLegSkillEnvCfg(ManipLocoEnvCfg):
    """12-D learned teacher stage with zero wheel targets and frozen arm."""

    actions: ATECPureLegActionsCfg = ATECPureLegActionsCfg()
    observations: ATECPureLegObservationsCfg = ATECPureLegObservationsCfg()
    rewards: ATECLocomotionRewardsCfg = ATECLocomotionRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        apply_validated_lower_actuator_envelope(self.scene.robot)
        self.scene.num_envs = 512
        self.episode_length_s = 12.0
        self.commands.ee_goal = None
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(6.0, 10.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.20,
            yaw_only_fraction=0.0,
            straight_fraction=0.80,
            minimum_linear_speed=0.12,
            minimum_yaw_speed=0.0,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.12, 0.45),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
        self.events.init_priv = None
        self.events.reset_rewards = None
        # ManipLocoEnvCfg rewrites known legacy reward names in super().
        # Reassert the explicit ATEC Skill contract after that inheritance pass.
        self.rewards.action_rate.weight = -0.01


@configclass
class TANDEMWheelLegWarmupSkillEnvCfg(ManipLocoEnvCfg):
    """16-D student warm-up with the same forward/standing task as its teacher."""

    actions: ATECWheelLegActionsCfg = ATECWheelLegActionsCfg()
    observations: ATECWheelLegObservationsCfg = ATECWheelLegObservationsCfg()
    rewards: ATECWheelLegWarmupRewardsCfg = ATECWheelLegWarmupRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        apply_validated_lower_actuator_envelope(self.scene.robot)
        self.scene.num_envs = 512
        self.episode_length_s = 12.0
        self.commands.ee_goal = None
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(6.0, 10.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            stationary_fraction=0.20,
            yaw_only_fraction=0.0,
            straight_fraction=0.80,
            minimum_linear_speed=0.12,
            minimum_yaw_speed=0.0,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(0.12, 0.45),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
        self.events.init_priv = None
        self.events.reset_rewards = None
        self.rewards.action_rate.weight = -0.01


@configclass
class TANDEMDirectWheelLegOmniSkillEnvCfg(TANDEMWheelLegWarmupSkillEnvCfg):
    """ATEC-style flat 16-D PPO baseline with full leg/wheel ownership.

    This deliberately bypasses the frozen wheel adapter, WBC, support-action
    projection, terrain gate, and analytic wheel teacher.  It is the control
    experiment for deciding whether that extra stack is hurting locomotion.
    """

    rewards: ATECDirectWheelLegOmniRewardsCfg = (
        ATECDirectWheelLegOmniRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        # Direct PPO owns all 16 physical channels and therefore uses the
        # public B2W actuator range, not the legacy BASE_V2 command adapter's
        # hidden 6 rad/s wheel ceiling and stiff 300/10 leg gains.
        apply_atec_direct_actuator_envelope(self.scene.robot)
        # Match the official ATEC wheel-action semantics and Logic-TARS B2W
        # training interface: four independently learned wheel velocities.
        self.actions.wheel_vel.scale = 5.0
        self.scene.num_envs = 512
        self.commands.locomotion.resampling_time_range = (3.0, 5.0)
        self.commands.locomotion.stationary_fraction = 0.15
        self.commands.locomotion.yaw_only_fraction = 0.30
        self.commands.locomotion.straight_fraction = 0.30
        self.commands.locomotion.minimum_linear_speed = 0.10
        self.commands.locomotion.minimum_yaw_speed = 0.06
        self.commands.locomotion.paired_yaw_signs = True
        self.commands.locomotion.ranges.lin_vel_x = (-0.25, 0.25)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.12, 0.12)
        self.rewards.velocity_tracking.weight = 8.0
        self.rewards.yaw_tracking.weight = 8.0
        self.rewards.command_alignment.weight = 2.0
        self.rewards.support.weight = 0.0
        self.rewards.stability.weight = -8.0
        self.rewards.action_rate.weight = -0.01


@configclass
class TANDEMDirectWheelLegCanonicalOmniSkillEnvCfg(
    TANDEMDirectWheelLegOmniSkillEnvCfg
):
    """Low-speed omni curriculum with exact left/right yaw equivariance."""

    actions: ATECCanonicalWheelLegActionsCfg = ATECCanonicalWheelLegActionsCfg()
    observations: ATECCanonicalWheelLegObservationsCfg = (
        ATECCanonicalWheelLegObservationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.25
        self.commands.locomotion.yaw_only_fraction = 0.30
        self.commands.locomotion.straight_fraction = 0.30


@configclass
class TANDEMDirectWheelLegYawBootstrapSkillEnvCfg(
    TANDEMDirectWheelLegOmniSkillEnvCfg
):
    """High-authority yaw curriculum before low-speed Task-A fine-tuning.

    Public B2W locomotion baselines train with yaw commands on the order of
    +/-1 to +/-2 rad/s.  The ZYB differential wheel basis has almost no yaw
    authority at a fixed stance, so a +/-0.12-only curriculum gives PPO too
    little signal to discover leg unloading/stepping.  This stage deliberately
    makes pure yaw dominant; a later stage narrows the command range again.
    """

    # Match the public B2W PPO contract: one signed policy learns both yaw
    # directions directly.  The complete B2-W + Piper assembly is not exactly
    # sagittally symmetric, so forcing canonical reflection transfers the
    # wrong physical compensation into the opposite direction.
    actions: ATECWheelLegActionsCfg = ATECWheelLegActionsCfg()
    observations: ATECWheelLegObservationsCfg = ATECWheelLegObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.10
        self.commands.locomotion.yaw_only_fraction = 0.60
        self.commands.locomotion.straight_fraction = 0.20
        self.commands.locomotion.minimum_yaw_speed = 0.40
        self.commands.locomotion.ranges.ang_vel_z = (-1.0, 1.0)
        # Bootstrap follows the public B2W objective shape: positive tracking
        # is the main signal.  Large dense negative tracking errors made early
        # termination economically preferable even with a failure penalty.
        self.rewards.planar_velocity_error.weight = -2.0
        self.rewards.yaw_tracking.weight = 12.0
        self.rewards.command_alignment.weight = 3.0
        self.rewards.yaw_error.weight = -1.0
        self.rewards.yaw_error.params = {"error_limit": 2.0}
        self.rewards.relative_yaw_error.weight = 0.0


@configclass
class TANDEMDirectWheelLegYawIntermediateSkillEnvCfg(
    TANDEMDirectWheelLegYawBootstrapSkillEnvCfg
):
    """Intermediate yaw scale between emergence and Task-A fine-tuning."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.10
        self.commands.locomotion.yaw_only_fraction = 0.50
        self.commands.locomotion.straight_fraction = 0.25
        self.commands.locomotion.minimum_yaw_speed = 0.15
        self.commands.locomotion.ranges.ang_vel_z = (-0.40, 0.40)
        self.rewards.yaw_tracking.weight = 10.0
        self.rewards.yaw_error.weight = -20.0
        self.rewards.yaw_error.params = {"error_limit": 1.0}


@configclass
class TANDEMDirectWheelLegTurnLeftSkillEnvCfg(
    TANDEMDirectWheelLegYawIntermediateSkillEnvCfg
):
    """Positive-yaw option policy for a learned HRL Skill bank.

    The complete B2W + Piper assembly is not guaranteed to be sagittally
    symmetric.  A dedicated option therefore retains the useful canonical
    coordinate contract without forcing one set of weights to compensate both
    physical directions.  The high-level policy, not a scripted FSM, chooses
    and terminates this option.
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.10
        self.commands.locomotion.yaw_only_fraction = 0.90
        self.commands.locomotion.straight_fraction = 0.0
        self.commands.locomotion.minimum_yaw_speed = 0.12
        self.commands.locomotion.paired_yaw_signs = False
        self.commands.locomotion.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.12, 0.40)
        # Relative error over-amplifies small commands and produced a measured
        # asymmetric overshoot in the universal policy.  The public ATEC PPO
        # baseline uses an exponential yaw tracker; keep that plus bounded
        # absolute error for this sign-specific option.
        self.rewards.relative_yaw_error.weight = 0.0


@configclass
class TANDEMDirectWheelLegTurnRightSkillEnvCfg(
    TANDEMDirectWheelLegOmniSkillEnvCfg
):
    """Negative-yaw option with fully learnable asymmetric compensation.

    Unlike TurnLeft, this branch deliberately does not inherit the canonical
    observation/action reflection.  Fixed-seed gates showed that the reflected
    policy mixed severe overshoot with near-zero response on the physical
    right turn.  A signed policy can represent the compensation required by
    the complete, potentially asymmetric B2W + Piper assembly.
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.10
        self.commands.locomotion.yaw_only_fraction = 0.90
        self.commands.locomotion.straight_fraction = 0.0
        self.commands.locomotion.minimum_yaw_speed = 0.12
        self.commands.locomotion.paired_yaw_signs = False
        self.commands.locomotion.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.40, -0.12)
        self.rewards.yaw_tracking.weight = 10.0
        self.rewards.command_alignment.weight = 3.0
        self.rewards.yaw_error.weight = -20.0
        self.rewards.yaw_error.params = {"error_limit": 1.0}
        self.rewards.relative_yaw_error.weight = 0.0


@configclass
class TANDEMDirectWheelLegFixedTurnLeftSkillEnvCfg(
    TANDEMDirectWheelLegTurnLeftSkillEnvCfg
):
    """Fixed-rate learned HRL option; the upper policy learns termination."""

    rewards: ATECFixedTurnRewardsCfg = ATECFixedTurnRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.0
        self.commands.locomotion.yaw_only_fraction = 1.0
        self.commands.locomotion.straight_fraction = 0.0
        self.commands.locomotion.minimum_yaw_speed = 0.20
        self.commands.locomotion.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.20, 0.20)
        self.rewards.velocity_tracking.weight = 10.0
        self.rewards.yaw_tracking.weight = 20.0
        self.rewards.command_alignment.weight = 0.0
        self.rewards.planar_velocity_error.weight = -30.0
        self.rewards.yaw_error.weight = -60.0
        self.rewards.yaw_error.params = {"error_limit": 0.8}
        self.rewards.relative_yaw_error.weight = 0.0
        self.rewards.stability.weight = -12.0


@configclass
class TANDEMDirectWheelLegFixedSlowTurnLeftSkillEnvCfg(
    TANDEMDirectWheelLegFixedTurnLeftSkillEnvCfg
):
    """Stable low-rate left option with scale-free yaw supervision."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.minimum_yaw_speed = 0.05
        self.commands.locomotion.ranges.ang_vel_z = (0.05, 0.05)
        self.rewards.relative_yaw_error.weight = -30.0
        self.rewards.relative_yaw_error.params = {
            "active_threshold": 0.02,
            "relative_error_limit": 2.0,
        }


@configclass
class TANDEMDirectWheelLegFixedSlowTurnRightSkillEnvCfg(
    TANDEMDirectWheelLegTurnRightSkillEnvCfg
):
    """Independent non-canonical right option for the asymmetric assembly."""

    rewards: ATECFixedTurnRewardsCfg = ATECFixedTurnRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.0
        self.commands.locomotion.yaw_only_fraction = 1.0
        self.commands.locomotion.straight_fraction = 0.0
        self.commands.locomotion.minimum_yaw_speed = 0.05
        self.commands.locomotion.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.05, -0.05)
        self.rewards.velocity_tracking.weight = 10.0
        self.rewards.yaw_tracking.weight = 20.0
        self.rewards.command_alignment.weight = 0.0
        self.rewards.planar_velocity_error.weight = -30.0
        self.rewards.yaw_error.weight = -60.0
        self.rewards.yaw_error.params = {"error_limit": 0.8}
        self.rewards.relative_yaw_error.weight = -30.0
        self.rewards.relative_yaw_error.params = {
            "active_threshold": 0.02,
            "relative_error_limit": 2.0,
        }
        self.rewards.stability.weight = -12.0


@configclass
class TANDEMDirectWheelLegFixedSlowTurnRightCanonicalShortSkillEnvCfg(
    TANDEMDirectWheelLegFixedSlowTurnLeftSkillEnvCfg
):
    """Right-specific canonical policy trained at the HRL option horizon."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.ranges.ang_vel_z = (-0.05, -0.05)
        self.episode_length_s = 2.4


@configclass
class TANDEMWheelLegSkillEnvCfg(TANDEMWheelLegWarmupSkillEnvCfg):
    """16-D learned locomotion Skill for Task-issued forward/yaw commands."""

    def __post_init__(self):
        super().__post_init__()
        # Teacher supervision remains training-only; deployment still executes
        # the learned 16-D actor without an analytic action path.
        self.rewards.teacher_match.weight = 3.0
        self.commands.locomotion.stationary_fraction = 0.15
        self.commands.locomotion.yaw_only_fraction = 0.20
        self.commands.locomotion.straight_fraction = 0.45
        self.commands.locomotion.minimum_linear_speed = 0.12
        self.commands.locomotion.minimum_yaw_speed = 0.16
        self.commands.locomotion.ranges.lin_vel_x = (-0.45, 0.45)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.65, 0.65)
