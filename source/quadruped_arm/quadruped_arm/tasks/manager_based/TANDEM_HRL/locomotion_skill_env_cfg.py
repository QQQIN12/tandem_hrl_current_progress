"""Velocity-conditioned locomotion Skill trained below Task decomposition."""

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from quadruped_arm.tasks.manager_based.maniploco.maniploco_env_cfg import (
    ManipLocoEnvCfg,
)

from . import mdp
from .controllers.frozen_base_adapter import (
    apply_validated_lower_actuator_envelope,
)
from .navigation_skill_env_cfg import (
    LEG_ACTION_SCALES,
    LEG_JOINTS,
    WHEEL_JOINTS,
)


@configclass
class LocomotionSkillActionsCfg:
    leg_pos = mdp.SupportWBCActionCfg(
        asset_name="robot",
        leg_joint_names=LEG_JOINTS,
        wheel_joint_names=WHEEL_JOINTS,
        leg_action_scales=LEG_ACTION_SCALES,
        wheel_velocity_scale=0.1,
        wheel_policy_limit=100.0,
        wheel_slew_per_step=100.0,
        # FrozenBaseCommandAdapter now emits measured physical joint-axis
        # targets directly: forward=[+,+,+,+], yaw+=[+,-,-,+].
        wheel_dir_signs=(1.0, 1.0, 1.0, 1.0),
        wheel_executor_mode="frozen_base_v2",
        support_gain=0.55,
        max_policy_joint_residual=0.0,
        max_turn_xy_relaxation=0.0,
        # Do not freeze the foot XY coordinates: yaw requires the learned
        # Skill to coordinate leg unloading and wheel differential motion.
        # The WBC still retains vertical support and joint-limit projection.
        support_xy_tracking_scale=0.0,
        wheel_coordinate_mode="independent_support",
        max_learned_unload_shift_m=0.08,
        max_learned_support_relaxation=0.75,
        max_learned_unload_joint_correction=0.14,
    )


@configclass
class LocomotionSkillObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(
            func=mdp.privileged_locomotion_state,
            history_length=1,
            flatten_history_dim=True,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class YawSymmetricLocomotionObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(
            func=mdp.canonical_yaw_locomotion_state,
            params={"gait_cycle_s": 0.80},
            history_length=1,
            flatten_history_dim=True,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class LocomotionSkillRewardsCfg:
    velocity_tracking = RewTerm(
        func=mdp.locomotion_velocity_tracking, weight=6.0
    )
    planar_velocity_error = RewTerm(
        func=mdp.locomotion_planar_velocity_error_l2, weight=0.0
    )
    yaw_tracking = RewTerm(func=mdp.locomotion_yaw_tracking, weight=4.0)
    yaw_error = RewTerm(func=mdp.locomotion_yaw_error_l2, weight=-8.0)
    yaw_progress = RewTerm(
        func=mdp.locomotion_yaw_signed_progress, weight=0.0
    )
    yaw_drift = RewTerm(func=mdp.yaw_only_linear_drift_l2, weight=0.0)
    command_alignment = RewTerm(
        func=mdp.locomotion_command_alignment, weight=1.5
    )
    yaw_load_transfer = RewTerm(
        func=mdp.yaw_load_redistribution,
        weight=2.0,
        params={"target_effective_support": 3.0},
    )
    support = RewTerm(func=mdp.support_fraction, weight=0.5)
    stability = RewTerm(func=mdp.base_stability, weight=-4.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.0045)
    leg_residual = RewTerm(func=mdp.leg_residual_l2, weight=-0.006)
    wheel_coordinate = RewTerm(
        func=mdp.wheel_coordinate_l2, weight=-0.002
    )
    support_allocation = RewTerm(
        func=mdp.support_allocation_l2, weight=-0.001
    )


@configclass
class TANDEMLocomotionSkillEnvCfg(ManipLocoEnvCfg):
    actions: LocomotionSkillActionsCfg = LocomotionSkillActionsCfg()
    observations: LocomotionSkillObservationsCfg = (
        LocomotionSkillObservationsCfg()
    )
    rewards: LocomotionSkillRewardsCfg = LocomotionSkillRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # A scratch actor must not receive the full historical leg/support
        # authority.  Start with bounded joint residuals and partial unloading;
        # later curriculum stages may widen these only after frozen gates pass.
        self.actions.leg_pos.max_policy_joint_residual = 0.05
        self.actions.leg_pos.max_learned_unload_shift_m = 0.08
        self.actions.leg_pos.max_learned_support_relaxation = 0.75
        self.actions.leg_pos.max_learned_unload_joint_correction = 0.14
        self.actions.leg_pos.support_projection_mode = "yaw_diagonal"
        self.actions.leg_pos.support_projection_gain = 4.0
        self.actions.leg_pos.support_projection_min_primary = 0.60
        self.actions.leg_pos.leg_symmetry_projection_enabled = True
        apply_validated_lower_actuator_envelope(self.scene.robot)
        self.scene.num_envs = 512
        self.episode_length_s = 12.0
        self.commands.ee_goal = None
        self.commands.locomotion = mdp.SkillVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(3.0, 5.0),
            heading_command=False,
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            debug_vis=False,
            ranges=mdp.SkillVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.45, 0.45),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-0.65, 0.65),
                heading=None,
            ),
        )
        self.events.init_priv = None
        self.events.reset_rewards = None


@configclass
class TANDEMFrozenBaseLocomotionSkillEnvCfg(TANDEMLocomotionSkillEnvCfg):
    """Stable engineering variant with learned leg/support ownership frozen."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.leg_pos.leg_executor_mode = "frozen_default"


@configclass
class TANDEMOperationalLocomotionSkillEnvCfg(TANDEMLocomotionSkillEnvCfg):
    """Straight-to-yaw curriculum inside the validated BASE_V2 envelope."""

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
        self.rewards.yaw_tracking.weight = 8.0
        self.rewards.yaw_error.weight = -100.0
        self.rewards.yaw_load_transfer.weight = 2.0
        self.rewards.yaw_load_transfer.params["command_threshold"] = 0.04
        self.rewards.yaw_load_transfer.params["target_effective_support"] = 2.0
        self.rewards.yaw_load_transfer.params["yaw_error_scale"] = 0.08
        self.rewards.stability.weight = -6.0
        self.rewards.action_rate.weight = -0.008


@configclass
class TANDEMYawSymmetricLocomotionSkillEnvCfg(
    TANDEMOperationalLocomotionSkillEnvCfg
):
    """Paired pure-yaw PPO stage with canonical mirrored observations."""

    observations: YawSymmetricLocomotionObservationsCfg = (
        YawSymmetricLocomotionObservationsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0
        self.actions.leg_pos.support_projection_mode = "yaw_diagonal_pair"
        self.actions.leg_pos.support_projection_gain = 4.0
        self.actions.leg_pos.leg_symmetry_projection_enabled = True
        self.actions.leg_pos.max_policy_joint_residual = 0.05

        self.commands.locomotion.resampling_time_range = (2.5, 4.0)
        self.commands.locomotion.stationary_fraction = 0.10
        self.commands.locomotion.yaw_only_fraction = 0.90
        self.commands.locomotion.straight_fraction = 0.0
        self.commands.locomotion.minimum_linear_speed = 0.0
        self.commands.locomotion.minimum_yaw_speed = 0.10
        self.commands.locomotion.paired_yaw_signs = True
        self.commands.locomotion.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.10, 0.10)

        self.rewards.velocity_tracking.weight = 2.0
        self.rewards.yaw_tracking.weight = 20.0
        self.rewards.yaw_tracking.params["tracking_scale"] = 0.08
        self.rewards.yaw_tracking.params["active_threshold"] = 0.04
        self.rewards.yaw_error.weight = -80.0
        self.rewards.yaw_progress.weight = 6.0
        self.rewards.yaw_progress.params["active_threshold"] = 0.04
        self.rewards.yaw_drift.weight = -20.0
        self.rewards.yaw_drift.params["active_threshold"] = 0.04
        self.rewards.command_alignment.weight = 5.0
        self.rewards.command_alignment.params.update(
            {
                "linear_threshold": 0.04,
                "yaw_threshold": 0.04,
                "linear_product_scale": 0.04,
                "yaw_product_scale": 0.01,
            }
        )
        self.rewards.yaw_load_transfer.weight = 2.0
        self.rewards.yaw_load_transfer.params.update(
            {
                "command_threshold": 0.04,
                "target_effective_support": 2.5,
                "yaw_error_scale": 0.08,
            }
        )
        self.rewards.support.weight = 0.20
        self.rewards.stability.weight = -8.0
        self.rewards.action_rate.weight = -0.01


@configclass
class TANDEMYawSymmetricExpandedLocomotionSkillEnvCfg(
    TANDEMYawSymmetricLocomotionSkillEnvCfg
):
    """Paired PPO repair spanning the Task-A correction-rate envelope."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.resampling_time_range = (4.0, 7.0)
        self.commands.locomotion.minimum_yaw_speed = 0.10
        self.commands.locomotion.ranges.ang_vel_z = (-0.20, 0.20)
        self.rewards.yaw_tracking.params["tracking_scale"] = 0.12
        self.rewards.yaw_error.weight = -120.0
        self.rewards.yaw_progress.weight = 8.0
        self.rewards.yaw_drift.weight = -30.0


@configclass
class TANDEMUnifiedLocomotionSkillEnvCfg(
    TANDEMYawSymmetricLocomotionSkillEnvCfg
):
    """One learned PPO skill for stand, straight, yaw, and arc commands.

    This stage intentionally keeps the 73-D canonical observation and 20-D
    learned action contract used by the yaw checkpoint, so a validated yaw
    policy can be fine-tuned instead of being replaced by separate scripted
    straight/turn branches.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.leg_pos.compact_policy_actions = True
        self.actions.leg_pos.leg_residual_yaw_gate_enabled = True
        self.actions.leg_pos.support_projection_min_primary = 0.60
        self.actions.leg_pos.max_policy_joint_residual = 0.05
        self.episode_length_s = 12.0
        self.commands.locomotion.resampling_time_range = (3.0, 5.0)
        self.commands.locomotion.stationary_fraction = 0.15
        self.commands.locomotion.yaw_only_fraction = 0.35
        self.commands.locomotion.straight_fraction = 0.25
        self.commands.locomotion.minimum_linear_speed = 0.12
        self.commands.locomotion.minimum_yaw_speed = 0.08
        self.commands.locomotion.paired_yaw_signs = True
        self.commands.locomotion.ranges.lin_vel_x = (-0.25, 0.25)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (-0.10, 0.10)

        # Explicit non-saturating errors close the observed loophole where the
        # yaw-only actor traded up to 0.35 m translation for yaw authority.
        self.rewards.velocity_tracking.weight = 12.0
        self.rewards.velocity_tracking.params.update(
            {"tracking_scale": 0.16, "active_threshold": 0.04}
        )
        self.rewards.planar_velocity_error.weight = -35.0
        self.rewards.yaw_tracking.weight = 20.0
        self.rewards.yaw_error.weight = -90.0
        self.rewards.yaw_progress.weight = 4.0
        self.rewards.yaw_drift.weight = -60.0
        self.rewards.command_alignment.weight = 6.0
        self.rewards.stability.weight = -10.0


@configclass
class TaskARoughLocomotionObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.task_a_rough_locomotion_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class TANDEMTaskARoughStraightLocomotionSkillEnvCfg(
    TANDEMUnifiedLocomotionSkillEnvCfg
):
    """ATEC flat-to-rough straight curriculum for the learned lower Skill."""

    observations: TaskARoughLocomotionObservationsCfg = (
        TaskARoughLocomotionObservationsCfg()
    )

    def __post_init__(self):
        from .task_a_env_cfg import TASK_A_TERRAIN_CFG

        self.scene.terrain = TASK_A_TERRAIN_CFG.replace(
            max_init_terrain_level=5
        )
        super().__post_init__()
        # Generated terrain cells have different world-z offsets; world-z is
        # not a valid fall criterion here. Tilt and hard contact remain active.
        self.terminations.low_height = None
        for _, sensor_cfg in vars(self.scene).items():
            if hasattr(sensor_cfg, "filter_prim_paths_expr"):
                sensor_cfg.filter_prim_paths_expr = []
        self.scene.num_envs = 128
        self.scene.env_spacing = 20.0
        # Keep this workspace's validated ZYB root height. The public B2W
        # Task-A asset uses 0.78 m, but transplanting that value makes this
        # robot free-fall into hard contact during the first reset.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.54)
        self.actions.leg_pos.terrain_adaptation_enabled = True
        self.actions.leg_pos.terrain_relief_gate_start_m = 0.015
        # Task-A rough cells measure about 0.06--0.07 m local relief in the
        # policy scan.  A 0.12 m full gate left the new terrain heads at only
        # 40--50% authority.  Flat cells remain exactly gated off by start_m.
        self.actions.leg_pos.terrain_relief_gate_full_m = 0.08
        self.actions.leg_pos.compact_policy_actions = False
        self.actions.leg_pos.wheel_residual_enabled = True
        # Public ATEC B2W policies learn four wheel channels at scale 5.0 and
        # leg offsets around 0.125--0.25 rad.  Retain our validated physical
        # feed-forward base, but give PPO comparable gated correction range.
        self.actions.leg_pos.max_wheel_residual_rad_s = 5.0
        self.actions.leg_pos.max_policy_joint_residual = 0.15
        self.commands.locomotion.stationary_fraction = 0.08
        self.commands.locomotion.yaw_only_fraction = 0.0
        self.commands.locomotion.straight_fraction = 0.92
        self.commands.locomotion.minimum_linear_speed = 0.12
        self.commands.locomotion.ranges.lin_vel_x = (0.12, 0.25)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        # The generic mixed-command reward gives a positive yaw-tracking
        # baseline when wz=0. At weight 20 over 12 s it contributed about 240
        # return and hid poor forward tracking. This stage must optimize the
        # physical quantity it is named for.
        self.rewards.velocity_tracking.weight = 20.0
        self.rewards.planar_velocity_error.weight = -60.0
        self.rewards.yaw_tracking.weight = 0.0
        self.rewards.yaw_error.weight = -12.0
        self.rewards.yaw_progress.weight = 0.0
        self.rewards.yaw_drift.weight = 0.0
        self.rewards.command_alignment.weight = 4.0
        self.rewards.yaw_load_transfer.weight = 0.0
        self.rewards.support.weight = 0.10
        self.rewards.stability.weight = -15.0
        self.rewards.action_rate.weight = -0.02


@configclass
class TANDEMTaskARoughOmniLocomotionSkillEnvCfg(
    TANDEMTaskARoughStraightLocomotionSkillEnvCfg
):
    """Second lower stage: rough-terrain stand, straight, yaw, and arcs."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.locomotion.stationary_fraction = 0.12
        self.commands.locomotion.yaw_only_fraction = 0.28
        self.commands.locomotion.straight_fraction = 0.30
        self.commands.locomotion.minimum_yaw_speed = 0.06
        self.commands.locomotion.ranges.lin_vel_x = (-0.25, 0.25)
        self.commands.locomotion.ranges.ang_vel_z = (-0.10, 0.10)
        self.rewards.velocity_tracking.weight = 12.0
        self.rewards.planar_velocity_error.weight = -35.0
        self.rewards.yaw_tracking.weight = 20.0
        self.rewards.yaw_error.weight = -90.0
        self.rewards.yaw_progress.weight = 4.0
        self.rewards.yaw_drift.weight = -60.0
        self.rewards.command_alignment.weight = 6.0
        self.rewards.yaw_load_transfer.weight = 2.0
        self.rewards.support.weight = 0.20
        self.rewards.stability.weight = -10.0
        self.rewards.action_rate.weight = -0.01
