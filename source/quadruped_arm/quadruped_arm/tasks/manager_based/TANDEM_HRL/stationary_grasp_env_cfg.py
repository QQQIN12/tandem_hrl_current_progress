"""Isolated arm-and-gripper training gate with a locked wheel-leg base."""

from __future__ import annotations

import isaaclab.envs.mdp as mdp_core
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as loco_mdp
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from quadruped_arm.tasks.manager_based.maniploco.mdp.terminations import (
    bad_contacts,
    base_height_low,
    base_tilt,
)
from quadruped_arm.tasks.manager_based.maniploco.maniploco_env_cfg import (
    HARD_BODY_CONTACT_SENSORS,
)

from . import mdp
from .event_cfg import TANDEMMainlineEventCfg, reset_validated_grasp_fixture
from .mdp.gripper_actions import TANDEMGripperActionCfg
from .mdp.stationary_grasp_actions import TANDEMStationaryBaseActionCfg
from .mdp.residual_grasp_actions import TANDEMResidualGraspActionCfg
from .mdp.residual_place_actions import TANDEMResidualPlaceActionCfg
from .navigation_skill_env_cfg import LEG_JOINTS, WHEEL_JOINTS
from .physical_scene_env_cfg import TANDEMPhysicalSceneEnvCfg


INITIAL_ARM_POSITION = (
    0.358049,
    1.173483,
    -0.613057,
    0.428305,
    -0.658628,
    0.785306,
)
INITIAL_GRIPPER_POSITION = (0.032451, -0.032904)


@configclass
class TANDEMStationaryGraspActionsCfg:
    """Policy owns six arm joints and one physical gripper coordinate."""

    base_lock = TANDEMStationaryBaseActionCfg(
        asset_name="robot",
        leg_joint_names=LEG_JOINTS,
        wheel_joint_names=WHEEL_JOINTS,
    )
    arm_pos = JointPositionActionCfg(
        asset_name="robot",
        joint_names=[f"joint{index}" for index in range(1, 7)],
        scale={
            "joint1": 0.8,
            "joint2": 1.5,
            "joint3": 0.8,
            "joint4": 1.5,
            "joint5": 1.6,
            "joint6": 0.8,
        },
        use_default_offset=True,
        preserve_order=True,
    )
    gripper = TANDEMGripperActionCfg(
        asset_name="robot",
        joint_names=["joint7", "joint8"],
        open_aperture=0.034,
        max_closure_delta=1.0,
    )


@configclass
class TANDEMStationaryGraspObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.stationary_grasp_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class TANDEMStationaryGraspRewardsCfg:
    # All positive terms are bounded in [0, 1].  The first smoke run records
    # their magnitudes before these algorithmic weights can be promoted.
    approach = RewTerm(func=mdp.grasp_approach, weight=1.0)
    bilateral = RewTerm(func=mdp.bilateral_contact, weight=4.0)
    balance = RewTerm(func=mdp.contact_balance, weight=2.0)
    lift_progress = RewTerm(func=mdp.object_lift_progress, weight=8.0)
    lift_success = RewTerm(func=mdp.object_lift_success, weight=20.0)
    base_motion = RewTerm(func=mdp.base_motion_cost, weight=-1.0)
    action_rate = RewTerm(func=mdp.stationary_action_rate, weight=-0.002)


@configclass
class TANDEMStationaryGraspTerminationsCfg:
    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    bad_contact = DoneTerm(
        func=bad_contacts,
        params={
            "sensor_names": HARD_BODY_CONTACT_SENSORS,
            "thresh": 10.0,
        },
    )
    tilt = DoneTerm(
        func=base_tilt,
        params={"asset_cfg": SceneEntityCfg("robot"), "limit": 0.65},
    )
    low_height = DoneTerm(
        func=base_height_low,
        params={"asset_cfg": SceneEntityCfg("robot"), "z_min": 0.24},
    )


@configclass
class TANDEMStationaryGraspEventCfg(TANDEMMainlineEventCfg):
    """Reset only inside the physically demonstrated grasp basin."""

    reset_root = EventTerm(
        func=mdp_core.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {
                "x": (-0.044, -0.044),
                "y": (-0.034, -0.034),
                "yaw": (-0.055, -0.055),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_joints = EventTerm(
        func=mdp_core.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )
    reset_object = EventTerm(
        func=mdp_core.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("grasp_object"),
            "pose_range": {
                "x": (-0.006, 0.006),
                "y": (-0.006, 0.006),
                "yaw": (-0.10, 0.10),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_left_finger_open = None
    reset_right_finger_open = None


@configclass
class TANDEMStationaryGraspEnvCfg(TANDEMPhysicalSceneEnvCfg):
    """Seven-action grasp-only gate; it makes no locomotion claim."""

    actions: TANDEMStationaryGraspActionsCfg = (
        TANDEMStationaryGraspActionsCfg()
    )
    observations: TANDEMStationaryGraspObservationsCfg = (
        TANDEMStationaryGraspObservationsCfg()
    )
    rewards: TANDEMStationaryGraspRewardsCfg = (
        TANDEMStationaryGraspRewardsCfg()
    )
    terminations: TANDEMStationaryGraspTerminationsCfg = (
        TANDEMStationaryGraspTerminationsCfg()
    )
    events: TANDEMStationaryGraspEventCfg = TANDEMStationaryGraspEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 256
        self.episode_length_s = 12.0
        self.scene.robot.init_state.joint_pos.update(
            {
                **{
                    f"joint{index + 1}": value
                    for index, value in enumerate(INITIAL_ARM_POSITION)
                },
                "joint7": INITIAL_GRIPPER_POSITION[0],
                "joint8": INITIAL_GRIPPER_POSITION[1],
            }
        )
        self.commands.locomotion.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.locomotion.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.locomotion.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.locomotion.rel_standing_envs = 1.0
        self.commands.locomotion.debug_vis = False
        self.commands.ee_goal.debug_vis = False


@configclass
class TANDEMResidualStationaryGraspActionsCfg:
    """Locked base plus seven bounded residuals around the nominal grasp."""

    base_lock = TANDEMStationaryBaseActionCfg(
        asset_name="robot",
        leg_joint_names=LEG_JOINTS,
        wheel_joint_names=WHEEL_JOINTS,
    )
    grasp_residual = TANDEMResidualGraspActionCfg(
        asset_name="robot",
        arm_joint_names=[f"joint{index}" for index in range(1, 7)],
        finger_joint_names=["joint7", "joint8"],
        finger_body_names=["link7", "link8"],
        arm_action_scales=(0.8, 1.5, 0.8, 1.5, 1.6, 0.8),
        arm_residual_scale=0.08,
        gripper_residual_scale=0.08,
    )


@configclass
class TANDEMResidualStationaryGraspObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.stationary_residual_grasp_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class TANDEMResidualStationaryGraspEnvCfg(TANDEMStationaryGraspEnvCfg):
    """PPO learns only a bounded correction around the nominal grasp Skill."""

    actions: TANDEMResidualStationaryGraspActionsCfg = (
        TANDEMResidualStationaryGraspActionsCfg()
    )
    observations: TANDEMResidualStationaryGraspObservationsCfg = (
        TANDEMResidualStationaryGraspObservationsCfg()
    )


@configclass
class TANDEMResidualStaticPlaceActionsCfg:
    """Conditional C1 place residual; C0 acquisition remains nominal."""

    base_lock = TANDEMStationaryBaseActionCfg(
        asset_name="robot",
        leg_joint_names=LEG_JOINTS,
        wheel_joint_names=WHEEL_JOINTS,
    )
    place_residual = TANDEMResidualPlaceActionCfg(
        asset_name="robot",
        arm_joint_names=[f"joint{index}" for index in range(1, 7)],
        finger_joint_names=["joint7", "joint8"],
        finger_body_names=["link7", "link8"],
        arm_action_scales=(0.8, 1.5, 0.8, 1.5, 1.6, 0.8),
        arm_residual_scale=0.08,
        gripper_residual_scale=0.08,
    )


@configclass
class TANDEMResidualStaticPlaceObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.stationary_residual_place_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class TANDEMResidualStaticPlaceRewardsCfg:
    approach = RewTerm(func=mdp.grasp_approach, weight=0.5)
    bilateral = RewTerm(func=mdp.bilateral_contact, weight=1.0)
    lift = RewTerm(func=mdp.object_lift_progress, weight=1.0)
    target_alignment = RewTerm(func=mdp.place_target_alignment, weight=4.0)
    target_support = RewTerm(func=mdp.place_target_support, weight=8.0)
    release = RewTerm(func=mdp.place_release_on_support, weight=12.0)
    settled = RewTerm(func=mdp.place_settled, weight=20.0)
    finger_platform_collision = RewTerm(
        func=mdp.place_finger_platform_collision, weight=-4.0
    )
    base_motion = RewTerm(func=mdp.base_motion_cost, weight=-1.0)
    action_rate = RewTerm(func=mdp.stationary_action_rate, weight=-0.0045)


@configclass
class TANDEMResidualStaticPlaceEnvCfg(TANDEMStationaryGraspEnvCfg):
    """Runbook C1 local-target Skill with a bounded learned residual."""

    actions: TANDEMResidualStaticPlaceActionsCfg = (
        TANDEMResidualStaticPlaceActionsCfg()
    )
    observations: TANDEMResidualStaticPlaceObservationsCfg = (
        TANDEMResidualStaticPlaceObservationsCfg()
    )
    rewards: TANDEMResidualStaticPlaceRewardsCfg = (
        TANDEMResidualStaticPlaceRewardsCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.target_platform.init_state.pos = (-0.40, 0.24, 0.70)
        self.episode_length_s = 30.0


@configclass
class TANDEMValidatedGraspResetEventCfg(TANDEMStationaryGraspEventCfg):
    """One reset-only, physically validated C0-to-C1 handoff fixture."""

    reset_root = EventTerm(
        func=reset_validated_grasp_fixture,
        mode="reset",
    )
    reset_joints = None
    reset_object = None


@configclass
class TANDEMResidualStaticPlaceGraspResetActionsCfg:
    base_lock = TANDEMStationaryBaseActionCfg(
        asset_name="robot",
        leg_joint_names=LEG_JOINTS,
        wheel_joint_names=WHEEL_JOINTS,
    )
    place_residual = TANDEMResidualPlaceActionCfg(
        asset_name="robot",
        arm_joint_names=[f"joint{index}" for index in range(1, 7)],
        finger_joint_names=["joint7", "joint8"],
        finger_body_names=["link7", "link8"],
        arm_action_scales=(0.8, 1.5, 0.8, 1.5, 1.6, 0.8),
        arm_residual_scale=0.08,
        gripper_residual_scale=0.08,
        start_from_validated_grasp_reset=True,
        validated_retention_closure=0.559050837,
        release_on_target_support=True,
        validated_contact_hold_steps=32,
        release_support_streak_steps=3,
        gate_descent_on_xy=False,
        descent_xy_tolerance_m=0.046,
        target_command_offset_xy=(0.0306, 0.0),
        release_xy_tolerance_m=0.05,
        # Seed 118: 0/64 retries triggered because all first supports were
        # already inside the 5 cm release window; placement loss was post-release.
        offcenter_retry_enabled=False,
        retry_lift_steps=50,
        retry_hold_steps=50,
        retry_descend_steps=100,
    )


@configclass
class TANDEMResidualStaticPlaceGraspResetEnvCfg(
    TANDEMResidualStaticPlaceEnvCfg
):
    """Runbook C1 stage-reset curriculum with no repeated C0 rollout."""

    actions: TANDEMResidualStaticPlaceGraspResetActionsCfg = (
        TANDEMResidualStaticPlaceGraspResetActionsCfg()
    )
    events: TANDEMValidatedGraspResetEventCfg = (
        TANDEMValidatedGraspResetEventCfg()
    )

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 15.0


@configclass
class TANDEMStaticPlaceStudentGraspResetEnvCfg(
    TANDEMResidualStaticPlaceGraspResetEnvCfg
):
    """Student-only C1 task: actor owns all six arm joints and gripper."""

    actions: TANDEMStationaryGraspActionsCfg = (
        TANDEMStationaryGraspActionsCfg()
    )
