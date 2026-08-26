"""Task-D easy curriculum using the same learned PPO hierarchy as Task A."""

from __future__ import annotations

import isaaclab.envs.mdp as mdp_core
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp as loco_mdp

from quadruped_arm.tasks.manager_based.maniploco.maniploco_env_cfg import HARD_BODY_CONTACT_SENSORS
from quadruped_arm.tasks.manager_based.maniploco.mdp.terminations import bad_contacts, base_height_low, base_tilt

from . import mdp
from .event_cfg import TANDEMMainlineEventCfg
from .navigation_skill_env_cfg import LearnedHierarchyNavigationActionsCfg, TANDEMUpperNavigationSkillEnvCfg
from .scene_cfg import TANDEMTaskDSceneCfg


@configclass
class TaskDEventsCfg(TANDEMMainlineEventCfg):
    reset_taskd_box = EventTerm(
        func=mdp_core.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.08, 0.08), "y": (-0.15, 0.15), "yaw": (-0.08, 0.08)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("taskd_box"),
        },
    )
    reset_taskd_buffers = EventTerm(func=mdp.reset_task_d_buffers, mode="reset")


@configclass
class TaskDObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        state = ObsTerm(func=mdp.learned_hierarchy_task_d_state)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class TaskDRewardsCfg:
    box_progress = RewTerm(func=mdp.task_d_box_progress, weight=150.0)
    robot_progress = RewTerm(func=mdp.task_d_robot_progress, weight=0.15)
    proximity = RewTerm(func=mdp.task_d_proximity, weight=0.35)
    alignment = RewTerm(func=mdp.task_d_alignment, weight=0.20)
    command_teacher = RewTerm(func=mdp.task_d_command_teacher_match, weight=10.0)
    success = RewTerm(func=mdp.task_d_success_reward, weight=35.0)
    stability = RewTerm(func=mdp.base_stability, weight=-4.0)
    policy_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    option_chatter = RewTerm(func=mdp.hierarchy_switch_cost, weight=-0.05)


@configclass
class TaskDTerminationsCfg:
    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.task_d_success)
    bad_contact = DoneTerm(
        func=bad_contacts,
        params={"sensor_names": HARD_BODY_CONTACT_SENSORS, "thresh": 10.0},
    )
    tilt = DoneTerm(func=base_tilt, params={"asset_cfg": SceneEntityCfg("robot"), "limit": 0.65})
    low_height = DoneTerm(func=base_height_low, params={"asset_cfg": SceneEntityCfg("robot"), "z_min": 0.24})


@configclass
class TANDEMTaskDLearnedHRLEnvCfg(TANDEMUpperNavigationSkillEnvCfg):
    """Flat/light-box curriculum stage before pit/platform randomization."""

    scene: TANDEMTaskDSceneCfg = TANDEMTaskDSceneCfg(num_envs=256, env_spacing=4.0)
    actions: LearnedHierarchyNavigationActionsCfg = LearnedHierarchyNavigationActionsCfg()
    observations: TaskDObservationsCfg = TaskDObservationsCfg()
    events: TaskDEventsCfg = TaskDEventsCfg()
    rewards: TaskDRewardsCfg = TaskDRewardsCfg()
    terminations: TaskDTerminationsCfg = TaskDTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 256
        self.episode_length_s = 35.0
        self.events.reset_root.params["pose_range"] = {
            "x": (-0.45, -0.20),
            "y": (-0.18, 0.18),
            "yaw": (-0.22, 0.22),
        }
