"""Canonical ATEC B2-W + Piper asset and explicit policy-source profiles.

The official competition USD is the sole geometry, mass, inertia, collision,
and joint-interface baseline. A source-policy profile may change only the
initial posture and actuator dynamics required by that learned policy's ABI;
it must never be treated as a replacement robot asset.
"""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg


def _resolve_asset_root() -> Path:
    configured = os.environ.get("ATEC_ASSETS_MODEL_DIR")
    if configured:
        root = Path(configured).expanduser().resolve()
        if root.is_dir():
            return root
        raise FileNotFoundError(f"ATEC_ASSETS_MODEL_DIR does not exist: {root}")
    for parent in Path(__file__).resolve().parents:
        if parent.name == "tandem_hrl_current_progress":
            root = (
                parent.parent
                / "external_references"
                / "external"
                / "atec_robot_model"
            )
            if root.is_dir():
                return root
    raise FileNotFoundError(
        "ATEC robot assets are unavailable; set ATEC_ASSETS_MODEL_DIR"
    )


ATEC_ASSET_ROOT = _resolve_asset_root()
OFFICIAL_B2W_PIPER_USD = str(
    ATEC_ASSET_ROOT / "robot" / "b2w" / "b2w_piper.usda"
)

OFFICIAL_B2W_LEG_JOINTS = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
)
OFFICIAL_B2W_WHEEL_JOINTS = (
    "FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint",
)
OFFICIAL_PIPER_ARM_JOINTS = tuple(
    f"arm_joint{index}" for index in range(1, 9)
)
OFFICIAL_B2W_BASE_LINK = "base_link"
OFFICIAL_B2W_WHEEL_BODIES = (
    "FR_foot", "FL_foot", "RR_foot", "RL_foot",
)
OFFICIAL_PIPER_GRIPPER_BASE_LINK = "gripper_base"

# Audited invariants of the official competition USD.  These are deliberately
# kept separate from policy-source profiles: a checkpoint adapter may change
# reference posture or actuator gains, but it must never silently replace the
# competition robot's geometry, mass distribution, collisions, or joint ABI.
ATEC_B2W_PIPER_ASSET_CONTRACT = {
    "geometry_and_dynamics_authority": "ATEC2026_official_b2w_piper_usda",
    "body_count": 27,
    "joint_count": 26,
    "collision_prim_count": 23,
    "authored_mass_sum_kg": 87.08984375512227,
    "base_link": OFFICIAL_B2W_BASE_LINK,
    "wheel_bodies": OFFICIAL_B2W_WHEEL_BODIES,
    "leg_joints": OFFICIAL_B2W_LEG_JOINTS,
    "wheel_joints": OFFICIAL_B2W_WHEEL_JOINTS,
    "arm_joints": OFFICIAL_PIPER_ARM_JOINTS,
    "gripper_base_link": OFFICIAL_PIPER_GRIPPER_BASE_LINK,
    "allowed_policy_adapter_fields": (
        "initial_joint_posture",
        "actuator_gains",
        "action_scale_and_clip",
        "observation_and_action_order",
        "control_frequency",
    ),
    "forbidden_policy_adapter_fields": (
        "rigid_body_mass",
        "rigid_body_inertia",
        "collision_geometry",
        "joint_axis",
        "joint_topology",
    ),
}


ATEC_B2W_PIPER_CANONICAL_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=OFFICIAL_B2W_PIPER_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.78),
        joint_pos={
            ".*R_hip_joint": -0.1,
            ".*L_hip_joint": 0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "M107-24-2": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_thigh_.*"],
            effort_limit_sim=200.0,
            velocity_limit_sim=23.0,
            stiffness=160.0,
            damping=5.0,
            friction=0.01,
            armature=0.01,
        ),
        "2": ImplicitActuatorCfg(
            joint_names_expr=[".*_calf_.*"],
            effort_limit_sim=320.0,
            velocity_limit_sim=14.0,
            stiffness=160.0,
            damping=5.0,
            friction=0.01,
            armature=0.01,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=".*_foot_joint",
            effort_limit_sim=20.0,
            velocity_limit_sim=50.0,
            stiffness=0.0,
            # Match the public ATEC B2-W locomotion contract used by the
            # accepted Logic-TARS-derived flat Skills.
            damping=1.0,
            friction=0.01,
            armature=0.01,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr="arm_joint.*",
            effort_limit_sim=100.0,
            velocity_limit_sim=100.0,
            stiffness=80.0,
            damping=4.0,
            friction=0.01,
            armature=0.01,
        ),
    },
    soft_joint_pos_limit_factor=0.9,
)


# Necessary simulator/asset adapter for the public mjlab B2-W stair actor.
# The Piper links and official ATEC USD stay unchanged; only the B2-W leg
# reference posture and actuator dynamics are matched to the source policy.
ATEC_B2W_PIPER_MJLAB_242D_POLICY_PROFILE_CFG = ATEC_B2W_PIPER_CANONICAL_CFG.replace(
    init_state=ArticulationCfg.InitialStateCfg(
        # The official ATEC USD root frame is 0.20 m lower than the mjlab
        # MJCF frame.  Keep the previously measured 0.78 m USD spawn adapter;
        # copying the MJCF's 0.58 m caused immediate non-wheel contacts.
        pos=(0.0, 0.0, 0.78),
        joint_pos={
            ".*R_hip_joint": 0.1,
            ".*L_hip_joint": -0.1,
            ".*_thigh_joint": 0.9,
            ".*_calf_joint": -1.8,
            ".*_foot_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "mjlab_hip": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*"],
            effort_limit_sim=200.0,
            velocity_limit_sim=23.0,
            stiffness=100.0,
            damping=5.0,
            friction=0.01,
            armature=0.1,
        ),
        "mjlab_thigh": ImplicitActuatorCfg(
            joint_names_expr=[".*_thigh_.*"],
            effort_limit_sim=200.0,
            velocity_limit_sim=23.0,
            stiffness=100.0,
            damping=5.0,
            friction=0.01,
            armature=0.1,
        ),
        "mjlab_calf": ImplicitActuatorCfg(
            joint_names_expr=[".*_calf_.*"],
            effort_limit_sim=320.0,
            velocity_limit_sim=14.0,
            stiffness=160.0,
            damping=8.0,
            friction=0.01,
            armature=0.1,
        ),
        "wheels": ATEC_B2W_PIPER_CANONICAL_CFG.actuators["wheels"],
        "arms": ATEC_B2W_PIPER_CANONICAL_CFG.actuators["arms"],
    },
)
