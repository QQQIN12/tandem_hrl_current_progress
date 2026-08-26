"""Bounded smoke for the Phase 2 arm/gripper action contract.

This test verifies only action ownership and target direction.  It does not
declare grasp success, does not move the object, and does not train PPO.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=2)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app = AppLauncher(args_cli).app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from quadruped_arm.tasks.manager_based.TANDEM_HRL.grasp_skill_env_cfg import (  # noqa: E402
    TANDEMGraspSkillEnvCfg,
)


def main() -> None:
    cfg = TANDEMGraspSkillEnvCfg()
    cfg.seed = 42
    cfg.scene.num_envs = int(args_cli.num_envs)
    cfg.scene.env_spacing = 4.0
    cfg.scene.robot.spawn.articulation_props.fix_root_link = True
    cfg.episode_length_s = 1.0e6
    if hasattr(cfg.events, "push"):
        cfg.events.push = None

    # Keep this wiring smoke deterministic: the arm channel is present, but
    # the event test itself still owns direct pose targets until IK is proven.
    cfg.actions.arm_ik.max_joint_delta = 0.0

    print("PHASE2_GRASP_ACTION_MARKER cfg_ready", flush=True)
    env = ManagerBasedRLEnv(cfg)
    print("PHASE2_GRASP_ACTION_MARKER env_constructed", flush=True)
    try:
        env.reset()
        action_dim = int(env.action_manager.total_action_dim)
        names = list(env.action_manager.active_terms)
        print(
            f"PHASE2_GRASP_ACTION_RESET action_dim={action_dim} terms={names}",
            flush=True,
        )
        open_action = torch.zeros(env.num_envs, action_dim, device=env.device)
        open_action[:, -1] = -1.0
        close_action = open_action.clone()
        close_action[:, -1] = 1.0
        for step in range(int(args_cli.steps)):
            action = open_action if step == 0 else close_action
            env.step(action)
            gripper = env.scene["robot"]
            ids, _ = gripper.find_joints(["joint7", "joint8"], preserve_order=True)
            ids = torch.as_tensor(ids, device=env.device, dtype=torch.long)
            term = env.action_manager.get_term("gripper")
            print(
                "PHASE2_GRASP_ACTION_RESULT "
                f"step={step} action_dim={action_dim} "
                f"closure={term._closure[0].item():.6f} "
                f"target={term._target[0].detach().cpu().tolist()} "
                f"q={gripper.data.joint_pos[0, ids].detach().cpu().tolist()} "
                f"lower_ignored={getattr(env, 'tandem_leg_policy_ignored')[0].item():.1f}",
                flush=True,
            )
    finally:
        env.close()
        app.close()


if __name__ == "__main__":
    main()
