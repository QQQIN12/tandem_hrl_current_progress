"""Validate Gym task and RSL-RL runner registration under Kit."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print("TANDEM_TASK_REGISTRATION_SMOKE_MARKER app_ready", flush=True)

import gymnasium as gym  # noqa: E402

import quadruped_arm.tasks  # noqa: F401,E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

TASKS = (
    "TANDEM-HRL-LocomotionSkill-v0",
    "TANDEM-HRL-NavigationSkill-v0",
    "TANDEM-HRL-FrozenBaseLocomotion-v0",
    "TANDEM-HRL-FrozenBaseNavigation-v0",
    "TANDEM-HRL-UpperNavigationSkill-v0",
    "TANDEM-HRL-UpperTeacherNavigationSkill-v0",
    "TANDEM-HRL-UpperPrivilegedCriticNavigationSkill-v0",
)
try:
    for task_id in TASKS:
        spec = gym.spec(task_id)
        env_cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
        runner_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
        print(
            "TANDEM_TASK_REGISTRATION "
            f"task={task_id} entry={spec.entry_point} "
            f"env_cfg={type(env_cfg).__name__} "
            f"runner_cfg={type(runner_cfg).__name__}",
            flush=True,
        )
    print(
        "TANDEM_TASK_REGISTRATION_SMOKE status=0 "
        f"tasks={len(TASKS)}",
        flush=True,
    )
finally:
    app.close()
