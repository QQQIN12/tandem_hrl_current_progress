"""Upper-HRL action term for the validated lower locomotion executor.

The upper policy owns a normalized two-dimensional command action.  It does
not write wheel or leg targets directly.  The command is copied into the
existing ``locomotion`` command term before the lower BASE_V2 executor runs,
so the action graph has an explicit command-to-executor boundary.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


class TANDEMCommandAction(ActionTerm):
    """Map normalized upper actions to the lower locomotion command packet."""

    cfg: TANDEMCommandActionCfg

    def __init__(self, cfg: TANDEMCommandActionCfg, env) -> None:
        super().__init__(cfg, env)
        if cfg.max_vx <= 0.0 or cfg.max_wz <= 0.0:
            raise ValueError("upper command limits must be positive")
        self._raw_actions = torch.zeros(
            self.num_envs, 2, device=self.device
        )
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._command_packet = torch.zeros(
            self.num_envs, 3, device=self.device
        )
        self._env.tandem_hrl_command_action = torch.zeros_like(
            self._raw_actions
        )
        self._env.tandem_hrl_command_packet = torch.zeros_like(
            self._command_packet
        )

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def _command_tensor(self) -> tuple[object, torch.Tensor]:
        term = self._env.command_manager.get_term(self.cfg.command_name)
        command = getattr(term, "_command", None)
        if not torch.is_tensor(command):
            command = getattr(term, "vel_command_b", None)
        if not torch.is_tensor(command) or command.ndim != 2:
            raise RuntimeError(
                "upper HRL command action requires a writable 2-D locomotion command tensor"
            )
        if command.shape[0] != self.num_envs or command.shape[1] < 3:
            raise RuntimeError(
                "upper HRL command action requires a 3-D command packet"
            )
        return term, command

    @staticmethod
    def _update_command_context(
        term: object, command: torch.Tensor, packet: torch.Tensor
    ) -> None:
        """Keep legacy hierarchy packets synchronized with the command."""

        command[:, :3] = packet
        standing = packet[:, 0].abs() + packet[:, 2].abs() <= 1.0e-6
        is_standing = getattr(term, "is_standing_env", None)
        if torch.is_tensor(is_standing) and is_standing.shape[0] == packet.shape[0]:
            is_standing[:] = standing

        tau_up = getattr(term, "tau_up_packet", None)
        if torch.is_tensor(tau_up) and tau_up.shape[1] >= 14:
            tau_up[:, 12] = packet[:, 0]
            tau_up[:, 13] = packet[:, 2]

        hierarchy_context = getattr(term, "hierarchy_context", None)
        if (
            torch.is_tensor(hierarchy_context)
            and hierarchy_context.shape[1] >= 11
        ):
            hierarchy_context[:, 9] = packet[:, 0]
            hierarchy_context[:, 10] = packet[:, 2]

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape[-1] != 2:
            raise ValueError(
                f"Expected 2 upper command actions, got {actions.shape[-1]}"
            )
        normalized = torch.nan_to_num(
            actions, nan=0.0, posinf=1.0, neginf=-1.0
        ).clamp(-1.0, 1.0)
        self._raw_actions[:] = normalized
        self._processed_actions[:] = normalized

        self._command_packet.zero_()
        self._command_packet[:, 0] = normalized[:, 0] * float(self.cfg.max_vx)
        self._command_packet[:, 2] = normalized[:, 1] * float(self.cfg.max_wz)
        term, command = self._command_tensor()
        self._update_command_context(term, command, self._command_packet)
        self._env.tandem_hrl_command_action[:] = normalized.detach()
        self._env.tandem_hrl_command_packet[:] = self._command_packet.detach()

    def apply_actions(self) -> None:
        # This term owns only the command packet.  The following lower action
        # term applies joint targets during the same environment step.
        return None

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(
                self.num_envs, device=self.device, dtype=torch.long
            )
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._command_packet[ids] = 0.0
        self._env.tandem_hrl_command_action[ids] = 0.0
        self._env.tandem_hrl_command_packet[ids] = 0.0
        term, command = self._command_tensor()
        command[ids, :3] = 0.0
        is_standing = getattr(term, "is_standing_env", None)
        if torch.is_tensor(is_standing):
            is_standing[ids] = True
        tau_up = getattr(term, "tau_up_packet", None)
        if torch.is_tensor(tau_up) and tau_up.shape[1] >= 14:
            tau_up[ids, 12:14] = 0.0
        hierarchy_context = getattr(term, "hierarchy_context", None)
        if (
            torch.is_tensor(hierarchy_context)
            and hierarchy_context.shape[1] >= 11
        ):
            hierarchy_context[ids, 9:11] = 0.0


@configclass
class TANDEMCommandActionCfg(ActionTermCfg):
    """Normalized upper command contract used by the HRL gate."""

    class_type: type[ActionTerm] = TANDEMCommandAction
    command_name: str = "locomotion"
    max_vx: float = 0.25
    max_wz: float = 0.10


class TANDEMLearnedHierarchyCommandAction(ActionTerm):
    """Learn Task, Skill, both terminations, and a bounded base subgoal.

    The PPO action is ``4 task logits + N skill logits + 2 task
    subgoal + 2 skill parameters + 2 independent termination logits``.
    Options change only on learned semi-Markov termination decisions (apart
    from a maximum-dwell safety bound); simulator state never advances phases.
    """

    cfg: "TANDEMLearnedHierarchyCommandActionCfg"
    def __init__(self, cfg: "TANDEMLearnedHierarchyCommandActionCfg", env) -> None:
        super().__init__(cfg, env)
        if cfg.max_vx <= 0.0 or cfg.max_wz <= 0.0:
            raise ValueError("hierarchy command limits must be positive")
        if cfg.min_turn_wz <= 0.0 or cfg.min_turn_wz > cfg.max_wz:
            raise ValueError("min_turn_wz must be in (0, max_wz]")
        if not cfg.valid_task_ids or not cfg.valid_skill_ids:
            raise ValueError("at least one Task and Skill option must be valid")
        if cfg.task_command_mode not in ("legacy_speed", "task_a_subgoals"):
            raise ValueError(
                "task_command_mode must be legacy_speed or task_a_subgoals"
            )
        if min(cfg.valid_task_ids) < 0 or max(cfg.valid_task_ids) >= 4:
            raise ValueError("valid_task_ids must be in [0, 3]")
        if cfg.num_skill_options < 1:
            raise ValueError("num_skill_options must be positive")
        if min(cfg.valid_skill_ids) < 0 or max(cfg.valid_skill_ids) >= cfg.num_skill_options:
            raise ValueError(
                f"valid_skill_ids must be in [0, {cfg.num_skill_options - 1}]"
            )
        self._action_dim = 10 + int(cfg.num_skill_options)
        self._skill_end = 4 + int(cfg.num_skill_options)
        self._task_goal_slice = slice(self._skill_end, self._skill_end + 2)
        self._skill_param_slice = slice(self._skill_end + 2, self._skill_end + 4)
        self._task_termination_index = self._skill_end + 4
        self._skill_termination_index = self._skill_end + 5
        self._raw_actions = torch.zeros(self.num_envs, self._action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._packet = torch.zeros(self.num_envs, 3, device=self.device)
        self._task_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._skill_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._task_dwell = torch.full(
            (self.num_envs,), cfg.max_task_dwell, dtype=torch.long, device=self.device
        )
        self._skill_dwell = torch.full(
            (self.num_envs,), cfg.max_skill_dwell, dtype=torch.long, device=self.device
        )
        self._first_decision = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._task_switch = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._skill_switch = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        env.tandem_hrl_task_id = self._task_id
        env.tandem_hrl_skill_id = self._skill_id
        env.tandem_hrl_task_dwell = self._task_dwell
        env.tandem_hrl_skill_dwell = self._skill_dwell
        env.tandem_hrl_task_switch = self._task_switch
        env.tandem_hrl_skill_switch = self._skill_switch
        env.tandem_hrl_hierarchy_action = self._processed_actions
        env.tandem_hrl_command_packet = self._packet

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def _command_tensor(self) -> tuple[object, torch.Tensor]:
        term = self._env.command_manager.get_term(self.cfg.command_name)
        command = getattr(term, "_command", None)
        if not torch.is_tensor(command):
            command = getattr(term, "vel_command_b", None)
        if not torch.is_tensor(command) or command.ndim != 2 or command.shape[1] < 3:
            raise RuntimeError("learned hierarchy needs a writable 3-D locomotion command")
        return term, command

    def _update_options(self, a: torch.Tensor) -> None:
        task_logits = a[:, :4].clone()
        skill_logits = a[:, 4:self._skill_end].clone()
        task_mask = torch.ones(4, dtype=torch.bool, device=self.device)
        skill_mask = torch.ones(
            self.cfg.num_skill_options, dtype=torch.bool, device=self.device
        )
        task_mask[list(self.cfg.valid_task_ids)] = False
        skill_mask[list(self.cfg.valid_skill_ids)] = False
        task_logits[:, task_mask] = -torch.inf
        skill_logits[:, skill_mask] = -torch.inf
        task_candidate = task_logits.argmax(dim=1)
        skill_candidate = skill_logits.argmax(dim=1)
        task_allowed = self._first_decision | (
            (a[:, self._task_termination_index] > 0.0)
            & (self._task_dwell >= self.cfg.min_task_dwell)
        ) | (self._task_dwell >= self.cfg.max_task_dwell)
        skill_allowed = self._first_decision | (
            (a[:, self._skill_termination_index] > 0.0)
            & (self._skill_dwell >= self.cfg.min_skill_dwell)
        ) | (self._skill_dwell >= self.cfg.max_skill_dwell)
        if self.cfg.couple_task_skill_decisions:
            joint_ready = (
                (self._task_dwell >= self.cfg.min_task_dwell)
                & (self._skill_dwell >= self.cfg.min_skill_dwell)
            )
            joint_requested = joint_ready & (
                (a[:, self._task_termination_index] > 0.0)
                | (a[:, self._skill_termination_index] > 0.0)
            )
            joint_forced = (
                (self._task_dwell >= self.cfg.max_task_dwell)
                | (self._skill_dwell >= self.cfg.max_skill_dwell)
            )
            joint_allowed = self._first_decision | joint_requested | joint_forced
            task_allowed = joint_allowed
            skill_allowed = joint_allowed
        self._task_switch[:] = (
            task_allowed & (task_candidate != self._task_id) & ~self._first_decision
        )
        self._skill_switch[:] = (
            skill_allowed & (skill_candidate != self._skill_id) & ~self._first_decision
        )
        self._task_id[:] = torch.where(task_allowed, task_candidate, self._task_id)
        self._skill_id[:] = torch.where(skill_allowed, skill_candidate, self._skill_id)
        self._task_dwell[:] = torch.where(task_allowed, 0, self._task_dwell + 1)
        self._skill_dwell[:] = torch.where(skill_allowed, 0, self._skill_dwell + 1)
        self._first_decision[:] = False

    def _option_command(self, a: torch.Tensor) -> torch.Tensor:
        task_goal = torch.tanh(a[:, self._task_goal_slice])
        skill_param = torch.tanh(a[:, self._skill_param_slice])
        vx = 0.5 * (task_goal[:, 0] + 1.0) * self.cfg.max_vx
        wz = task_goal[:, 1] * self.cfg.max_wz

        if self.cfg.task_command_mode == "task_a_subgoals":
            # Task A's four learned subgoals are control domains, not four
            # speed aliases.  The actor selects and terminates them:
            # 0 traverse, 1 adverse-terrain traverse, 2 route-align,
            # 3 recover-finish.  The independently selected Skill supplies
            # the atomic frozen policy.
            adverse_traverse = self._task_id == 1
            route_align = self._task_id == 2
            recover_finish = self._task_id == 3
            vx = torch.where(route_align, torch.zeros_like(vx), vx)
            vx = torch.where(adverse_traverse, vx.clamp_max(0.12), vx)
            vx = torch.where(
                recover_finish, -skill_param[:, 0].abs() * 0.10, vx
            )
            wz = torch.where(
                recover_finish, skill_param[:, 1] * self.cfg.max_wz, wz
            )
        else:
            vx = torch.where(self._task_id == 1, vx.clamp_max(0.10), vx)
            vx = torch.where(self._task_id == 2, vx.clamp_max(0.14), vx)
            vx = torch.where(
                self._task_id == 3, skill_param[:, 0] * 0.11, vx
            )

        hold = self._skill_id == 0
        drive = self._skill_id == 1
        cautious = self._skill_id == 2
        left = self._skill_id == 3
        right = self._skill_id == 4
        stairs_up = self._skill_id == 5
        stairs_down = self._skill_id == 6
        stairs = stairs_up | stairs_down
        # Frozen options must receive the exact command distribution used for
        # their PPO training.  The upper policy learns which option to execute
        # and when to terminate it; it must not continuously retarget a frozen
        # actor outside that actor's training envelope.
        vx = torch.where(drive, self.cfg.fixed_drive_vx, vx)
        wz = torch.where(drive, 0.0, wz)
        vx = torch.where(hold, 0.0, vx)
        wz = torch.where(hold, 0.0, wz)
        vx = torch.where(cautious, self.cfg.fixed_drive_vx, vx)
        wz = torch.where(cautious, 0.0, wz)
        # The inverted-stairs policy was trained at the same fixed 0.4 m/s
        # command as the other traversal policies. Skill 5 is therefore a
        # frozen traversal option, not a continuous recovery controller.
        vx = torch.where(stairs, self.cfg.fixed_drive_vx, vx)
        wz = torch.where(stairs, 0.0, wz)
        # Turn options receive the exact fixed pure-yaw command used by their
        # frozen PPO training contract.
        vx = torch.where(
            left | right,
            torch.full_like(vx, float(self.cfg.fixed_turn_vx)),
            vx,
        )
        wz = torch.where(left, self.cfg.fixed_turn_wz, wz)
        wz = torch.where(right, -self.cfg.fixed_turn_wz, wz)
        return torch.stack((vx, torch.zeros_like(vx), wz), dim=1)

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape[-1] != self._action_dim:
            raise ValueError(
                f"Expected {self._action_dim} hierarchy actions, got {actions.shape[-1]}"
            )
        a = torch.nan_to_num(actions, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        self._raw_actions[:] = a
        self._processed_actions[:] = a
        self._update_options(a)
        desired = self._option_command(a)
        self._packet[:, 0] += (desired[:, 0] - self._packet[:, 0]).clamp(
            -self.cfg.max_vx_delta, self.cfg.max_vx_delta
        )
        self._packet[:, 1] = 0.0
        self._packet[:, 2] += (desired[:, 2] - self._packet[:, 2]).clamp(
            -self.cfg.max_wz_delta, self.cfg.max_wz_delta
        )
        term, command = self._command_tensor()
        TANDEMCommandAction._update_command_context(term, command, self._packet)

    def apply_actions(self) -> None:
        return None

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._packet[ids] = 0.0
        self._task_id[ids] = 0
        self._skill_id[ids] = 0
        # The first policy sample is a real option decision, not an ignored
        # proposal behind a dwell lock. Normalized dwell=1 also makes the
        # hybrid PPO likelihood account for that categorical selection.
        self._task_dwell[ids] = self.cfg.max_task_dwell
        self._skill_dwell[ids] = self.cfg.max_skill_dwell
        self._first_decision[ids] = True
        self._task_switch[ids] = False
        self._skill_switch[ids] = False
        term, command = self._command_tensor()
        command[ids, :3] = 0.0
        standing = getattr(term, "is_standing_env", None)
        if torch.is_tensor(standing):
            standing[ids] = True


@configclass
class TANDEMLearnedHierarchyCommandActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = TANDEMLearnedHierarchyCommandAction
    command_name: str = "locomotion"
    max_vx: float = 0.25
    max_wz: float = 0.35
    # Stay inside the frozen TurnLeft/TurnRight PPO training envelope.
    min_turn_wz: float = 0.12
    fixed_drive_vx: float = 0.40
    fixed_turn_wz: float = 0.05
    fixed_turn_vx: float = 0.0
    min_task_dwell: int = 8
    min_skill_dwell: int = 4
    max_task_dwell: int = 100
    max_skill_dwell: int = 50
    couple_task_skill_decisions: bool = False
    valid_task_ids: tuple[int, ...] = (0, 1, 2, 3)
    valid_skill_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    num_skill_options: int = 6
    task_command_mode: str = "legacy_speed"
    max_vx_delta: float = 0.015
    max_wz_delta: float = 0.010
