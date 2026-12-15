# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import DelayBuffer
from isaaclab.utils.assets import check_file_path, read_file

if TYPE_CHECKING:
    from .navigation_actions_cfg import NavigationSE2ActionCfg


class NavigationSE2Action(ActionTerm):
    """Actions to navigate a robot by following some path."""

    cfg: NavigationSE2ActionCfg
    _env: ManagerBasedRLEnv

    def __init__(self, cfg: NavigationSE2ActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # check if policy file exists
        if not check_file_path(cfg.low_level_policy_file):
            raise FileNotFoundError(f"Policy file '{cfg.low_level_policy_file}' does not exist.")
        # load policies
        file_bytes = read_file(self.cfg.low_level_policy_file)
        self.low_level_policy = torch.jit.load(file_bytes, map_location=self.device)
        self.low_level_policy.eval()
        if self.cfg.freeze_low_level_policy:
            self.low_level_policy = torch.jit.freeze(self.low_level_policy)

        # prepare joint position actions
        if not isinstance(self.cfg.low_level_action, list):
            self.cfg.low_level_action = [self.cfg.low_level_action]
        self.low_level_action_terms: list[ActionTerm] = [
            term_cfg.class_type(term_cfg, env) for term_cfg in self.cfg.low_level_action
        ]

        if self.cfg.reorder_joint_list:
            # for policies trained with Isaac Gym or any other engine, reorder the joint based on a provided list of joint names
            self.joint_mapping_gym_to_sim = env.scene["robot"].find_joints(
                env.scene["robot"].joint_names, self.cfg.reorder_joint_list, preserve_order=True
            )[0]

        # parse scale
        if self.cfg.scale is not None:
            if isinstance(self.cfg.scale, (float, int)):
                self._scale = float(self.cfg.scale)
            elif isinstance(self.cfg.scale, list):
                self._scale = torch.tensor([self.cfg.scale], device=self.device).repeat(self.num_envs, 1)
            else:
                raise ValueError(
                    f"Unsupported scale type: {type(self.cfg.scale)}. Supported types are float, int, and list."
                )
        else:
            self._scale = 1

        # parse offset
        if self.cfg.offset is not None:
            if isinstance(self.cfg.offset, (float, int)):
                self._offset = float(self.cfg.offset)
            elif isinstance(self.cfg.offset, list):
                self._offset = torch.tensor([self.cfg.offset], device=self.device).repeat(self.num_envs, 1)
            else:
                raise ValueError(
                    f"Unsupported offset type: {type(self.cfg.offset)}. Supported types are float, int, and list."
                )
        else:
            self._offset = 0

        # parse clip
        if self.cfg.clip_mode != "none":
            if self.cfg.clip_mode == "minmax":
                assert isinstance(
                    self.cfg.clip, list
                ), "Clip must be a list of tuples of (min, max) values if clip mode is 'minmax'"
                assert (
                    len(self.cfg.clip) == self.cfg.action_dim
                ), "Clip must have the same length as the action dimension"
                self._clip = torch.tensor(self.cfg.clip, device=self.device).repeat(self.num_envs, 1, 1)
            elif self.cfg.clip_mode == "tanh":
                pass
            else:
                raise ValueError(
                    f"Unsupported clip mode: {self.cfg.clip_mode}. Supported modes are 'minmax', 'tanh' and 'none'."
                )

        # parse momentum
        if self.cfg.momentum is not None:
            if isinstance(self.cfg.momentum, (float, int)):
                self._momentum = float(self.cfg.momentum)
            elif isinstance(self.cfg.momentum, list):
                self._momentum = torch.tensor([self.cfg.momentum], device=self.device).repeat(self.num_envs, 1)
            else:
                raise ValueError(
                    f"Unsupported momentum type: {type(self.cfg.momentum)}. Supported types are float, int, and list."
                )
        else:
            self._momentum = 0

        # set up buffers
        self._init_buffers()

    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        return self.cfg.action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_navigation_velocity_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_navigation_velocity_actions

    @property
    def low_level_actions(self) -> torch.Tensor:
        return self._low_level_actions

    @property
    def prev_low_level_actions(self) -> torch.Tensor:
        return self._prev_low_level_actions

    """
    Operations.
    """

    def _apply_ema(self):
        """Apply exponential moving average smoothing to the first three command dimensions.

        Alphas match the ROS node (rl_sem_nav_controller): heavy smoothing on x/y (α_keep=0.1),
        lighter smoothing on yaw (α_keep=0.5). No hardware scaling — that is applied on-robot only.
        """
        a = self._processed_navigation_velocity_actions
        self._ema_actions[:, 0] = 0.1 * self._ema_actions[:, 0] + 0.9 * a[:, 0]
        self._ema_actions[:, 1] = 0.1 * self._ema_actions[:, 1] + 0.9 * a[:, 1]
        self._ema_actions[:, 2] = 0.5 * self._ema_actions[:, 2] + 0.5 * a[:, 2]
        self._processed_navigation_velocity_actions[:, :3] = self._ema_actions[:, :3]

    def process_actions(self, actions):
        """Process low-level navigation actions. This function is called with a frequency of 10Hz"""

        # Store the navigation actions
        self._raw_navigation_velocity_actions[:] = actions
        self._processed_navigation_velocity_actions[:] = actions.clone().view(self.num_envs, self.cfg.action_dim)
        # clip actions
        if self.cfg.clip_mode == "minmax":
            self._processed_navigation_velocity_actions = torch.clamp(
                self._processed_navigation_velocity_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )
        elif self.cfg.clip_mode == "tanh":
            self._processed_navigation_velocity_actions = torch.tanh(self._processed_navigation_velocity_actions)
        # apply the affine transformations
        self._processed_navigation_velocity_actions *= self._scale
        self._processed_navigation_velocity_actions += self._offset

        # apply a momentum offset
        self._processed_navigation_velocity_actions += (
            torch.norm(self._env.scene.articulations["robot"].data.root_lin_vel_b, dim=1, keepdim=True) * self._momentum
        )

        if self.cfg.use_cmd_vel_ema:
            self._apply_ema()

        # cache the undelayed command for the low-level-rate command latency (no-op unless configured)
        if self._cmd_delay_max > 0:
            self._cmd_target[:] = self._processed_navigation_velocity_actions

    def reset(self, env_ids: Sequence[int] | None = None) -> dict:
        out = super().reset(env_ids)
        if self._cmd_delay_max > 0:
            # draw a fresh per-episode latency and drop stale command history for the reset envs
            self._resample_command_latency(env_ids)
            self._cmd_delay_buffer.reset(env_ids)
        return out

    def _resample_command_latency(self, env_ids: Sequence[int] | None = None) -> None:
        n = self.num_envs if env_ids is None else len(env_ids)
        self._cmd_delay_buffer.set_time_lag(
            torch.randint(self._cmd_delay_min, self._cmd_delay_max + 1, (n,), dtype=torch.int, device=self.device),
            env_ids,
        )

    def apply_actions(self):
        """Apply low-level actions for the simulator to the physics engine. This functions is called with the
        simulation frequency of 200Hz. Since low-level locomotion runs at 50Hz, we need to decimate the actions."""

        if self._counter % self.cfg.low_level_decimation == 0:
            self._counter = 0
            # apply the command latency at the low-level locomotion rate (no-op unless configured)
            if self._cmd_delay_max > 0:
                self._processed_navigation_velocity_actions[:] = self._cmd_delay_buffer.compute(self._cmd_target)
            self._prev_low_level_actions[:] = self._low_level_actions.clone()
            # Get low level actions from low level policy
            self._low_level_actions[:] = self.low_level_policy(
                self._env.observation_manager.compute_group(group_name=self.cfg.low_level_obs_group)
            )
            # reorder joints
            if self.cfg.reorder_joint_list is not None:
                self._low_level_actions = self._low_level_actions[:, self.joint_mapping_gym_to_sim]

            # split the actions and apply to each tensor
            idx = 0
            for term in self.low_level_action_terms:
                term_actions = self._low_level_actions[:, idx : idx + term.action_dim]
                term.process_actions(term_actions)
                idx += term.action_dim

        # Apply low level actions
        for term in self.low_level_action_terms:
            term.apply_actions()
        self._counter += 1

    """
    Save / restore for n-step shadow rollout
    """

    def get_state(self) -> dict:
        """Snapshot every per-env mutable buffer that this term reads/writes during a physics step.

        Includes the low-level decimation counter (which decides when the low-level policy fires
        next), the navigation-action buffers (``_raw_/_processed_navigation_velocity_actions``)
        plus the current and previous low-level joint targets (read by ``last_low_level_action``
        observation terms even in sub-steps where the policy does not fire), and the full
        ``state_dict`` of the JIT-loaded low-level policy. We snapshot via ``state_dict`` rather
        than ``named_buffers`` because recurrent policies often re-assign ``self.hidden_state``
        inside ``forward`` (rather than ``copy_``-ing in place), which orphans the originally
        registered buffer — ``state_dict`` follows the same path the policy actually reads/writes.
        Sub-action terms snapshot their own buffers via ``ActionManager.get_state``'s per-term hook.
        """
        return {
            "counter": int(self._counter),
            "raw_nav_actions": self._raw_navigation_velocity_actions.clone(),
            "processed_nav_actions": self._processed_navigation_velocity_actions.clone(),
            "ema_actions": self._ema_actions.clone(),
            "low_level_actions": self._low_level_actions.clone(),
            "prev_low_level_actions": self._prev_low_level_actions.clone(),
            "low_level_policy_state_dict": {
                k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                for k, v in self.low_level_policy.state_dict().items()
            },
            "low_level_action_terms": [
                term.get_state() if hasattr(term, "get_state") and callable(term.get_state) else None
                for term in self.low_level_action_terms
            ],
        }

    def set_state(self, state: dict) -> None:
        """Restore state previously captured by :meth:`get_state`."""
        self._counter = state["counter"]
        self._raw_navigation_velocity_actions.copy_(state["raw_nav_actions"])
        if self._processed_navigation_velocity_actions.shape == state["processed_nav_actions"].shape:
            self._processed_navigation_velocity_actions.copy_(state["processed_nav_actions"])
        else:
            self._processed_navigation_velocity_actions = state["processed_nav_actions"].clone()
        if "ema_actions" in state:
            self._ema_actions.copy_(state["ema_actions"])
        self._low_level_actions.copy_(state["low_level_actions"])
        self._prev_low_level_actions.copy_(state["prev_low_level_actions"])

        if "low_level_policy_state_dict" in state:
            # strict=False: weights are guaranteed to match by structure; missing/extra keys
            # would only happen if the loaded policy file shape doesn't match the snapshot.
            self.low_level_policy.load_state_dict(state["low_level_policy_state_dict"], strict=False)

        sub_states = state.get("low_level_action_terms", [])
        for term, sub_state in zip(self.low_level_action_terms, sub_states):
            if sub_state is None:
                continue
            if hasattr(term, "set_state") and callable(term.set_state):
                term.set_state(sub_state)

    """
    Helper functions
    """

    def _init_buffers(self):
        # Prepare buffers
        self._raw_navigation_velocity_actions = torch.zeros(self.num_envs, self.cfg.action_dim, device=self.device)
        self._processed_navigation_velocity_actions = torch.zeros(
            (self.num_envs, self.cfg.action_dim), device=self.device
        )
        self._ema_actions = torch.zeros((self.num_envs, self.cfg.action_dim), device=self.device)
        self._low_level_actions = torch.zeros(
            self.num_envs, sum([term.action_dim for term in self.low_level_action_terms]), device=self.device
        )
        self._prev_low_level_actions = torch.zeros_like(self._low_level_actions)
        self._low_level_step_dt = self.cfg.low_level_decimation * self._env.physics_dt
        self._counter = 0

        # command-latency buffer (no-op unless cfg.command_latency_range_s is non-zero). The latency is
        # applied at the low-level locomotion rate (the command is buffered/released in apply_actions,
        # once per low-level step), so it is quantized to low-level steps -- finer than the high-level
        # planner step and not restricted to a multiple of it. Randomized per episode in reset().
        lo_s, hi_s = self.cfg.command_latency_range_s
        self._cmd_delay_min = max(0, int(round(lo_s / self._low_level_step_dt)))
        self._cmd_delay_max = max(self._cmd_delay_min, int(round(hi_s / self._low_level_step_dt)))
        if self._cmd_delay_max > 0:
            self._cmd_delay_buffer = DelayBuffer(
                history_length=self._cmd_delay_max, batch_size=self.num_envs, device=self.device
            )
            # undelayed command target, updated each high-level step in process_actions()
            self._cmd_target = torch.zeros(self.num_envs, self.cfg.action_dim, device=self.device)
            self._resample_command_latency()
