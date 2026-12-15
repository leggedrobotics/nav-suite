# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import MISSING
from typing import Literal

from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from .navigation_actions import NavigationSE2Action


@configclass
class NavigationSE2ActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = NavigationSE2Action
    """ Class of the action term."""

    low_level_decimation: int = 4
    """Decimation factor for the low level action term."""

    low_level_action: ActionTermCfg | list[ActionTermCfg] = MISSING
    """Configuration of the low level action term."""

    low_level_policy_file: str = MISSING
    """Path to the low level policy file."""

    freeze_low_level_policy: bool = True
    """Whether to freeze the low level policy.

    Can improve performance but will also eliminate possible functions such as `reset`."""

    low_level_obs_group: str = "low_level_policy"
    """Observation group of the low level policy."""

    reorder_joint_list: list[str] | None = None
    """Reorder the joint actions. Default is None.

    Necessary to match the Isaac Sim order if policy has been trained with a different order."""

    action_dim: int = 3
    """Dimension of the action space. Default is 3 [vx, vy, omega]."""

    clip_mode: Literal["none", "minmax", "tanh"] = "none"
    """Clip mode for the action space. Default is "none".

    "minmax": Clip the action space to the range of the min and max values defined in :attr:`clip`.
    "tanh": Clip the action space to the range of the tanh function, i.e., each action dimension between -1 and 1.
    "none": No clipping is applied."""

    clip: list[tuple[float, float]] | None = None
    """Clip the action space. Default is None.

    For each action dimension, provide a tuple of (min, max) values."""

    scale: float | list[float] | None = None
    """Scale the action space. Default is None.

    .. note::
        Scale is applied after clipping. If a list is provided, it must be of the same length as the number of action dimensions.
    """

    offset: float | list[float] | None = None
    """Offset the action space. Default is None.

    .. note::
        Offset is applied after scaling. If a list is provided, it must be of the same length as the number of action dimensions.
    """

    momentum: float | list[float] | None = None
    """Momentum of the action space. Default is None.

    Momentum is computed as the norm of the robot's base linear velocity in the body frame times the momentum factor.

    .. math::
        momentum = \text{norm}(v_{base}) \times \text{momentum}

    .. note::
        Momentum is applied after scaling and offset. If a list is provided, it must be of the same length as the number of action dimensions.
    """

    use_cmd_vel_ema: bool = False
    """Whether to apply exponential moving average smoothing to the processed navigation commands. Default is False."""

    command_latency_range_s: tuple[float, float] = (0.0, 0.0)
    """(min, max) command latency in seconds, sampled uniformly per episode. Models the sim-to-real
    transport/actuation delay between the high-level policy emitting the SE(2) velocity command and the
    robot realizing it: the processed command is buffered and a delayed copy is handed to the low-level
    policy. The delay is applied at the low-level locomotion rate (quantized to low-level steps, finer
    than the high-level planner step, so it is not restricted to a multiple of the planner period and
    the command can switch partway through a planner step). Default ``(0.0, 0.0)`` disables the delay
    (no-op). Applied per-episode as domain randomization so the policy is robust across the range.

    .. note::
        Reference: on B2W hardware (Katzensee 20260617 deployment) this latency was measured from the
        recorded bag as ~0.23-0.25 s (cross-correlation of the commanded nav velocity against the
        measured base yaw-rate, r=0.91), i.e. ~1.25 high-level steps at 5 Hz.
    """
