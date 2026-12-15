# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal

from isaaclab.utils import configclass

from nav_suite.terrain_analysis import TerrainAnalysisCfg, TerrainAnalysisSingletonCfg

from .consecutive_goal_command import ConsecutiveGoalCommand
from .goal_command_base_cfg import GoalCommandBaseCfg


@configclass
class ConsecutiveGoalCommandCfg(GoalCommandBaseCfg):
    """Configuration for the terrain-based position command generator."""

    class_type: type = ConsecutiveGoalCommand

    resample_distance_threshold: float = 0.2
    """Distance threshold for resampling the goals."""

    terrain_analysis: TerrainAnalysisCfg | TerrainAnalysisSingletonCfg = TerrainAnalysisCfg()
    """Configuration for the trajectory sampling."""

    z_offset_spawn: float = 0.1
    """Offset in z direction for the spawn height."""

    path_length_range: list[float] = [2.0, 10.0]
    """Range of the sampled new goal positions."""

    distance_to_prev_spawn: float = 0.0
    """Distance threshold for not sampling a goal that is close to the previous starting position."""

    reset_term_names: list[str] | str | None = None
    """Names of the event terms that depend on a freshly sampled goal / subgoals.

    The consecutive command samples a new goal whenever the robot reaches the current one (without respawning the
    robot). Terms listed here are re-run after every resample, so quantities derived from the new goal -- e.g.
    subgoal noise -- are applied with the updated commands. This mirrors
    :attr:`nav_tasks.mdp.commands.GoalCommandCfg.reset_term_names`.

    If a list is passed, the terms are called in the order of the list. If a single string is passed, the term is
    called once. If None is passed, no terms are called.

    .. note::
        If an event term's params dict contains a ``"trigger"`` key set to ``False``, the term will be skipped
        by the normal event loop and only executed here. The command sets ``trigger=True`` when calling these
        terms, allowing events that must fire after the new goal is set to opt out of the regular loop.
    """

    ###
    # Sample distribution over the terrain for the initial spawn locations
    ###

    subterrain_sampling: bool = False
    """Sampling of start-goal pairs for each subterrain or the whole terrain."""

    level_axes: Literal["row", "col"] = "row"
    """The axis along which the terrain levels are sampled, can be "row" or "col".

    .. note::
        This is only active if :attr:`terrain_level_sampling` or :attr:`subterrain_sampling` is True and
        the terrain type is ``generator``.
    """

    ###
    # Subgoals
    ###

    num_subgoals: int = 0
    """Number of subgoals to sample from the current path."""

    subgoal_distances: list[float] = [5.0, 10.0]
    """Distance range to sample the subgoals from the current path."""

    subgoal_update_mode: Literal["constant", "progress", "none"] = "none"
    """Define how the subgoals should be updated. Default to "none" which means the world position is not updated.

    - constant: Subgoals are constantly checked and updated
    - progress: Subgoals are updated once distance - spawn buffer progress has been made.
    - none: Subgoals are not updated."""

    subgoal_update_threshold: float = 0.7
    """Progress threshold to update subgoals, only used if `subgoal_update_mode` is set to `progress`"""

    max_intermediate_points: int = 200
    """Maximum number of intermediate path points stored per environment for subgoal selection."""
