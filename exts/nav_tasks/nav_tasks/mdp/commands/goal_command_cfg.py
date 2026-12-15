# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal

from isaaclab.utils import configclass

from nav_suite.collectors import TrajectorySamplingCfg

from .goal_command import GoalCommand
from .goal_command_base_cfg import GoalCommandBaseCfg


@configclass
class GoalCommandCfg(GoalCommandBaseCfg):
    """Configuration for the terrain-based position command generator."""

    class_type: type = GoalCommand

    ###
    # Start-Goal Trajectory Sampling Configuration
    ###

    num_pairs: int = 100
    """Number of start-goal pairs to sample."""

    path_length_range: list[float] = [2.0, 10.0]
    """Range of the sampled trajectories between start and goal."""

    z_offset_spawn: float = 0.1
    """Offset in z direction for the spawn height."""

    traj_sampling: TrajectorySamplingCfg = TrajectorySamplingCfg()
    """Configuration for the actual trajectory sampling class. Defines amount of points in the terrain from which
    the start-goal pairs are sampled."""

    failed_path_resampling_ratio: float = 0.0
    """Ratio of prev. failed paths that is added to the new sampled paths.

    The class includes a buffer to save the failed start-goal pairs and possible terrain ids (if subterrain sampling is
     enabled). The buffer has to be populated by the termination events. The ratio is then used to sample additional
    paths from the set of failed paths.

    .. note::
        This is only active if the sampling mode is "autonomous".
    """

    ###
    # Resampling and correct setting of goal commands
    ###

    sampling_mode: Literal["infinite", "autonomous", "bounded"] = "infinite"
    """Mode of the sampling.

    - "infinite": Infinite sampling of the same start-goal pairs until they are resampled by calling
        :meth:`nav_tasks.mdp.GoalCommand.sample_trajectories`.
    - "autonomous": Autonomous resampling of trajectories once all trajectories have been sampled once.
    - "bounded": Bounded sampling of trajectories for a given number of environments. Once all sampled, the last
        command is repeated and no changes are done until :meth:`nav_tasks.mdp.GoalCommand.sample_trajectories` is
        called again.
    """

    reset_term_names: list[str] | str | None = "reset_base"
    """Names of the event terms that depend on new goal commands.

    These terms are normally called before the goal resample and therefore with the old commands. To fix this, we
    call them again after the goal resample.

    If a list is passed, the terms are called in the order of the list. If a single string is passed, the term is called
    once. If None is passed, no terms are called.

    .. note::
        If an event term's params dict contains a ``"trigger"`` key set to ``False``, the term will be skipped
        by the normal event loop and only executed here. The goal command sets ``trigger=True`` when calling
        these terms, allowing events that must fire after the new goal is set to opt out of the regular loop.
    """

    ###
    # Sample distribution over the terrain
    ###

    terrain_level_sampling: bool = False
    """If True, for each robot the terrain level is checked and the path sampled in the same level.

    .. note::
        This is necessary if the terrain levels are controlled by the curriculum. Only works if the terrain type is
        ``generator``.
    """

    subterrain_sampling: bool = False
    """Sampling of start-goal pairs for each subterrain or the whole terrain."""

    subterrain_analysis_cfgs: dict[str, dict] | None = None
    """Dictionary of terrain analysis parameters for each subterrain.

    The keys are the names of the terrains and the values are the corresponding `TerrainAnalysisCfg` configurations.
    If None, the `TerrainAnalysisCfg` of the `traj_sampling` will be used for all terrains. This can be used to
    customize the terrain analysis for each subterrain when each subterrain has been loaded from a USD file (not
    available when a generated terrain with just a single mesh is used).

    .. note::
        The `terrain_bounding_box` parameter will be translated into the local frame of the subterrain. If the prim has
        been rotated, the bounding box will change, as only a axis aligned bounding box is supported.

    .. caution::
        The `TerrainAnalysisCfg` of `TrajectorySamplingCfg` has be the non-singleton version, otherwise the same
        analysis object will be used for all subterrains.
    """

    filter_target_within_terrain: bool = True
    """If True, the target point will be within the same terrain as the start point.

    .. note::
        This is only active if :attr:`terrain_level_sampling` or :attr:`subterrain_sampling` is True and
        the terrain type is ``generator``.
    """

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

    track_full_subgoals_path: bool = False
    """If True, the trajectory sampler is asked to return intermediate path points and the
    runtime buffer ``intermediate_points_w`` is allocated independently of
    :attr:`num_subgoals`. This makes the full upcoming path available to read-only
    consumers (e.g. critic observations) while leaving the actor command shape untouched.
    Default ``False`` preserves existing semantics."""
