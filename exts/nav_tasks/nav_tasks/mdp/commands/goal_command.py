# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Sub-module containing command generators for the position-based locomotion task."""

from __future__ import annotations

import math
import numpy as np
import torch
from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING

import omni.log
import omni.usd
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import CUBOID_MARKER_CFG
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, wrap_to_pi, yaw_quat

from nav_suite.collectors import TrajectorySampling
from nav_suite.terrain_analysis import TerrainAnalysis, TerrainAnalysisSingleton

from nav_tasks.utils.buffer import SamplesRollingBuffer

from .goal_command_base import CYLINDER_MARKER_CFG, GoalCommandBaseTerm

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .goal_command_cfg import GoalCommandCfg


class GoalCommand(GoalCommandBaseTerm):
    r"""Command that generates goal position commands based on terrain and defines the corresponding spawn locations.
    The goal commands are either sampled from RRT or from predefined fixed coordinates defined in the config.

    The goal coordinates/ commands are passed to the planners that generate the actual velocity commands.
    Goal coordinates are sampled in the world frame and then always transformed in the local robot frame.
    """

    cfg: GoalCommandCfg
    """Configuration for the command."""

    def __init__(self, cfg: GoalCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command class.

        Args:
            cfg: The configuration parameters for the command.
            env: The environment object.

        Raises:
            AssertionError: If both autonomous resampling and infinite sampling are enabled.
        """
        super().__init__(cfg, env)

        # -- goal commands in base frame: (x, y, z)
        self.pos_command_b = torch.zeros_like(self.pos_command_w)

        # -- heading command
        self.heading_command_w = torch.zeros(self.num_envs, device=self.device)
        self.heading_command_b = torch.zeros_like(self.heading_command_w)

        # -- path length of the start-goal pairs
        self.path_length_command = torch.zeros(self.num_envs, device=self.device)

        # -- spawn locations (x, y, z, heading)
        self.pos_spawn_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_spawn_w = torch.zeros(self.num_envs, device=self.device)

        # -- metrics
        self.metrics["error_pos"] = torch.zeros(self.num_envs, device=self.device)

        # -- evaluation - monitor not updated environments
        self._not_updated_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_not_updated_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.nb_sampled_paths = 0

        # -- tracking when the trajectory config was last updated, for use in curriculum updates.
        self.last_update_config_env_step = 0

        # -- subterrain index
        self.curr_subterrain_idx = torch.ones(self.num_envs, device=self.device, dtype=torch.long) * -1

        # whether the trajectory sampler should return / the runtime should track the
        # full intermediate path (kept independent of ``num_subgoals`` so the critic can
        # read it even when the actor sees no subgoals)
        self._return_intermediate_points = self.cfg.num_subgoals > 0 or self.cfg.track_full_subgoals_path

        # -- intermediate points command
        if self.cfg.num_subgoals > 0:
            self.intermediate_points_command_w = torch.zeros(
                self.num_envs, self.cfg.num_subgoals, 3, device=self.device
            )
            self.intermediate_points_command_b = torch.zeros(
                self.num_envs, self.cfg.num_subgoals, 3, device=self.device
            )
            self._all_indices = torch.arange(self.num_envs, device=self.device)
        else:
            self.intermediate_points_command_w = None
            self.intermediate_points_command_b = None
            if self.cfg.track_full_subgoals_path:
                self._all_indices = torch.arange(self.num_envs, device=self.device)

        # -- distance to goal and closest distance reached so far (used by progress-based subgoal updates)
        self.distance_to_goal = torch.zeros(self.num_envs, device=self.device)
        self.closes_distance_to_goal = torch.ones(self.num_envs, device=self.device) * float("inf")

        # init trajectory sampling object
        if self.cfg.subterrain_sampling and self._env.scene.terrain.cfg.terrain_type == "usd":
            # execute a terrain analysis for each subterrain
            assert self.cfg.subterrain_analysis_cfgs is not None, "Subterrain analysis configs are not defined."
            self._traj_sampling = {}
            for subterrain_prim_path, subterrain_cfg in self.cfg.subterrain_analysis_cfgs.items():
                # transform bounding box based on the subterrain prim path (if given)
                if "terrain_bounding_box" in subterrain_cfg:
                    path_prim = self._env.scene.stage.GetPrimAtPath(subterrain_prim_path)
                    # NOTE: remove scale, assume scale is already applied to the bounding box
                    transform = np.asarray(omni.usd.get_world_transform_matrix(path_prim).RemoveScaleShear()).T
                    # corner points of the bounding box according to the bbox point definition [x_min, y_min, x_max, y_max]
                    box_points = np.array([
                        [
                            subterrain_cfg["terrain_bounding_box"][0],
                            subterrain_cfg["terrain_bounding_box"][1],
                            0.0,
                            1.0,
                        ],
                        [
                            subterrain_cfg["terrain_bounding_box"][2],
                            subterrain_cfg["terrain_bounding_box"][1],
                            0.0,
                            1.0,
                        ],
                        [
                            subterrain_cfg["terrain_bounding_box"][0],
                            subterrain_cfg["terrain_bounding_box"][3],
                            0.0,
                            1.0,
                        ],
                        [
                            subterrain_cfg["terrain_bounding_box"][2],
                            subterrain_cfg["terrain_bounding_box"][3],
                            0.0,
                            1.0,
                        ],
                    ])
                    box_points = np.dot(transform, box_points.T).T
                    subterrain_cfg["terrain_bounding_box"] = [
                        np.min(box_points[:, 0]),
                        np.min(box_points[:, 1]),
                        np.max(box_points[:, 0]),
                        np.max(box_points[:, 1]),
                    ]
                # set the terrain analysis cfg for the subterrain
                sampling_cfg = deepcopy(self.cfg.traj_sampling)
                sampling_cfg.terrain_analysis = sampling_cfg.terrain_analysis.replace(**subterrain_cfg)
                self._traj_sampling[subterrain_prim_path] = TrajectorySampling(cfg=sampling_cfg, scene=self._env.scene)
        else:
            self._traj_sampling = {"/World": TrajectorySampling(cfg=self.cfg.traj_sampling, scene=self._env.scene)}

        if self.cfg.terrain_level_sampling:
            assert (
                self._env.scene.terrain.cfg.terrain_type == "generator"
            ), "Terrain level sampling is only supported for generator terrains."

        # -- run terrain analysis and sample first trajectories
        self.sample_trajectories()

        # -- init buffer for failed paths if cfg.failed_path_resampling_ratio > 0.0
        # -- only do after the first samples to get the path dimension correctly
        if self.cfg.failed_path_resampling_ratio > 0.0:
            self.failed_path_buffer = SamplesRollingBuffer(
                num_samples=int(self.cfg.num_pairs * 2),
                sample_shape=tuple(
                    self.paths.shape[-1],
                ),
                device=self.device,
            )
            self.metrics["failed_path_buffer_size"] = 0.0

        print(self.__str__())

    def __str__(self) -> str:
        msg = "GoalCommandGenerator:\n"
        msg += f"\tCommand dimension:\t {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range:\t {self.cfg.resampling_time_range}\n"
        msg += f"\tSampling mode:\t\t {self.cfg.sampling_mode}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired base pose in base frame. Shape is (num_envs, 4 + num_subgoals * 3)."""
        if self.intermediate_points_command_b is not None:
            return torch.cat(
                (
                    self.pos_command_b,
                    self.heading_command_b.unsqueeze(-1),
                    self.intermediate_points_command_b.reshape(self.num_envs, -1),
                ),
                dim=1,
            )
        else:
            return torch.cat((self.pos_command_b, self.heading_command_b.unsqueeze(-1)), dim=1)

    @property
    def path_sampled_ratio(self) -> float:
        """Percentage of the sampled paths that have already been sampled and assigned to a robot"""
        return self.nb_sampled_paths / self._nb_generated_paths

    @property
    def all_path_completed(self) -> torch.Tensor:
        """Check if all the sampled paths have been completed by a robot (i.e. all environments are no longer updated)"""
        return self._not_updated_envs.all()

    @property
    def not_updated_envs(self) -> torch.Tensor:
        """Boolean mask of environments that have used up all trajectory samples. Shape (num_envs,)."""
        return self._not_updated_envs

    @property
    def nb_generated_paths(self) -> int:
        """Number of paths that have been sampled from the environment"""
        return self._nb_generated_paths

    @property
    def analysis(self, prim_path: str = "/World") -> TerrainAnalysis | TerrainAnalysisSingleton:
        """The terrain analysis object."""
        return self._traj_sampling[prim_path].terrain_analyser

    """
    Operations
    """

    def update_trajectory_config(
        self, num_pairs: int | None = None, min_path_length: float | None = None, max_path_length: float | None = None
    ):
        """Update the trajectory configuration for sampling start-goal pairs.

        Args:
            num_pairs (int, optional): Number of start-goal pairs to sample. Defaults to 10.
            min_path_length (float, optional): Minimum path length between start and goal. Defaults to 0.
            max_path_length (float, optional): Maximum path length between start and goal. Defaults to np.inf.
        """
        # Update trajectory config
        if num_pairs is not None:
            self.cfg.num_pairs = num_pairs
        if min_path_length is not None:
            self.cfg.path_length_range[0] = min_path_length
        if max_path_length is not None:
            self.cfg.path_length_range[1] = max_path_length
        self.last_update_config_env_step = self._env.common_step_counter
        self.sample_trajectories()

    def sample_trajectories(self):
        """Sample trajectories"""
        # Sample new start-goal pairs from RRT
        print(
            "[GoalCommand] Sampling start-goal pairs with following configuration:\n"
            f"\tNumber of start-goal pairs: {self.cfg.num_pairs}\n"
            f"\tMinimum path length: {self.cfg.path_length_range[0]}\n"
            f"\tMaximum path length: {self.cfg.path_length_range[1]}"
        )

        # number of samples per level (only filled if terrain_level_sampling is True)
        self.nb_sampled_paths_per_level = None
        self.subterrain_idx = None

        if (
            self.cfg.terrain_level_sampling or self.cfg.subterrain_sampling
        ) and self._env.scene.terrain.cfg.terrain_type == "generator":
            # Check if the terrain being used has terrain_origins defined. If not, we can't use
            # the sample_paths_by_terrain function.
            assert (
                self._traj_sampling["/World"].scene.terrain.terrain_origins is not None
            ), "Subterrain origins are not defined for the terrain being used. This typically happens for USD terrains."
            # paths have the entries:
            # [start_x, start_y, start_z, goal_x, goal_y, goal_z, path_length] with shape
            # (num_terrain_levels, num_terrain_types, num_pairs, 7)
            # Note that this module assumes start_z and goal_z are at the robot's base height above the terrain.
            self.paths, intermediate_points = self._traj_sampling["/World"].sample_paths_by_terrain(
                num_paths=self.cfg.num_pairs,
                min_path_length=self.cfg.path_length_range[0],
                max_path_length=self.cfg.path_length_range[1],
                terrain_level_sampling=self.cfg.terrain_level_sampling,
                filter_target_within_terrain=self.cfg.filter_target_within_terrain,
                level_axes=self.cfg.level_axes,
                return_intermediate_points=self._return_intermediate_points,
            )
            # new path dimension is 7 + 3 * num_subgoals
            if self._return_intermediate_points and intermediate_points is not None:
                self.paths = torch.cat(
                    (self.paths, intermediate_points.reshape(*intermediate_points.shape[:-2], -1)), dim=-1
                )

            # reshape paths to (num levels along axis, num_paths, 7)
            num_sampled_paths = math.prod(self.paths.shape[:-1])
            if num_sampled_paths < self.num_envs:
                omni.log.warn(
                    f"Number of paths sampled ({num_sampled_paths}) is less than the number of environments"
                    f" ({self.num_envs}). Will repeat paths."
                )
                self.paths = torch.repeat_interleave(self.paths, (self.num_envs // num_sampled_paths) + 1, dim=-2)
            self.nb_sampled_paths_per_level = torch.zeros(self.paths.shape[:-2], device="cpu", dtype=torch.long)
            # get the subterrain / level idx for each path
            num_terrains = torch.arange(math.prod(self.paths.shape[:-2]), device=self.device, dtype=torch.long)
            num_terrains = num_terrains.reshape(*reversed(self.paths.shape[:-2])).T
            self.subterrain_idx = torch.repeat_interleave(num_terrains[..., None], self.paths.shape[-2], dim=-1)

            # subterrain sampling balances over all subterrains; level sampling depends on the level of the different
            # robots so we flatten the paths here
            if self.cfg.subterrain_sampling:
                # reshape with column major order to make sure that the starting points are sampled over all terrains
                dims = list(range(self.paths.ndim))[::-1]
                self.paths = self.paths.permute(dims).reshape(self.paths.shape[-1], -1).t()
                # NOTE: if the subterrain_idx is not the row or col index, the sorting of the subterrains is done as follows
                #           |----------|-----------|-----------|
                #  column 2 |    2     |     5     |     8     |
                #           |----------|-----------|-----------|
                #  column 1 |    1     |     4     |     7     |
                #           |----------|-----------|-----------|
                #  column 0 |    0     |     3     |     6     |
                #           |----------|-----------|-----------|
                #               row 0      row 1       row 2
                dims = list(range(self.subterrain_idx.ndim))[::-1]
                self.subterrain_idx = self.subterrain_idx.permute(dims).reshape(-1)

        elif self.cfg.subterrain_sampling and self._env.scene.terrain.cfg.terrain_type == "usd":
            # execute a terrain analysis for each subterrain
            paths = []
            intermediate_points = []
            num_paths_sampled = 0
            for subterrain_prim_path, subterrain_traj_sampler in self._traj_sampling.items():
                # set the terrain analysis cfg for the subterrain
                omni.log.info(f"Sampling paths for subterrain: {subterrain_prim_path}")
                curr_paths, curr_intermediate_points = subterrain_traj_sampler.sample_paths(
                    num_paths=self.cfg.num_pairs,
                    min_path_length=self.cfg.path_length_range[0],
                    max_path_length=self.cfg.path_length_range[1],
                    return_intermediate_points=self._return_intermediate_points,
                )
                paths.append(curr_paths)
                intermediate_points.append(curr_intermediate_points)
                num_paths_sampled += len(curr_paths)

            # stack paths interleaved (i.e. subterrain 1, subterrain 2, subterrain 1, subterrain 2, ...)
            self.paths = torch.stack(paths, dim=1).reshape(-1, paths[0].shape[1])
            if self._return_intermediate_points and intermediate_points is not None:
                self.paths = torch.cat(
                    (self.paths, torch.stack(intermediate_points, dim=1).reshape(-1, intermediate_points[0].shape[1])),
                    dim=-1,
                )
            subterrain_idx = [
                torch.ones(curr_path.shape[0], 1, device=self.device) * idx for idx, curr_path in enumerate(paths)
            ]
            self.subterrain_idx = torch.stack(subterrain_idx, dim=1).reshape(-1)

        elif self.cfg.terrain_level_sampling is False and self.cfg.subterrain_sampling is False:
            # paths have the entries:
            # [start_x, start_y, start_z, goal_x, goal_y, goal_z, path_length] with shape (num_paths, 7)
            self.paths, intermediate_points = self._traj_sampling["/World"].sample_paths(
                num_paths=self.cfg.num_pairs,
                min_path_length=self.cfg.path_length_range[0],
                max_path_length=self.cfg.path_length_range[1],
                return_intermediate_points=self._return_intermediate_points,
            )
            if self._return_intermediate_points and intermediate_points is not None:
                self.paths = torch.cat(
                    (self.paths, intermediate_points.reshape(*intermediate_points.shape[:-2], -1)), dim=-1
                )

        elif self.cfg.terrain_level_sampling and self._env.scene.terrain.cfg.terrain_type == "usd":  # noqa: R506
            raise NotImplementedError("Terrain level sampling is not supported for USD terrains.")

        else:
            raise ValueError(
                f"Invalid configuration for terrain level sampling ({self.cfg.terrain_level_sampling}) and subterrain"
                f" sampling ({self.cfg.subterrain_sampling}) with terrain type:"
                f" {self._env.scene.terrain.cfg.terrain_type}"
            )

        if self.cfg.failed_path_resampling_ratio > 0.0 and self.failed_path_buffer.fill_idx > 0:
            failed_paths = self.failed_path_buffer.buffer[: self.failed_path_buffer.fill_idx]
            if self.cfg.subterrain_sampling:
                failed_paths, failed_path_subterrain_idx = torch.split(failed_paths, [7, 1], dim=1)
                failed_path_subterrain_idx = failed_path_subterrain_idx.squeeze(-1)
                failed_paths_unique_subterrains, failed_paths_count_subterrains = torch.unique(
                    failed_path_subterrain_idx, return_counts=True
                )
                # get the indexes which samples should be replaced
                all_path_idx = torch.arange(self.paths.shape[0], device=self.device)
                all_failed_path_idx = torch.arange(failed_paths.shape[0], device=self.device)
                # init buffers for source and target indices
                target_idx = []
                source_idx = []
                for subterrain_idx, failed_paths_count in zip(
                    failed_paths_unique_subterrains, failed_paths_count_subterrains
                ):
                    curr_path_subterrain_idx = all_path_idx[self.subterrain_idx == subterrain_idx]
                    curr_failed_path_subterrain_idx = all_failed_path_idx[failed_path_subterrain_idx == subterrain_idx]
                    if len(curr_failed_path_subterrain_idx) == 0 or len(curr_path_subterrain_idx) == 0:
                        continue

                    # get the intended number of failed paths of all paths in the subterrain
                    target_failed_paths_count = int(
                        len(curr_path_subterrain_idx) * self.cfg.failed_path_resampling_ratio
                    )
                    # get target (self.paths) and source (faile_paths) indices to insert the failed paths
                    if failed_paths_count <= target_failed_paths_count:
                        curr_target_idx = curr_path_subterrain_idx[
                            torch.randperm(len(curr_path_subterrain_idx))[:failed_paths_count]
                        ]
                        curr_source_idx = curr_failed_path_subterrain_idx
                    else:
                        curr_target_idx = curr_path_subterrain_idx[
                            torch.randperm(len(curr_path_subterrain_idx))[:target_failed_paths_count]
                        ]
                        curr_source_idx = curr_failed_path_subterrain_idx[
                            torch.randperm(len(curr_failed_path_subterrain_idx))[:target_failed_paths_count]
                        ]
                    target_idx.append(curr_target_idx)
                    source_idx.append(curr_source_idx)
                # replace the failed paths in the paths tensor
                target_idx = torch.cat(target_idx, dim=0)
                source_idx = torch.cat(source_idx, dim=0)
                self.paths[target_idx] = failed_paths[source_idx].to(self.paths.device)

                if self.cfg.num_subgoals > 0:
                    raise NotImplementedError("Intermediate points are not implemented yet.")
                    self.intermediate_points[target_idx] = self.intermediate_points[source_idx].to(
                        self.intermediate_points.device
                    )

                # update metrics
                self.metrics["failed_path_buffer_size"] = len(target_idx) / self.paths.shape[0]

            else:
                # replace the failed paths in the paths tensor at random indices
                replace_paths_count = min(
                    self.failed_path_buffer.fill_idx, int(self.paths.shape[0] * self.cfg.failed_path_resampling_ratio)
                )
                self.paths[torch.randperm(self.paths.shape[0])[:replace_paths_count]] = failed_paths[
                    torch.randperm(failed_paths.shape[0])[:replace_paths_count]
                ].to(self.paths.device)

                # update metrics
                self.metrics["failed_path_buffer_size"] = replace_paths_count / self.paths.shape[0]

        # Update number of paths
        self._nb_generated_paths = self.paths.shape[0]
        self.nb_sampled_paths = 0

        omni.log.info(": Sampling has finished.")

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Reset the command."""
        # reset only when all environments are reset
        if env_ids is None or len(env_ids) == self.num_envs:
            self.nb_sampled_paths = 0
            self._not_updated_envs.fill_(False)
            self._prev_not_updated_envs.fill_(False)

        return super().reset(env_ids=env_ids)

    """
    Implementation specific functions.
    """

    def _resample_command(self, env_ids: Sequence[int]):
        """Sample new goal commands for the specified environments.

        Args:
            env_ids (Sequence[int]): The list of environment IDs to resample.
        """

        if self.cfg.sampling_mode == "bounded":
            # save current state of not updated environments (necessary to log correct information for evaluation)
            self._prev_not_updated_envs = self._not_updated_envs.clone()

            # if no infinite sampling, only update for as many environment as there are new trajectories
            if self.cfg.terrain_level_sampling:
                if self.cfg.level_axes == "col":
                    raise NotImplementedError("Col level axes is not fully implemented yet.")

                # get the paths for the corresponding terrain level
                curr_levels, level_counts = torch.unique(
                    self._env.scene.terrain.terrain_levels[env_ids], return_counts=True
                )

                sample = torch.zeros(len(env_ids), self.paths.shape[-1], device=self.paths.device)
                for level, count in zip(curr_levels.tolist(), level_counts.tolist()):
                    level_env_ids = (self._env.scene.terrain.terrain_levels[env_ids] == level).to(self.paths.device)
                    if count > (self.paths.shape[1] - self.nb_sampled_paths_per_level[level]):
                        # update non-updated environments
                        self._not_updated_envs[
                            env_ids[
                                level_env_ids[
                                    self.nb_sampled_paths_per_level[level] : self.nb_sampled_paths_per_level[level]
                                    + count
                                ]
                            ]
                        ] = True
                        # only update for as many environments as there are new trajectories
                        level_env_ids[: max(self.paths.shape[1] - self.nb_sampled_paths_per_level[level], 0)] = False

                    sample[level_env_ids] = self.paths[
                        level, self.nb_sampled_paths_per_level[level] : self.nb_sampled_paths_per_level[level] + count
                    ]
            else:
                if len(env_ids) > self._nb_generated_paths - self.nb_sampled_paths:
                    # update non-updated environments
                    self._not_updated_envs[env_ids[self._nb_generated_paths - self.nb_sampled_paths :]] = True
                    # only update for as many environments as there are new trajectories
                    env_ids = env_ids[: max(self._nb_generated_paths - self.nb_sampled_paths, 0)]
                sample = self.paths[self.nb_sampled_paths : self.nb_sampled_paths + len(env_ids)]

                if self.cfg.subterrain_sampling:
                    self.curr_subterrain_idx[env_ids] = self.subterrain_idx[
                        self.nb_sampled_paths : self.nb_sampled_paths + len(env_ids)
                    ]

            self.nb_sampled_paths += len(env_ids)

        elif self.cfg.sampling_mode == "autonomous":
            if self.cfg.terrain_level_sampling:
                if self.cfg.level_axes == "col":
                    raise NotImplementedError("Col level axes is not fully implemented yet.")

                # get the paths for the corresponding terrain level
                curr_levels, level_counts = torch.unique(
                    self._env.scene.terrain.terrain_levels[env_ids], return_counts=True
                )

                sample = torch.zeros(len(env_ids), 7, device=self.paths.device)
                if any([
                    count > (self.paths.shape[1] - self.nb_sampled_paths_per_level[level])
                    for level, count in zip(curr_levels, level_counts)
                ]):
                    self.sample_trajectories()
                    self.nb_sampled_paths = 0

                for level, count in zip(curr_levels.tolist(), level_counts.tolist()):
                    sample[self._env.scene.terrain.terrain_levels[env_ids] == level] = self.paths[
                        level, self.nb_sampled_paths_per_level[level] : self.nb_sampled_paths_per_level[level] + count
                    ]
                    self.nb_sampled_paths_per_level[level] += count
            else:
                if len(env_ids) > self._nb_generated_paths - self.nb_sampled_paths:
                    self.sample_trajectories()
                    self.nb_sampled_paths = 0

                sample = self.paths[self.nb_sampled_paths : self.nb_sampled_paths + len(env_ids)]

                if self.cfg.subterrain_sampling:
                    self.curr_subterrain_idx[env_ids] = self.subterrain_idx[
                        self.nb_sampled_paths : self.nb_sampled_paths + len(env_ids)
                    ]

            self.nb_sampled_paths += len(env_ids)

        elif self.cfg.sampling_mode == "infinite":
            if self.cfg.terrain_level_sampling:
                curr_levels, level_counts = torch.unique(
                    self._env.scene.terrain.terrain_levels[env_ids], return_counts=True
                )
                sample = torch.zeros(len(env_ids), 7, device=self.paths.device)
                for level, count in zip(curr_levels, level_counts):
                    sample_idx = torch.randperm(self._nb_generated_paths)[:count]
                    sample[self._env.scene.terrain.terrain_levels[env_ids] == level] = self.paths[level, sample_idx]
            else:
                sample_idx = torch.randperm(self._nb_generated_paths)[: len(env_ids)]
                sample = self.paths[sample_idx]

                if self.cfg.subterrain_sampling:
                    self.curr_subterrain_idx[env_ids] = self.subterrain_idx[sample_idx]

        else:
            raise ValueError(f"Invalid sampling mode: {self.cfg.sampling_mode}")

        # Update command buffers
        self.pos_command_w[env_ids] = sample[:, 3:6].to(self._env.device)

        # Update spawn locations and heading buffer
        self.pos_spawn_w[env_ids] = sample[:, :3].to(self._env.device)
        self.pos_spawn_w[env_ids, 2] += self.cfg.z_offset_spawn

        # Calculate the spawn and goal heading based on the goal position
        self.heading_spawn_w[env_ids] = torch.atan2(
            self.pos_command_w[env_ids, 1] - self.pos_spawn_w[env_ids, 1],
            self.pos_command_w[env_ids, 0] - self.pos_spawn_w[env_ids, 0],
        )
        self.heading_command_w[env_ids] = self.heading_spawn_w[env_ids]

        # reset distance tracking for progress-based subgoal updates
        self.closes_distance_to_goal[env_ids] = torch.norm(
            self.pos_spawn_w[env_ids] - self.pos_command_w[env_ids], dim=1
        )

        # Update path length buffer
        self.path_length_command[env_ids] = sample[:, 6].to(self._env.device)

        # Update intermediate points command / full path buffer
        if self._return_intermediate_points:
            # Derive the point count from the path width instead of -1: in "bounded" mode the last
            # reset truncates ``env_ids`` to the paths that are left, which can be none at all. A
            # zero-row ``sample`` then makes ``-1`` ambiguous and reshape raises. Only policies with
            # num_subgoals > 0 reach this block, which is why bounded sweeps failed for those alone.
            num_intermediate = (sample.shape[1] - 7) // 3
            if hasattr(self, "intermediate_points_w"):
                self.intermediate_points_w[env_ids] = (
                    sample[:, 7:].reshape(sample.shape[0], num_intermediate, 3).to(self._env.device)
                )
            else:
                self.intermediate_points_w = (
                    sample[:, 7:].reshape(sample.shape[0], num_intermediate, 3).to(self._env.device)
                )
            # ensure last point is the goal position
            self.intermediate_points_w[env_ids, -1] = sample[:, 3:6].to(self._env.device)
            if self.intermediate_points_command_w is not None:
                self._update_subgoals(env_ids, sample[:, :3].to(self._env.device))

        # NOTE: the reset event is called before the new goal commands are generated, i.e. the spawn locations are
        # updated before the new goal commands are generated. To repsawn with the correct locations, we call here the
        # update spawn locations function
        if self.cfg.reset_term_names:
            if isinstance(self.cfg.reset_term_names, str):
                reset_term_names = [self.cfg.reset_term_names]
            else:
                reset_term_names = self.cfg.reset_term_names

            for reset_term_name in reset_term_names:
                reset_term_idx = self._env.event_manager.active_terms["reset"].index(reset_term_name)
                term_cfg = self._env.event_manager._mode_term_cfgs["reset"][reset_term_idx]
                params = dict(term_cfg.params)
                if "trigger" in params:
                    params["trigger"] = True
                term_cfg.func(self._env, env_ids, **params)

    def _update_subgoals(self, env_ids: torch.Tensor, curr_position: torch.Tensor):
        intermediate_points_distance = torch.cdist(
            self.intermediate_points_w[env_ids], curr_position.unsqueeze(1)
        ).squeeze(-1)

        # set distances prev. to minimum one to zero
        min_idx = intermediate_points_distance.argmin(dim=1)
        idx = torch.arange(intermediate_points_distance.shape[1], device=intermediate_points_distance.device)
        mask = idx.unsqueeze(0) < min_idx.unsqueeze(1)
        intermediate_points_distance = intermediate_points_distance.masked_fill(mask, 0.0)

        for subgoal_idx in range(self.cfg.num_subgoals):
            curr_subgoal_distance = intermediate_points_distance - self.cfg.subgoal_distances[subgoal_idx]
            curr_subgoal_idx = torch.argmin(torch.abs(curr_subgoal_distance), dim=-1)
            self.intermediate_points_command_w[env_ids, subgoal_idx] = self.intermediate_points_w[
                env_ids, curr_subgoal_idx
            ].to(self._env.device)

    def _update_command(self):
        """Re-target the position command to the current root position and heading."""
        target_vec = self.pos_command_w - self.robot.data.root_pos_w[:, :3]
        target_vec[:, 2] = 0.0  # ignore z component
        self.pos_command_b[:] = quat_apply_inverse(yaw_quat(self.robot.data.root_quat_w), target_vec)

        # update the heading command in the base frame
        # heading_w is angle world x axis to robot base x axis
        self.heading_command_b[:] = wrap_to_pi(self.heading_command_w - self.robot.data.heading_w)

        # update the distance to goal
        self.distance_to_goal = torch.norm(self.robot.data.root_pos_w - self.pos_command_w, dim=1)

        # update close distance to goal
        self.closes_distance_to_goal = torch.min(self.closes_distance_to_goal, self.distance_to_goal)

        # update the intermediate points command
        if self.intermediate_points_command_w is not None:
            if self.cfg.subgoal_update_mode == "constant":
                self._update_subgoals(env_ids=self._all_indices, curr_position=self.robot.data.root_pos_w)
            elif self.cfg.subgoal_update_mode == "progress":
                env_subgoal_update = torch.linalg.norm(
                    self.pos_command_w - self.intermediate_points_command_w[:, 0], dim=1
                ) > torch.max(
                    self.closes_distance_to_goal - self.cfg.subgoal_update_threshold,
                    torch.zeros(self.num_envs, device=self.device),
                )
                if env_subgoal_update.any():
                    self._update_subgoals(
                        env_ids=env_subgoal_update, curr_position=self.robot.data.root_pos_w[env_subgoal_update]
                    )

            target_vec = self.intermediate_points_command_w - self.robot.data.root_pos_w[:, :3]
            target_vec[..., 2] = 0.0  # ignore z component
            self.intermediate_points_command_b[..., :3] = quat_apply_inverse(
                yaw_quat(self.robot.data.root_quat_w), target_vec
            )

    def _update_metrics(self):
        """Update metrics."""
        self.metrics["error_pos"] = torch.norm(self.pos_command_w - self.robot.data.root_pos_w[:, :3], dim=1)

        if hasattr(self, "failed_path_buffer"):
            self.metrics["success_rate_failed_paths"] = self.failed_path_buffer.success_rate

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Set the debug visualization for the command.

        Args:
            debug_vis (bool): Whether to enable debug visualization.
        """
        # init all debug markers common for all goal command generators
        super()._set_debug_vis_impl(debug_vis)

        # create markers if necessary for the first time
        # for each marker type check that the correct command properties exist eg. need spawn position for spawn marker
        if debug_vis:
            if not hasattr(self, "box_spawn_visualizer"):
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/position_goal"
                marker_cfg.markers["cuboid"].size = (0.3, 0.3, 0.3)
                marker_cfg.markers["cuboid"].visual_material.diffuse_color = (0.0, 1.0, 0.0)
                self.box_spawn_visualizer = VisualizationMarkers(marker_cfg)
                self.box_spawn_visualizer.set_visibility(True)
            if not hasattr(self, "goal_heading_visualizer"):
                marker_cfg = CYLINDER_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/goal_heading"
                marker_cfg.markers["cylinder"].height = 1
                marker_cfg.markers["cylinder"].radius = 0.03
                marker_cfg.markers["cylinder"].visual_material.diffuse_color = (0, 0, 1.0)
                self.goal_heading_visualizer = VisualizationMarkers(marker_cfg)
                self.goal_heading_visualizer.set_visibility(True)
            if not hasattr(self, "intermediate_points_visualizer") and self.cfg.num_subgoals > 0:
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/intermediate_points"
                marker_cfg.markers["cuboid"].size = (0.3, 0.3, 0.3)
                marker_cfg.markers["cuboid"].visual_material.diffuse_color = (0.5, 1.0, 0.0)
                self.intermediate_points_visualizer = VisualizationMarkers(marker_cfg)
                self.intermediate_points_visualizer.set_visibility(True)
        else:
            if hasattr(self, "box_spawn_visualizer"):
                self.box_spawn_visualizer.set_visibility(False)
            if hasattr(self, "heading_goal_visualizer"):
                self.goal_heading_visualizer.set_visibility(False)
            if hasattr(self, "intermediate_points_visualizer"):
                self.intermediate_points_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event, env_ids: Sequence[int] | None = None):
        """Callback function for the debug visualization."""
        if env_ids is None:
            env_ids = slice(None)

        # call the base class debug visualization
        super()._debug_vis_callback(event, env_ids)

        # update spawn marker if it exists
        self.box_spawn_visualizer.visualize(self.pos_spawn_w[env_ids])

        # command heading marker
        orientations = quat_from_euler_xyz(
            torch.zeros_like(self.heading_command_w),
            torch.zeros_like(self.heading_command_w),
            self.heading_command_w,
        )
        translations = self.pos_command_w + quat_apply(
            orientations, torch.Tensor([0.5, 0, 0]).to(self.device).repeat(orientations.shape[0], 1)
        )
        self.goal_heading_visualizer.visualize(translations[env_ids], orientations[env_ids])

        # intermediate points marker
        if self.intermediate_points_command_w is not None and hasattr(self, "intermediate_points_visualizer"):
            self.intermediate_points_visualizer.visualize(self.intermediate_points_command_w[env_ids].reshape(-1, 3))
