# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Sub-module containing command generators for the position-based locomotion task."""

from __future__ import annotations

import itertools
import math
import torch
from collections.abc import Sequence
from scipy.spatial import KDTree
from typing import TYPE_CHECKING

from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import CUBOID_MARKER_CFG
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from nav_suite.terrain_analysis import TerrainAnalysis, TerrainAnalysisSingleton

from .goal_command_base import GoalCommandBaseTerm

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .consecutive_goal_command_cfg import ConsecutiveGoalCommandCfg


class ConsecutiveGoalCommand(GoalCommandBaseTerm):
    r"""Command that generates goal position commands based on terrain and defines the corresponding spawn locations.
    The goal commands are either sampled from RRT or from predefined fixed coordinates defined in the config.

    The goal coordinates/ commands are passed to the planners that generate the actual velocity commands.
    Goal coordinates are sampled in the world frame and then always transformed in the local robot frame.
    """

    cfg: ConsecutiveGoalCommandCfg
    """Configuration for the command."""

    def __init__(self, cfg: ConsecutiveGoalCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command class.

        Args:
            cfg: The configuration parameters for the command.
            env: The environment object.
        """
        super().__init__(cfg, env)

        ###
        # Init Buffers
        ###

        # -- goal commands in base frame: (x, y, z)
        self.pos_command_b = torch.zeros_like(self.pos_command_w)

        self.path_length_command = torch.zeros(self.num_envs, device=self.device)

        # -- intermediate points command
        if self.cfg.num_subgoals > 0:
            self.intermediate_points_command_w = torch.zeros(
                self.num_envs, self.cfg.num_subgoals, 3, device=self.device
            )
            self.intermediate_points_command_b = torch.zeros(
                self.num_envs, self.cfg.num_subgoals, 3, device=self.device
            )
            self.intermediate_points_w = torch.zeros(
                self.num_envs, self.cfg.max_intermediate_points, 3, device=self.device
            )
            self._all_indices = torch.arange(self.num_envs, device=self.device)
            self.closes_distance_to_goal = torch.zeros(self.num_envs, device=self.device)

        ###
        # Terrain analysis (check if singleton is used and available)
        ###
        if (
            hasattr(self.cfg.terrain_analysis.class_type, "instance")
            and self.cfg.terrain_analysis.class_type.instance() is not None
        ):
            self._analysis: TerrainAnalysisSingleton = self.cfg.terrain_analysis.class_type.instance()
        else:
            self._analysis: TerrainAnalysis | TerrainAnalysisSingleton = self.cfg.terrain_analysis.class_type(
                self.cfg.terrain_analysis, scene=self._env.scene
            )
        self._analysis.analyse()
        self._fit_node_kd_tree()

        ###
        # Spawn locations (x, y, z, heading)
        ###
        self.pos_spawn_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_spawn_w = torch.zeros(self.num_envs, device=self.device)
        # Sample initial spawn locations
        self._sample_spawn_points()

        ###
        # Subterrain idx
        ###
        if self.cfg.subterrain_sampling:
            self.curr_subterrain_idx = torch.ones(self.num_envs, device=self.device, dtype=torch.long) * -1

        ###
        # Metrics
        ###
        self.metrics["error_pos"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "ConsecutiveGoalCommandGenerator:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired base position in base frame. Shape is (num_envs, 3)."""
        return self.pos_command_b

    @property
    def analysis(self) -> TerrainAnalysis | TerrainAnalysisSingleton:
        """The terrain analysis object."""
        return self._analysis

    @property
    def all_path_completed(self) -> bool:
        """As paths are consecutivly new sampled, this is always False."""
        return False

    """
    Operations
    """

    def update_spawn_pos(self, env_ids: Sequence[int] | torch.Tensor):
        """Update the spawn locations for the specified environments.

        ``self._spawn_idx[r, c]`` tracks how many samples from subterrain ``(r, c)``'s pool have
        been consumed so far. For each reset call, envs are grouped by their assigned subterrain
        and the next ``k`` samples (one per env in that group) are drawn from that pool, then the
        counter is advanced by ``k``. This guarantees no two envs in the same subterrain ever
        receive the same sample within a refresh cycle.
        """
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        num_cols = self.samples.shape[1]
        samples_per_terrain = self.samples.shape[2]

        # group env_ids by their assigned subterrain
        env_subterrains = self._env_to_subterrain_map[env_ids]
        flat_subterrains = env_subterrains[:, 0] * num_cols + env_subterrains[:, 1]
        unique_subs, counts = flat_subterrains.unique(return_counts=True)
        rows = (unique_subs // num_cols).long()
        cols = (unique_subs % num_cols).long()

        # refill all pools if any used pool would overflow
        if torch.any(self._spawn_idx[rows, cols] + counts > samples_per_terrain):
            self._sample_spawn_points()
            # ``_sample_spawn_points`` re-randomizes ``_env_to_subterrain_map`` -- recompute groups
            env_subterrains = self._env_to_subterrain_map[env_ids]
            flat_subterrains = env_subterrains[:, 0] * num_cols + env_subterrains[:, 1]
            unique_subs, counts = flat_subterrains.unique(return_counts=True)

        # draw the next ``count`` samples from each used pool and advance the counter
        for sub_id, cnt in zip(unique_subs.tolist(), counts.tolist()):
            row = sub_id // num_cols
            col = sub_id % num_cols
            start = int(self._spawn_idx[row, col].item())
            end = start + int(cnt)
            affected = env_ids[flat_subterrains == sub_id]
            self.pos_spawn_w[affected] = self.samples[row, col, start:end].to(self.device)
            if self.cfg.subterrain_sampling:
                self.curr_subterrain_idx[affected] = self.subterrain_idx[row, col, start:end]
            self._spawn_idx[row, col] = end

        self.pos_spawn_w[env_ids, 2] += self.cfg.z_offset_spawn
        self.heading_spawn_w[env_ids] *= 0

    """
    Implementation specific functions.
    """

    def _fit_node_kd_tree(self):
        """Fit the kd-tree used to map a robot position to its closest graph node.

        Isolated nodes are pruned out of the tree, so ``_mapping_kd_tree_to_graph`` translates a
        tree index back to the index into :attr:`TerrainAnalysis.points`.
        """
        pruning_tensor = torch.ones(self._analysis.points.shape[0], dtype=bool, device=self.device)
        pruning_tensor[self._analysis.isolated_points_ids] = False
        self._kd_tree = KDTree(self._analysis.points[pruning_tensor].cpu().numpy())
        self._mapping_kd_tree_to_graph = torch.arange(pruning_tensor.sum(), device=self.device)
        self._mapping_kd_tree_to_graph += torch.cumsum(~pruning_tensor, 0)[pruning_tensor]

    def on_graph_rebuilt(self):
        """Refresh every cache that indexes into the traversability graph.

        Call after :meth:`~nav_suite.terrain_analysis.TerrainAnalysis.set_robot_buffer_path` (or any
        other re-``analyse``): ``points``, ``samples`` and ``isolated_points_ids`` are all replaced
        by the rebuild, which silently invalidates the kd-tree and the spawn points sampled from the
        old node indexing. This class has no ``sample_trajectories`` -- it samples goals per reset
        straight off the analysis -- so the kd-tree and the spawn points are what need refreshing.
        """
        self._fit_node_kd_tree()
        self._sample_spawn_points()

    def _sample_spawn_points(self):
        """Sample spawn points for the environments (x, y, z, heading)."""

        # get the number of subterrains
        num_subterrains = math.prod(self._env.scene.terrain.terrain_origins.shape[:2])

        # split samples by subterrain to get spawn locations
        self.samples = self._analysis.split_samples_by_terrain(
            num_samples_per_terrain=self.num_envs * num_subterrains,
            min_path_length=self.cfg.path_length_range[0],
            max_path_length=self.cfg.path_length_range[1],
            filter_target_within_terrain=False,
            terrain_level_sampling=False,
            level_axes=self.cfg.level_axes,
        )[0][..., :3].to(self.device)
        # -- repeat if too little samples
        num_sampled_paths = math.prod(self.samples.shape[:-1])
        if num_sampled_paths < self.num_envs:
            self.samples = torch.repeat_interleave(self.samples, (self.num_envs // num_sampled_paths) + 1, dim=-2)
        # -- get the subterrain / level idx for each path
        num_terrains = torch.arange(math.prod(self.samples.shape[:-2]), device=self.device, dtype=torch.long)
        num_terrains = num_terrains.reshape(*self.samples.shape[:-2])
        self.subterrain_idx = torch.repeat_interleave(num_terrains[..., None], self.samples.shape[-2], dim=-1)

        env_to_subterrain_map = torch.tensor(
            list(
                itertools.product(*[
                    range(self._env.scene.terrain.terrain_origins.shape[0]),
                    range(self._env.scene.terrain.terrain_origins.shape[1]),
                ])
            ),
            device=self.device,
        )
        env_per_subterrain = self.num_envs // num_subterrains
        random_choice_idx = torch.randint(0, num_subterrains, (self.num_envs - env_per_subterrain * num_subterrains,))
        self._env_to_subterrain_map = torch.cat(
            (env_to_subterrain_map.repeat(env_per_subterrain, 1), env_to_subterrain_map[random_choice_idx])
        )

        # Per-subterrain consumption counter: ``_spawn_idx[r, c]`` tracks how many samples from
        # subterrain ``(r, c)``'s pool have already been handed out. Shape matches the leading
        # dimensions of ``self.samples`` so any pool exhaustion triggers a refill in
        # ``update_spawn_pos``.
        self._spawn_idx = torch.zeros(self.samples.shape[:2], dtype=torch.long, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        """Sample new goal commands for the specified environments.

        Args:
            env_ids (Sequence[int]): The list of environment IDs to resample.
        """
        # get the robot position for the environment
        robot_pos = self.robot.data.root_pos_w[env_ids, :3]

        # queery the closest node in the kd tree
        _, node_ids = self._kd_tree.query(robot_pos.cpu().numpy(), k=1)

        # map node ids to the graph
        node_ids = self._mapping_kd_tree_to_graph[node_ids]

        # sample a goal from the samples generated from the graph
        for env_id, node_id in zip(env_ids, node_ids):
            # get all samples
            samples = self._analysis.samples[self._analysis.samples[:, 0] == node_id]
            if self.cfg.path_length_range is not None:
                samples_filtered = torch.logical_and(
                    samples[:, 2] >= self.cfg.path_length_range[0], samples[:, 2] <= self.cfg.path_length_range[1]
                )
                if torch.any(samples_filtered):  # catch the case that all samples are filtered
                    samples = samples[samples_filtered]
            if self.cfg.distance_to_prev_spawn > 0.0:
                samples_filtered = (
                    torch.norm(self._analysis.points[samples[:, 1].long()] - self.pos_spawn_w[env_id], dim=1)
                    > self.cfg.distance_to_prev_spawn
                )
                if torch.any(samples_filtered):
                    samples = samples[samples_filtered]
            sample = samples[torch.randint(0, samples.shape[0], (1,))[0]].to(self.device)
            # sample a goal
            self.pos_command_w[env_id] = self._analysis.points[sample[1].long(), :3]
            # Update path length buffer
            self.path_length_command[env_id] = sample[2]

            # compute and store dense intermediate path points for subgoal selection
            if self.cfg.num_subgoals > 0:
                intermediate_pts = self._analysis.compute_intermediate_points(int(node_id), int(sample[1].long()))
                n = min(intermediate_pts.shape[0], self.cfg.max_intermediate_points)
                self.intermediate_points_w[env_id, :n] = intermediate_pts[:n, :3].to(self.device)
                if n < self.cfg.max_intermediate_points:
                    self.intermediate_points_w[env_id, n:] = intermediate_pts[-1, :3].to(self.device)

        # set the prev. robot position as the spawn location
        self.pos_spawn_w[env_ids] = robot_pos
        self.pos_spawn_w[env_ids, 2] += self.cfg.z_offset_spawn
        self.heading_spawn_w[env_ids] = self.robot.data.heading_w[env_ids]

        # select initial subgoal positions from the dense path
        if self.cfg.num_subgoals > 0:
            env_ids_tensor = (
                env_ids if isinstance(env_ids, torch.Tensor) else torch.tensor(list(env_ids), device=self.device)
            )
            self._update_subgoals(env_ids_tensor, robot_pos)
            self.closes_distance_to_goal[env_ids] = torch.norm(robot_pos - self.pos_command_w[env_ids], dim=1)

        # update the subterrain idx for the start position
        if self.cfg.subterrain_sampling:
            row_col_idxs = self._analysis.compute_point_terrain_idxs(robot_pos)
            self.curr_subterrain_idx[env_ids] = (
                row_col_idxs[:, 0] * self._env.scene.terrain.cfg.terrain_generator.num_cols + row_col_idxs[:, 1]
            )

        # re-run the reset event terms that depend on the freshly sampled goal / subgoals (e.g. subgoal noise).
        # These terms typically opt out of the normal reset loop via ``trigger=False`` and are only executed here,
        # after the new goal commands have been set. This mirrors ``GoalCommand._resample_command`` so that the
        # consecutive command applies the same noise augmentation on every (re)sampled goal.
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

        # set distances prior to the closest point to zero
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

        # update commands which are close to the goal
        goal_dist = torch.norm(target_vec, dim=1)
        close_goal = goal_dist < self.cfg.resample_distance_threshold
        if torch.any(close_goal):
            self._resample_command(torch.where(close_goal)[0])
            target_vec[close_goal] = self.pos_command_w[close_goal] - self.robot.data.root_pos_w[close_goal, :3]
            target_vec[close_goal, 2] = 0.0  # ignore z component

        self.pos_command_b[:] = quat_apply_inverse(yaw_quat(self.robot.data.root_quat_w), target_vec)

        # update intermediate points command
        if self.cfg.num_subgoals > 0:
            self.closes_distance_to_goal = torch.min(self.closes_distance_to_goal, goal_dist)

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

            subgoal_target_vec = self.intermediate_points_command_w - self.robot.data.root_pos_w[:, :3].unsqueeze(1)
            subgoal_target_vec[..., 2] = 0.0  # ignore z component
            self.intermediate_points_command_b[..., :3] = quat_apply_inverse(
                yaw_quat(self.robot.data.root_quat_w).unsqueeze(1).expand(-1, self.cfg.num_subgoals, -1),
                subgoal_target_vec,
            )

    def _set_debug_vis_impl(self, debug_vis: bool):
        super()._set_debug_vis_impl(debug_vis)
        if debug_vis:
            if not hasattr(self, "intermediate_points_visualizer") and self.cfg.num_subgoals > 0:
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/intermediate_points"
                marker_cfg.markers["cuboid"].size = (0.3, 0.3, 0.3)
                marker_cfg.markers["cuboid"].visual_material.diffuse_color = (0.5, 1.0, 0.0)
                self.intermediate_points_visualizer = VisualizationMarkers(marker_cfg)
                self.intermediate_points_visualizer.set_visibility(True)
        else:
            if hasattr(self, "intermediate_points_visualizer"):
                self.intermediate_points_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        super()._debug_vis_callback(event, env_ids)
        if self.cfg.num_subgoals > 0 and hasattr(self, "intermediate_points_visualizer"):
            self.intermediate_points_visualizer.visualize(self.intermediate_points_command_w[env_ids].reshape(-1, 3))

    def _update_metrics(self):
        """Update metrics."""
        self.metrics["error_pos"] = torch.norm(self.pos_command_w - self.robot.data.root_pos_w[:, :3], dim=1)
