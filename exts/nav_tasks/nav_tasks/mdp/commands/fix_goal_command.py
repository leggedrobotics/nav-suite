# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Sub-module containing command generators for the position-based locomotion task."""

from __future__ import annotations

import torch
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.utils.math import quat_apply_inverse, sample_uniform, wrap_to_pi, yaw_quat

from nav_suite.terrain_analysis import TerrainAnalysis, TerrainAnalysisSingleton

from .goal_command_base import GoalCommandBaseTerm

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .fix_goal_command_cfg import FixGoalCommandCfg


class FixGoalCommand(GoalCommandBaseTerm):
    r"""Fixed goal command generator.

    The goals are provided relative to the terrain origin. The goal is fixed and does not change during the episode and
    is the same for all environments. The goal is provided in the world frame and is transformed to the base frame of
    the robot.
    """

    cfg: FixGoalCommandCfg
    """Configuration for the command."""

    def __init__(self, cfg: FixGoalCommandCfg, env: ManagerBasedRLEnv):
        """Initialize the command class.

        Args:
            cfg: The configuration parameters for the command.
            env: The environment object.

        Raises:
            AssertionError: If ``trajectory_num_samples`` is not divisible by ``num_envs``.
        """
        super().__init__(cfg, env)
        # -- robot
        self.robot: Articulation = env.scene[cfg.asset_name]

        if self.cfg.subterrain_sampling and self.cfg.equal_subterrain_distribution:
            assert (
                env.scene.terrain.cfg.terrain_type == "generator"
            ), "Equal subterrain distribution is only supported for generated terrains."
            # override the env_origins to be equal distributed over all subterrains
            self._used_env_origins = env.scene.terrain.terrain_origins.reshape(-1, 3).repeat(
                self.num_envs // env.scene.terrain.terrain_origins.shape[0], 1
            )[: self.num_envs]
        else:
            self._used_env_origins = env.scene.env_origins.clone()

        # get the relative location of the terrain origin from which the goal position is set
        env_terrain_center = torch.zeros((self.num_envs, 3), device=self.device)
        if self.cfg.relative_terrain_origin == "center" and env.scene.terrain.cfg.terrain_type == "generator":
            # check if terrain origins are defined
            assert env.scene.terrain.terrain_origins is not None, "Terrain origins are not defined."
            # compute the terrain center of each subterrain for each environment
            # necessary as the env_origin does not have to align with the terrain center
            subterrain_shape = env.scene.terrain.terrain_origins.shape[:2]
            subterrain_size = env.scene.terrain.cfg.terrain_generator.size
            grid_x, grid_y = torch.meshgrid(
                torch.arange(
                    (1 - subterrain_shape[0]) * subterrain_size[0] / 2,
                    subterrain_size[0] * (subterrain_shape[0]) / 2,
                    subterrain_size[0],
                    device=self.device,
                ),
                torch.arange(
                    (1 - subterrain_shape[1]) * subterrain_size[1] / 2,
                    subterrain_size[1] * (subterrain_shape[1]) / 2,
                    subterrain_size[1],
                    device=self.device,
                ),
                indexing="ij",
            )
            terrain_center = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)

            # map env_origins to closest terrain center
            env_origins = self._used_env_origins[:, :2]
            env_origins = env_origins.unsqueeze(1).expand(-1, subterrain_shape[0] * subterrain_shape[1], -1)
            terrain_center_expand = terrain_center.unsqueeze(0).expand(env_origins.shape[0], -1, -1)
            env_terrain_center[:, :2] = terrain_center[
                torch.argmin(torch.norm(env_origins - terrain_center_expand, dim=-1), dim=-1)
            ]
            env_terrain_center[:, 2] = self._used_env_origins[:, 2]

        else:
            # use the defined terrain origin which can be shifted from the actual terrain center
            env_terrain_center[:] = self._used_env_origins

        # -- goal commands: (x, y, z)
        self.pos_command_w = env_terrain_center + torch.tensor(self.cfg.fix_goal_position, device=self.device)
        self.pos_command_b = torch.zeros_like(self.pos_command_w)
        # perturb the goal positions
        self.pos_command_w += torch.hstack([
            sample_uniform(self.cfg.goal_rand_x[0], self.cfg.goal_rand_x[1], (self.num_envs, 1), device=self.device),
            sample_uniform(self.cfg.goal_rand_y[0], self.cfg.goal_rand_y[1], (self.num_envs, 1), device=self.device),
            torch.zeros((self.num_envs, 1), device=self.device),
        ])

        # heading command is just straight forward
        self.heading_command_w = torch.zeros(self.num_envs, device=self.device)
        self.heading_command_b = torch.zeros_like(self.heading_command_w)

        # -- spawn locations (x, y, z, heading)
        self.pos_spawn_w = self._used_env_origins.clone()
        self.pos_spawn_w[:, 2] += self.robot.data.default_root_state[:, 2]
        self.heading_spawn_w = torch.zeros(self.num_envs, device=self.device)

        self.path_length_command = torch.zeros(self.num_envs, device=self.device)

        if self.cfg.terrain_analysis is not None:
            # check if singleton is used and available
            if (
                hasattr(self.cfg.terrain_analysis.class_type, "instance")
                and self.cfg.terrain_analysis.class_type.instance() is not None
            ):
                self._analysis = self.cfg.terrain_analysis.class_type.instance()
            else:
                self._analysis = self.cfg.terrain_analysis.class_type(self.cfg.terrain_analysis, scene=self._env.scene)

            # get the height map of the terrain to elevate the goal positions
            if self.cfg.project_onto_terrain:
                self.pos_command_w[:, 2] += self._analysis.get_height(self.pos_command_w[:, :2])
        else:
            self._analysis = None

        # -- subgoal / intermediate points initialization
        if self.cfg.num_subgoals > 0:
            if self.cfg.fix_subgoal_positions is None and self._analysis is None:
                warnings.warn(
                    "[FixGoalCommand] Neither 'fix_subgoal_positions' nor 'terrain_analysis' are configured. "
                    "Automatically setting subgoal_update_mode to 'goal' (subgoals will match the goal position).",
                    stacklevel=2,
                )
                self.cfg.subgoal_update_mode = "goal"

            self.intermediate_points_command_w = torch.zeros(
                self.num_envs, self.cfg.num_subgoals, 3, device=self.device
            )
            self.intermediate_points_command_b = torch.zeros(
                self.num_envs, self.cfg.num_subgoals, 3, device=self.device
            )
            self._all_indices = torch.arange(self.num_envs, device=self.device)

            if self.cfg.fix_subgoal_positions is not None:
                assert len(self.cfg.fix_subgoal_positions) == self.cfg.num_subgoals, (
                    f"[FixGoalCommand] fix_subgoal_positions has {len(self.cfg.fix_subgoal_positions)} entries "
                    f"but num_subgoals is {self.cfg.num_subgoals}."
                )
                for i, subgoal_pos in enumerate(self.cfg.fix_subgoal_positions):
                    self.intermediate_points_command_w[:, i] = env_terrain_center + torch.tensor(
                        subgoal_pos, device=self.device
                    )
                if self.cfg.project_onto_terrain and self._analysis is not None:
                    for i in range(self.cfg.num_subgoals):
                        self.intermediate_points_command_w[:, i, 2] += self._analysis.get_height(
                            self.intermediate_points_command_w[:, i, :2]
                        )
            elif self.cfg.subgoal_update_mode == "goal":
                self.intermediate_points_command_w[:] = self.pos_command_w.unsqueeze(1).expand_as(
                    self.intermediate_points_command_w
                )
            else:
                # terrain analysis-based subgoals: allocate dense path point buffer
                self.intermediate_points_w = torch.zeros(
                    self.num_envs, self.cfg.max_intermediate_points, 3, device=self.device
                )
                if not hasattr(self._analysis, "graph"):
                    self._analysis.analyse()

            if self.cfg.subgoal_update_mode == "progress":
                self.distance_to_goal = torch.zeros(self.num_envs, device=self.device)
                self.closes_distance_to_goal = torch.ones(self.num_envs, device=self.device) * float("inf")
        else:
            self.intermediate_points_command_w = None
            self.intermediate_points_command_b = None

        # EVAL case that maximum number of samples is set
        if self.cfg.trajectory_num_samples is not None:
            assert self.cfg.trajectory_num_samples % env.num_envs == 0, (
                "[FixGoalCommand] ``trajectory_num_samples`` must be divisible by ``num_envs`` to allow for equal"
                " sampling of paths per environment."
            )

            self.all_goals = self.pos_command_w.unsqueeze(1).expand(
                -1, self.cfg.trajectory_num_samples // env.num_envs, -1
            )
            self.all_spawn_locations = (
                self._used_env_origins.clone()
                .unsqueeze(1)
                .expand(-1, self.cfg.trajectory_num_samples // env.num_envs, -1)
            )
            # perturb the goal positions
            self.all_goals = self.all_goals + torch.concat(
                [
                    sample_uniform(
                        self.cfg.goal_rand_x[0],
                        self.cfg.goal_rand_x[1],
                        (env.num_envs, self.cfg.trajectory_num_samples // env.num_envs, 1),
                        device=self.device,
                    ),
                    sample_uniform(
                        self.cfg.goal_rand_y[0],
                        self.cfg.goal_rand_y[1],
                        (env.num_envs, self.cfg.trajectory_num_samples // env.num_envs, 1),
                        device=self.device,
                    ),
                    torch.zeros((env.num_envs, self.cfg.trajectory_num_samples // env.num_envs, 1), device=self.device),
                ],
                dim=-1,
            )
            # perturb the start positions
            self.all_spawn_locations = self.all_spawn_locations + torch.concat(
                [
                    sample_uniform(
                        self.cfg.start_rand[0],
                        self.cfg.start_rand[1],
                        self.all_spawn_locations[..., :2].shape,
                        device=self.device,
                    ),
                    torch.ones(self.all_spawn_locations[..., 2].shape, device=self.device).unsqueeze(-1) * 0.1,
                ],
                dim=-1,
            )

            if self.cfg.terrain_analysis is not None:
                self._analysis.analyse()
                # get the ground truth path length
                self.all_path_length_command = self._analysis.shortest_path_lengths(
                    self.all_spawn_locations.reshape(-1, 3), self.all_goals.reshape(-1, 3)
                ).reshape(self.all_goals.shape[:2])

                # check if want to project the goal points onto the terrain
                if self.cfg.project_onto_terrain:
                    self.all_goals[:, :, 2] += self._analysis.get_height(
                        self.all_goals[..., :2].reshape(-1, 2)
                    ).reshape(self.all_goals.shape[:2])

                # precompute intermediate points for terrain-based subgoals
                if (
                    self.cfg.num_subgoals > 0
                    and self.cfg.fix_subgoal_positions is None
                    and self.cfg.subgoal_update_mode != "goal"
                ):
                    self.all_intermediate_points = self._compute_path_intermediate_points(
                        self.all_spawn_locations.reshape(-1, 3),
                        self.all_goals.reshape(-1, 3),
                    ).reshape(*self.all_goals.shape[:2], self.cfg.max_intermediate_points, 3)
            else:
                self.all_path_length_command = torch.zeros(self.all_goals.shape[:2], device=self.device)

        # record the subterrain index for all paths
        if self.cfg.subterrain_sampling:
            # group the environment origin to an environment index
            terrain_origins_min = env.scene.terrain.terrain_origins.reshape(-1, 3).min(dim=0)[0]

            self.curr_subterrain_idx = (
                (self._used_env_origins[:, 0] - terrain_origins_min[0])
                // env.scene.terrain.cfg.terrain_generator.size[0]
            ) * env.scene.terrain.terrain_origins.shape[1] + (
                (self._used_env_origins[:, 1] - terrain_origins_min[1])
                / env.scene.terrain.cfg.terrain_generator.size[1]
            ).round()

        self.not_updated_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.prev_not_updated_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.nb_sampled_paths = 0
        self.path_idx_per_env = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)

        # -- metrics
        self.metrics["error_pos"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "FixGoalCommandGenerator:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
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
    def analysis(self) -> TerrainAnalysis | TerrainAnalysisSingleton | None:
        """The terrain analysis object."""
        return self._analysis

    @property
    def all_path_completed(self) -> torch.Tensor | bool:
        """Check if all the sampled paths have been completed by a robot (i.e. all environments are no longer updated)"""
        return self.not_updated_envs.all() if self.cfg.trajectory_num_samples is not None else False

    @property
    def nb_generated_paths(self) -> int:
        """Number of paths that have been sampled from the environment"""
        return self.cfg.trajectory_num_samples if self.cfg.trajectory_num_samples is not None else 0

    """
    Operations
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Reset the command."""
        # restart the sample only at the initial reset of all envs (before the first step): when all envs end on the
        # same later step, each continues with its next path instead of the sample starting over
        if env_ids is None or (len(env_ids) == self.num_envs and self._env.common_step_counter == 0):
            self.nb_sampled_paths = 0
            self.not_updated_envs.fill_(False)
            self.prev_not_updated_envs.fill_(False)
            self.path_idx_per_env.fill_(0)

        return super().reset(env_ids=env_ids)

    """
    Implementation specific functions.
    """

    def _resample_command(self, env_ids: Sequence[int]):
        """Sample new goal commands for the specified environments.

        Args:
            env_ids (Sequence[int]): The list of environment IDs to resample.
        """
        if self.cfg.trajectory_num_samples is not None:
            # save current state of not updated environments (necessary to log correct information for evaluation)
            self.prev_not_updated_envs = self.not_updated_envs.clone()
            # update non-updated environments
            self.not_updated_envs[env_ids[self.path_idx_per_env[env_ids] >= self.all_goals.shape[1]]] = True
            env_ids = env_ids[self.path_idx_per_env[env_ids] < self.all_goals.shape[1]]
            # Update goal and spawn locations
            self.pos_command_w[env_ids] = self.all_goals[env_ids, self.path_idx_per_env[env_ids]]
            self.pos_spawn_w[env_ids] = self.all_spawn_locations[env_ids, self.path_idx_per_env[env_ids]]
            # Update path length buffer
            self.path_length_command[env_ids] = self.all_path_length_command[env_ids, self.path_idx_per_env[env_ids]]
            # Update terrain-based subgoals from precomputed data
            if (
                self.intermediate_points_command_w is not None
                and self.cfg.fix_subgoal_positions is None
                and self.cfg.subgoal_update_mode != "goal"
            ):
                self.intermediate_points_w[env_ids] = self.all_intermediate_points[
                    env_ids, self.path_idx_per_env[env_ids]
                ]
                self._update_subgoals(env_ids, self.pos_spawn_w[env_ids])
            # Update path index
            self.nb_sampled_paths += len(env_ids)
            self.path_idx_per_env[env_ids] += 1
        else:
            # perturb the start positions
            perturbation = torch.hstack([
                sample_uniform(self.cfg.start_rand[0], self.cfg.start_rand[1], (len(env_ids), 2), device=self.device),
                torch.zeros((len(env_ids), 1), device=self.device),
            ])
            perturbation[:, 2] = 0.1
            self.pos_spawn_w[env_ids] = self._env.scene.env_origins[env_ids] + perturbation
            # Compute terrain-based subgoals for non-precomputed case
            if (
                self.intermediate_points_command_w is not None
                and self.cfg.fix_subgoal_positions is None
                and self.cfg.subgoal_update_mode != "goal"
            ):
                self.intermediate_points_w[env_ids] = self._compute_path_intermediate_points(
                    self.pos_spawn_w[env_ids], self.pos_command_w[env_ids]
                )
                self._update_subgoals(env_ids, self.pos_spawn_w[env_ids])

        # add robot height offset to the spawn position
        self.pos_spawn_w[env_ids, 2] += self.robot.data.default_root_state[env_ids, 2]

        # reset distance tracking for progress-based subgoal updates
        if hasattr(self, "closes_distance_to_goal"):
            self.closes_distance_to_goal[env_ids] = torch.norm(
                self.pos_spawn_w[env_ids] - self.pos_command_w[env_ids], dim=1
            )

    def _update_command(self):
        """Re-target the position command to the current root position."""
        target_vec = self.pos_command_w - self.robot.data.root_pos_w[:, :3]
        target_vec[:, 2] = 0.0  # ignore z component
        self.pos_command_b[:] = quat_apply_inverse(yaw_quat(self.robot.data.root_quat_w), target_vec)

        # update the heading command in the base frame
        # heading_w is angle world x axis to robot base x axis
        self.heading_command_b[:] = wrap_to_pi(self.heading_command_w - self.robot.data.heading_w)

        # update subgoals
        if self.intermediate_points_command_w is not None and self.intermediate_points_command_b is not None:
            if self.cfg.subgoal_update_mode == "goal":
                self.intermediate_points_command_w[:] = self.pos_command_w.unsqueeze(1).expand_as(
                    self.intermediate_points_command_w
                )
            # optionally update terrain-based subgoal world positions
            elif self.cfg.fix_subgoal_positions is None and self._analysis is not None:
                if self.cfg.subgoal_update_mode == "constant":
                    self._update_subgoals(env_ids=self._all_indices, curr_position=self.robot.data.root_pos_w)
                elif self.cfg.subgoal_update_mode == "progress":
                    self.distance_to_goal = torch.norm(self.robot.data.root_pos_w[:, :3] - self.pos_command_w, dim=1)
                    self.closes_distance_to_goal = torch.min(self.closes_distance_to_goal, self.distance_to_goal)
                    env_subgoal_update = torch.linalg.norm(
                        self.pos_command_w - self.intermediate_points_command_w[:, 0], dim=1
                    ) > (self.closes_distance_to_goal - self.cfg.subgoal_update_threshold)
                    if env_subgoal_update.any():
                        self._update_subgoals(
                            env_subgoal_update,
                            self.robot.data.root_pos_w[env_subgoal_update],
                        )

            # transform subgoals to base frame
            subgoal_target_vec = self.intermediate_points_command_w - self.robot.data.root_pos_w[:, :3].unsqueeze(1)
            subgoal_target_vec[..., 2] = 0.0
            N, S = self.num_envs, self.cfg.num_subgoals
            yaw_q = yaw_quat(self.robot.data.root_quat_w)
            self.intermediate_points_command_b[:] = quat_apply_inverse(
                yaw_q.unsqueeze(1).expand(N, S, 4).reshape(N * S, 4),
                subgoal_target_vec.reshape(N * S, 3),
            ).reshape(N, S, 3)

    def _update_subgoals(self, env_ids, curr_position: torch.Tensor):
        """Select subgoals from intermediate path points based on distance to current position.

        Args:
            env_ids: Environment indices, boolean mask, or slice to update.
            curr_position: Current robot positions, shape (M, 3).
        """
        intermediate_points_distance = torch.cdist(
            self.intermediate_points_w[env_ids], curr_position.unsqueeze(1)
        ).squeeze(-1)

        # set distances prev. to minimum one to -100 so they are not considered
        min_idx = intermediate_points_distance.argmin(dim=1)
        idx = torch.arange(intermediate_points_distance.shape[1], device=intermediate_points_distance.device)
        mask = idx.unsqueeze(0) < min_idx.unsqueeze(1)
        intermediate_points_distance = intermediate_points_distance.masked_fill(mask, -100)

        for subgoal_idx in range(self.cfg.num_subgoals):
            curr_subgoal_distance = intermediate_points_distance - self.cfg.subgoal_distances[subgoal_idx]
            curr_subgoal_idx = torch.argmin(torch.abs(curr_subgoal_distance), dim=-1)
            self.intermediate_points_command_w[env_ids, subgoal_idx] = self.intermediate_points_w[
                env_ids, curr_subgoal_idx
            ].to(self._env.device)

    def _compute_path_intermediate_points(
        self, spawn_positions: torch.Tensor, goal_positions: torch.Tensor
    ) -> torch.Tensor:
        """Compute intermediate points along terrain paths from spawn to goal.

        Uses the terrain analysis graph to find shortest paths and extract intermediate waypoints.

        Args:
            spawn_positions: Start positions, shape (N, 3).
            goal_positions: Goal positions, shape (N, 3).

        Returns:
            Intermediate points tensor of shape (N, max_intermediate_points, 3).
        """
        import numpy as np
        from scipy.spatial import KDTree

        max_pts = self.cfg.max_intermediate_points
        n = spawn_positions.shape[0]
        intermediate_points = torch.zeros(n, max_pts, 3, device=self.device)

        node_positions = np.array([data["pos"] for _, data in self._analysis.graph.nodes(data=True)])
        node_ids = np.array(list(self._analysis.graph.nodes))
        kdtree = KDTree(node_positions)

        _, spawn_indices = kdtree.query(spawn_positions.cpu().numpy())
        _, goal_indices = kdtree.query(goal_positions.cpu().numpy())
        spawn_node_ids = node_ids[spawn_indices]
        goal_node_ids = node_ids[goal_indices]

        for i in range(n):
            try:
                pts = self._analysis.compute_intermediate_points(int(spawn_node_ids[i]), int(goal_node_ids[i]))
                if not isinstance(pts, torch.Tensor):
                    pts = torch.tensor(pts, device=self.device, dtype=torch.float32)
                pts = pts.to(self.device)

                if pts.shape[0] > max_pts:
                    idx = torch.linspace(0, pts.shape[0] - 1, max_pts, dtype=torch.long)
                    intermediate_points[i] = pts[idx]
                elif pts.shape[0] > 0:
                    intermediate_points[i, : pts.shape[0]] = pts
                    intermediate_points[i, pts.shape[0] :] = goal_positions[i]
                else:
                    intermediate_points[i] = goal_positions[i].unsqueeze(0).expand(max_pts, -1)
            except Exception:
                intermediate_points[i] = goal_positions[i].unsqueeze(0).expand(max_pts, -1)

        return intermediate_points

    def _update_metrics(self):
        """Update metrics."""
        self.metrics["error_pos"] = torch.norm(self.pos_command_w - self.robot.data.root_pos_w[:, :3], dim=1)
