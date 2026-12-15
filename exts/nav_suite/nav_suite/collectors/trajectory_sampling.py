# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import pickle
import random
import time
import torch
from typing import TYPE_CHECKING, Literal

import omni.log
from isaaclab.scene import InteractiveScene

from .trajectory_sampling_cfg import TrajectorySamplingCfg

if TYPE_CHECKING:
    from nav_suite.terrain_analysis import TerrainAnalysis, TerrainAnalysisSingleton


class TrajectorySampling:
    def __init__(self, cfg: TrajectorySamplingCfg, scene: InteractiveScene):
        # save cfg and env
        self.cfg = cfg
        self.scene = scene

    def sample_paths(
        self,
        num_paths,
        min_path_length,
        max_path_length,
        return_intermediate_points: bool = False,
        max_number_of_intermediate_points: int = 15,
        seed: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Sample Trajectories over the entire terrain.

        Args:
            num_paths: Number of paths to sample per terrain.
            min_path_length: Minimum path length.
            max_path_length: Maximum path length.
            return_intermediate_points: Whether to return the intermediate points.
            max_number_of_intermediate_points: Maximum number of intermediate points to return.
            seed: Random seed.

        Returns:
            A tuple containing:
                - A tensor of shape [num_paths, 7] containing the sampled paths.
                - A tensor of shape [num_paths, max_number_of_intermediate_points, 3] containing the intermediate points.
        """

        # load paths if they exist
        if self.cfg.enable_saved_paths_loading:
            filename = self._get_save_path_trajectories(seed, num_paths, min_path_length, max_path_length)
            if os.path.isfile(filename):
                with open(filename, "rb") as f:
                    saved_paths = pickle.load(f)
                # add loaded path dict to data dict
                omni.log.info(
                    f"Loaded {num_paths} with [{min_path_length},{max_path_length}] length generated with seed {seed}."
                )
                saved_intermediate_points = None
                if return_intermediate_points:
                    with open(filename.replace(".pkl", "_intermediate_points.pkl"), "rb") as f:
                        saved_intermediate_points = pickle.load(f)
                return saved_paths, saved_intermediate_points

        # analyse terrain if not done yet
        if not hasattr(self, "terrain_analyser"):
            # check if singleton is used and available
            if (
                hasattr(self.cfg.terrain_analysis.class_type, "instance")
                and self.cfg.terrain_analysis.class_type.instance() is not None
            ):
                self.terrain_analyser = self.cfg.terrain_analysis.class_type.instance()
            else:
                self.terrain_analyser = self.cfg.terrain_analysis.class_type(
                    self.cfg.terrain_analysis, scene=self.scene
                )
        if not self.terrain_analyser.complete:
            self.terrain_analyser.analyse()

        # map distance to idx pairs
        random.seed(seed)

        # get index of samples within length
        within_length = (self.terrain_analyser.samples[:, 2] > min_path_length) & (
            self.terrain_analyser.samples[:, 2] <= max_path_length
        )

        # only keep the samples whose start point offers enough free space to spawn the robot
        within_length &= self.terrain_analyser.spawn_valid_mask[self.terrain_analyser.samples[:, 0].long()]

        # apply the within_length filter first
        filtered_samples = self.terrain_analyser.samples[within_length]

        # randomly permute the filtered samples
        rand_idx = torch.randperm(filtered_samples.shape[0], device=self.terrain_analyser.device)

        # select the samples
        selected_samples = filtered_samples[rand_idx][:num_paths]

        # filter edge cases
        if selected_samples.shape[0] == 0:
            raise ValueError(f"No paths found with length [{min_path_length},{max_path_length}]")
        if selected_samples.shape[0] < num_paths:
            omni.log.warn(
                f"Only {selected_samples.shape[0]} paths found with length [{min_path_length},{max_path_length}]"
                f" instead of {num_paths}"
            )

        # get start, goal and path length
        data = torch.zeros((selected_samples.shape[0], 7))
        data[:, :3] = self.terrain_analyser.points[selected_samples[:, 0].type(torch.int64)]
        data[:, 3:6] = self.terrain_analyser.points[selected_samples[:, 1].type(torch.int64)]
        data[:, 6] = selected_samples[:, 2]

        intermediate_points = None
        if return_intermediate_points:
            intermediate_points = torch.zeros((selected_samples.shape[0], max_number_of_intermediate_points, 3))
            start_time = time.perf_counter()
            for curr_sample_idx in range(selected_samples.shape[0]):
                curr_intermediate_points = self.terrain_analyser.compute_intermediate_points(
                    int(selected_samples[curr_sample_idx, 0]),
                    int(selected_samples[curr_sample_idx, 1]),
                    return_ids=False,
                )
                if len(curr_intermediate_points) > max_number_of_intermediate_points:
                    curr_intermediate_points_idx = torch.randperm(curr_intermediate_points.shape[0])[
                        :max_number_of_intermediate_points
                    ]
                    curr_intermediate_points_idx = curr_intermediate_points_idx.sort()[0]
                    intermediate_points[curr_sample_idx] = curr_intermediate_points[curr_intermediate_points_idx]
                else:
                    intermediate_points[curr_sample_idx, : len(curr_intermediate_points)] = curr_intermediate_points
                    intermediate_points[curr_sample_idx, len(curr_intermediate_points) :] = data[
                        curr_sample_idx, 3:6
                    ].repeat(max_number_of_intermediate_points - len(curr_intermediate_points), 1)
            elapsed = time.perf_counter() - start_time
            omni.log.info(
                f"compute_intermediate_points loop: {elapsed:.3f}s for {selected_samples.shape[0]} samples"
                f" ({elapsed / selected_samples.shape[0] * 1000:.2f}ms per sample)"
            )

        # save data as pickle
        if self.cfg.enable_saved_paths_loading:
            filename = self._get_save_path_trajectories(seed, num_paths, min_path_length, max_path_length)
            with open(filename, "wb") as f:
                pickle.dump(data, f)
            if return_intermediate_points:
                with open(filename.replace(".pkl", "_intermediate_points.pkl"), "wb") as f:
                    pickle.dump(intermediate_points, f)

        # define start points
        return data, intermediate_points

    def sample_paths_by_terrain(
        self,
        num_paths,
        min_path_length,
        max_path_length,
        seed: int = 1,
        filter_target_within_terrain: bool = True,
        terrain_level_sampling: bool = False,
        level_axes: Literal["row", "col"] = "row",
        return_intermediate_points: bool = False,
    ) -> torch.Tensor:
        """
        Sample Trajectories by subterrains.

        Args:
            num_paths: Number of paths to sample per terrain.
            min_path_length: Minimum path length.
            max_path_length: Maximum path length.
            seed: Random seed.
            filter_target_within_terrain: If True, the target point will be within the same terrain as the start point.
            terrain_level_sampling: If True, num_paths paths will be sampled for each terrain level instead of num_paths paths for the entire terrain.
            level_axes: The axis along which the terrain levels are sampled, can be "row" or "col".
            return_intermediate_points: Whether to return the intermediate points.

        Returns:
            A tuple containing:
                - A tensor of shape [row, col, num_paths, 7] containing the sampled paths.
                - A tensor of shape [row, col, num_paths, max_number_of_intermediate_points, 3] containing the intermediate points.
        """

        # load paths if they exist
        if self.cfg.enable_saved_paths_loading:
            if self.scene.terrain.cfg.terrain_type == "generator":
                omni.log.warn(
                    "You are loading pre-computed paths for a terrain that is being generated live. "
                    "Make sure the same random seed has been set."
                )
            filename = self._get_save_path_trajectories(seed, num_paths, min_path_length, max_path_length)
            if os.path.isfile(filename):
                with open(filename, "rb") as f:
                    saved_paths = pickle.load(f)
                    omni.log.info(
                        f"Loaded {num_paths} with [{min_path_length},{max_path_length}] length generated with"
                        f" seed {seed}."
                    )
                    saved_intermediate_points = None
                    if return_intermediate_points:
                        with open(filename.replace(".pkl", "_intermediate_points.pkl"), "rb") as f:
                            saved_intermediate_points = pickle.load(f)
                    return saved_paths, saved_intermediate_points

        assert self.scene.terrain.terrain_origins is not None, (
            "Sampling paths by terrains needs terrain origins. If you are using a USD, make sure the terrain importer "
            "assigns terrain_origins for USDs (e.g. `nav_suite.terrains.NavTerrainImporter`)."
        )

        # analyse terrain if not done yet
        if not hasattr(self, "terrain_analyser"):
            # check if singleton is used and available
            if (
                hasattr(self.cfg.terrain_analysis.class_type, "instance")
                and self.cfg.terrain_analysis.class_type.instance() is not None
            ):
                self.terrain_analyser: TerrainAnalysisSingleton = self.cfg.terrain_analysis.class_type.instance()
            else:
                self.terrain_analyser: TerrainAnalysis | TerrainAnalysisSingleton = (
                    self.cfg.terrain_analysis.class_type(self.cfg.terrain_analysis, scene=self.scene)
                )
        if not self.terrain_analyser.complete:
            self.terrain_analyser.analyse()

        # map distance to idx pairs
        random.seed(seed)

        # split the samples by terrain
        samples_by_terrain, intermediate_points = self.terrain_analyser.split_samples_by_terrain(
            num_samples_per_terrain=num_paths,
            min_path_length=min_path_length,
            max_path_length=max_path_length,
            filter_target_within_terrain=filter_target_within_terrain,
            terrain_level_sampling=terrain_level_sampling,
            level_axes=level_axes,
            return_intermediate_points=return_intermediate_points,
        )

        # save curr_data as pickle
        if self.cfg.enable_saved_paths_loading:
            filename = self._get_save_path_trajectories(seed, num_paths, min_path_length, max_path_length)
            with open(filename, "wb") as f:
                pickle.dump(samples_by_terrain, f)
            if return_intermediate_points:
                with open(filename.replace(".pkl", "_intermediate_points.pkl"), "wb") as f:
                    pickle.dump(intermediate_points, f)

        # define start points
        return samples_by_terrain, intermediate_points

    ###
    # Save paths
    ###

    def _get_save_path_trajectories(self, seed, num_path: int, min_len: float, max_len: float) -> str:
        filename = f"paths_seed{seed}_paths{num_path}_min{min_len}_max{max_len}.pkl"
        # get env name
        if isinstance(self.scene.terrain.cfg.usd_path, str):
            terrain_file_path = self.scene.terrain.cfg.usd_path
        else:
            terrain_file_path = None
            omni.log.info("Terrain is generated, trajectories will be saved under 'logs' directory.")

        if terrain_file_path:
            env_name = os.path.splitext(terrain_file_path)[0]
            # create directory if necessary
            filedir = os.path.join(terrain_file_path, env_name)
            os.makedirs(filedir, exist_ok=True)
            return os.path.join(filedir, filename)
        else:
            os.makedirs("logs", exist_ok=True)
            log_path = os.path.join("logs", filename)
            return os.path.abspath(log_path)
