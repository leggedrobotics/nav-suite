# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import math
import numpy as np
import os
import scipy.spatial.transform as tf
import time
import torch
import yaml
from scipy.spatial import ConvexHull, KDTree
from scipy.stats import qmc
from typing import TYPE_CHECKING, Literal

import carb
import isaaclab.sim as sim_utils
import isaacsim.core.utils.prims as prims_utils
import networkx as nx
import omni.log
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import RayCaster, RayCasterCamera
from isaaclab.sim import SimulationContext
from isaaclab.utils.timer import Timer
from isaaclab.utils.warp import raycast_mesh
from isaacsim.core.utils.semantics import get_semantics
from omni.physx import get_physx_scene_query_interface
from pxr import Gf, Usd, UsdGeom
from skimage.draw import line

from nav_suite.sensors import MatterportRayCaster, MatterportRayCasterCamera

from nav_tasks.utils.maths import row_hash

# TODO: @pascal-roth: workaround for RSL Multi-mesh raycaster, remove once merged
try:
    from isaaclab.utils.warp import raycast_dynamic_meshes
except ImportError:
    raycast_dynamic_meshes = None

if TYPE_CHECKING:
    from .terrain_analysis_cfg import TerrainAnalysisCfg, TerrainAnalysisSingletonCfg


class TerrainAnalysis:
    """
    TerrainAnalysis is a singleton class that performs terrain analysis on a given scene.
    """

    def __init__(self, cfg: TerrainAnalysisCfg, scene: InteractiveScene):
        # save cfg and env
        self.cfg = cfg
        self.scene = scene

        # cache for the spawn clearance mask, lazily filled by the ``spawn_valid_mask`` property
        self._spawn_valid_mask: torch.Tensor | None = None
        self._spawn_valid_fallback = False

        if self.cfg.robot_buffer_path is not None and self.cfg.robot_buffer_spawn < self.cfg.robot_buffer_path:
            raise ValueError(
                f"'robot_buffer_spawn' ({self.cfg.robot_buffer_spawn}) must be >= 'robot_buffer_path'"
                f" ({self.cfg.robot_buffer_path}) as spawn points are a subset of the graph points."
            )

        if self.scene.terrain.terrain_origins is None:
            omni.log.warn(
                "Cannot include terrain-curriculum-based analysis because terrain_origins are not defined. "
                "If you are using a USD make sure your version of IsaacLab assigns terrain origins in terrain_importer."
            )
            self.terrain_origins = None
        else:
            # Store a flat list of the terrain origin locations
            self.terrain_origins = self.scene.terrain.terrain_origins.squeeze(1)

        # load semantic costs if provided
        if self.cfg.semantic_cost_mapping is not None:
            if not os.path.exists(self.cfg.semantic_cost_mapping):
                raise FileNotFoundError(f"No semantic cost file found at: {self.cfg.semantic_cost_mapping}")

            with open(self.cfg.semantic_cost_mapping) as f:
                data = yaml.safe_load(f)

            if "semantic_costs" not in data:
                raise KeyError(
                    f"The YAML file {self.cfg.semantic_cost_mapping} does not contain 'semantic_costs' mapping"
                )

            if "defaults" in data:
                for default_key, default_value in data["defaults"].items():
                    for obstacle, obstacle_cost in data["semantic_costs"].items():
                        if obstacle_cost == f"${{{default_key}}}":
                            data["semantic_costs"][obstacle] = default_value

            self.semantic_costs = data["semantic_costs"]
        else:
            self.semantic_costs = None

    def __del__(self):
        if hasattr(self, "_raycaster"):
            del self._raycaster
            del self._raycaster_mesh_param

    """
    Properties
    """

    @property
    def device(self) -> str:
        return self.scene.device

    @property
    def complete(self) -> bool:
        return hasattr(self, "graph") and hasattr(self, "samples")

    @property
    def height_grid(self) -> torch.Tensor:
        if not hasattr(self, "_height_grid") or self._height_grid is None:
            self._setup_raycaster()
            self.construct_height_map()
        return self._height_grid

    @property
    def robot_buffer_path(self) -> float:
        """Clearance required for a point to become a node of the traversability graph.

        Falls back to :attr:`TerrainAnalysisCfg.robot_buffer_spawn` if not explicitly configured."""
        if self.cfg.robot_buffer_path is None:
            return self.cfg.robot_buffer_spawn
        return self.cfg.robot_buffer_path

    @property
    def spawn_valid_mask(self) -> torch.Tensor:
        """Mask over :attr:`points` marking the points that provide enough free space to spawn the robot.

        A point is spawn-valid if at least :attr:`TerrainAnalysisCfg.robot_buffer_spawn` of free space surrounds it,
        which is a stricter requirement than the :attr:`robot_buffer_path` clearance used to build the graph.
        Shape is [num_points]."""
        if getattr(self, "_spawn_valid_mask", None) is None or self._spawn_valid_mask.shape[0] != self.points.shape[0]:
            self._compute_spawn_valid_mask()
        return self._spawn_valid_mask

    @property
    def spawn_valid_fallback(self) -> bool:
        """Whether :attr:`spawn_valid_mask` marks every graph point because none offers the spawn clearance, i.e.
        the spawn candidates fell back to the graph clearance :attr:`robot_buffer_path`."""
        _ = self.spawn_valid_mask  # computes the mask, and with it this flag, if needed
        return getattr(self, "_spawn_valid_fallback", False)

    @property
    def mesh_dimensions(self) -> tuple[float, float, float, float]:
        """Get mesh dimensions [x_max, y_max, x_min, y_min]"""
        if not hasattr(self, "_mesh_dimensions") or self._mesh_dimensions is None:
            self._setup_raycaster()
        return self._mesh_dimensions

    """
    Operations
    """

    def analyse(self, construct_graph: bool = True):
        omni.log.info("Starting terrain analysis...")
        # get raycaster and mesh dimensions
        if not hasattr(self, "_mesh_dimensions") or self._mesh_dimensions is None:
            self._setup_raycaster()
        # build height grid of the environment
        with Timer("[TerrainAnalysis] Height Map Construction"):
            self.construct_height_map()
        # get the points and sample the graph
        with Timer("[TerrainAnalysis] Sampling Points"):
            self._sample_points()
        if construct_graph:
            with Timer("[TerrainAnalysis] Graph Construction"):
                self._construct_graph()

    def get_height(self, positions: torch.Tensor) -> torch.Tensor:
        """Given position coordinates will return their respective height in the height map

        Args:
            positions: Coordinates of positions (Shape: [N, 2])

        Returns:
            The height of the positions (Shape: [N])
        """
        # get the indexes of the positions
        pos_idx = (
            (positions.cpu() - torch.tensor([self.mesh_dimensions[2], self.mesh_dimensions[3]]))
            / self.cfg.grid_resolution
        ).int()
        # clamp the indexes to the grid
        pos_idx[:, 0] = torch.clamp(pos_idx[:, 0], 0, self.height_grid.shape[0] - 1)
        pos_idx[:, 1] = torch.clamp(pos_idx[:, 1], 0, self.height_grid.shape[1] - 1)
        # get the height of the positions
        return self.height_grid[pos_idx[:, 0], pos_idx[:, 1]]

    def graph_kdtree(self, regenerate: bool = False) -> tuple[np.ndarray, np.ndarray, KDTree]:
        """Node ids, node positions and a KDTree over the current graph, cached.

        The cache is keyed to the graph instance and its node/edge counts: :meth:`analyse`
        always builds a brand-new graph object, and every in-place mutation
        (:meth:`_construct_graph`, :meth:`_connect_graph_components`) happens inside
        :meth:`analyse` before the graph is exposed. The cache therefore auto-invalidates on
        every rebuild, including ``reset_graph()`` + re-``analyse()`` cycles (e.g. the
        FixGoalCommand path-length setup or SensorDataSampling). Pass ``regenerate=True`` only
        if external code mutates the graph in place — no such call site exists today.

        Args:
            regenerate: Force a rebuild of the cached KDTree.

        Returns:
            Node ids (n,), node positions (n, 3) and the KDTree over the node positions, all
            aligned so that KDTree/positional index ``i`` corresponds to ``node_ids[i]``.
        """
        assert (
            getattr(self, "graph", None) is not None
        ), "Graph has not been constructed yet. Please run analyse() first."

        fingerprint = (self.graph.number_of_nodes(), self.graph.number_of_edges())
        cache = getattr(self, "_graph_kdtree_cache", None)
        # the cache keeps a reference (not an id) to its source graph, so the identity check
        # cannot be fooled by id reuse after garbage collection
        if regenerate or cache is None or cache[0] is not self.graph or cache[1] != fingerprint:
            node_positions = np.array([data["pos"] for _, data in self.graph.nodes(data=True)])
            node_ids = np.array(list(self.graph.nodes))
            self._graph_kdtree_cache = (self.graph, fingerprint, node_ids, node_positions, KDTree(node_positions))
        return self._graph_kdtree_cache[2], self._graph_kdtree_cache[3], self._graph_kdtree_cache[4]

    def shortest_path_lengths(
        self, start_positions: torch.Tensor, goal_positions: torch.Tensor, regenerate_kdtree: bool = False
    ):
        """
        Calculate the shortest path lengths for given start and goal positions in a graph
        using a KDTree for efficient nearest neighbor search.

        Args:
            start_positions: A tensor of start positions, shape (n, 2) or (n, 3).
            goal_positions: A tensor of goal positions, shape (n, 2) or (n, 3).
            regenerate_kdtree: Force a rebuild of the cached node KDTree (see
                :meth:`graph_kdtree`; only needed after in-place graph mutation).

        Returns:
            A tensor of shortest path lengths for each start-goal pair. If no path exists for a pair, the length is set to -1.
        """
        # Cached node IDs and KDTree of the current graph
        node_ids, _, kdtree = self.graph_kdtree(regenerate=regenerate_kdtree)

        # Convert start and goal positions to NumPy arrays
        start_positions_np = start_positions.cpu().numpy()
        goal_positions_np = goal_positions.cpu().numpy()

        # Find the nearest graph nodes for all start and goal positions
        _, start_node_indices = kdtree.query(start_positions_np)
        _, goal_node_indices = kdtree.query(goal_positions_np)

        # Map nearest node indices back to graph node IDs
        start_nodes = node_ids[start_node_indices]
        goal_nodes = node_ids[goal_node_indices]

        # Calculate shortest path lengths
        lengths = []
        for start_node, goal_node in zip(start_nodes, goal_nodes):
            try:
                # Compute shortest path length
                length = nx.shortest_path_length(self.graph, source=start_node, target=goal_node, weight="distance")
                lengths.append(length)
            except nx.NetworkXNoPath:
                # If no path exists between start and goal
                lengths.append(-1)

        # Convert results to a PyTorch tensor
        return torch.tensor(lengths, dtype=torch.float32).to(start_positions.device)

    def compute_intermediate_points(self, start_idx: int, goal_idx: int, return_ids: bool = False) -> torch.Tensor:
        """Compute the intermediate node ids between start and goal.

        Args:
            start_idx: The index of the start node.
            goal_idx: The index of the goal node.
            return_ids: Whether to return the intermediate node ids or the intermediate points.

        Returns:
            The intermediate node ids between start and goal.
        """
        # get the intermediate points between start and goal
        intermediate_ids = nx.astar_path(self.graph, source=start_idx, target=goal_idx, weight="distance")
        if return_ids:
            return intermediate_ids
        else:
            return self.points[intermediate_ids]

    def compute_point_terrain_idxs(self, points: torch.Tensor) -> torch.Tensor | None:
        """Compute the terrain idx for each point. First idx is the row, second idx is the column."""
        if self.terrain_origins is None:
            return None

        # Store the terrain origin closest to each point
        dists = torch.cdist(points, self.terrain_origins.reshape(-1, 3))
        point_terrain_idxs = torch.argmin(dists, dim=1)

        return torch.concatenate(
            [
                (point_terrain_idxs // self.terrain_origins.shape[1]).unsqueeze(1),
                (point_terrain_idxs % self.terrain_origins.shape[1]).unsqueeze(1),
            ],
            dim=-1,
        )

    def reset_graph(self):
        """Reset the graph and the samples"""
        self.graph = None
        self.samples = None
        self._height_grid = None
        self._spawn_valid_mask = None
        # the KDTree cache holds a reference to the graph it was built from. It would invalidate
        # itself on the identity check in :meth:`graph_kdtree`, but drop it here as well so nothing
        # can read a stale tree in the window between the reset and the next :meth:`analyse`.
        self._graph_kdtree_cache = None
        # ``_construct_graph`` and ``_connect_graph_components`` *append* to this list (they each
        # strip isolated nodes and both contribute within one analysis), so it has to start empty
        # for every run. Without this, a second ``analyse()`` keeps the previous run's ids -- which
        # index a points tensor that no longer exists -- and the next
        # ``pruning_tensor[isolated_points_ids] = False`` goes out of bounds (device-side assert).
        self.isolated_points_ids = []

    def set_robot_buffer_path(self, robot_buffer_path: float) -> None:
        """Change the graph clearance and rebuild the traversability graph.

        :attr:`TerrainAnalysisCfg.robot_buffer_path` is consumed during graph *construction* -- it
        decides which sampled points become nodes and, through the free-space pruning, which edges
        survive. Changing it therefore cannot be done by re-sampling paths; the whole analysis has
        to run again. Everything derived from the old graph (samples, height grid, spawn mask,
        KDTree cache) is dropped by :meth:`reset_graph` first.

        Cost is one :meth:`analyse` -- about 8 s at 10k sample points and 30 s at 20k -- so this is
        meant to be called at a curriculum-sized interval (every few hundred iterations), never per
        step. The caller is responsible for re-sampling the start-goal pairs afterwards, since the
        node indices the old paths referred to no longer exist.

        Args:
            robot_buffer_path: New clearance for the graph nodes. Must be <=
                :attr:`TerrainAnalysisCfg.robot_buffer_spawn`, since spawn points are a subset of
                the graph points.
        """
        if robot_buffer_path > self.cfg.robot_buffer_spawn:
            raise ValueError(
                f"'robot_buffer_path' ({robot_buffer_path}) must be <= 'robot_buffer_spawn'"
                f" ({self.cfg.robot_buffer_spawn}) as spawn points are a subset of the graph points."
            )
        print(
            "[TerrainAnalysis] Rebuilding the graph with robot_buffer_path"
            f" {self.robot_buffer_path} -> {robot_buffer_path} (spawn clearance"
            f" {self.cfg.robot_buffer_spawn})."
        )
        self.cfg.robot_buffer_path = robot_buffer_path
        self.reset_graph()
        self.analyse()

    """
    Helper functions
    """

    def _sample_points(self):
        # init sampler as qmc
        sampler = qmc.Halton(d=2, scramble=False)
        sampled_nb_points = 0
        sampled_points = []
        sampled_point_terrain_idxs = []

        omni.log.info(f"Sampling {self.cfg.sample_points} points...")
        if self.cfg.balanced_point_sampling and self.terrain_origins is not None:
            # terrain size
            terrain_size = self.scene.terrain.cfg.terrain_generator.size
            # sample equal number of points per terrain
            samples_per_terrain = math.ceil(self.cfg.sample_points / self.terrain_origins.reshape(-1, 3).shape[0])
            for terrain_origin in self.terrain_origins.reshape(-1, 3):
                terrain_sampled_points = []
                terrain_sampled_point_terrain_idxs = []
                terrain_nb_points = 0
                # get raw samples origins
                while terrain_nb_points < samples_per_terrain:
                    points = sampler.random(samples_per_terrain * 2)  # we sample more points due to intensive filtering
                    points = qmc.scale(
                        points,
                        [
                            terrain_origin[0].item() - terrain_size[0] / 2,
                            terrain_origin[1].item() - terrain_size[1] / 2,
                        ],
                        [
                            terrain_origin[0].item() + terrain_size[0] / 2,
                            terrain_origin[1].item() + terrain_size[1] / 2,
                        ],
                    )
                    heights = np.ones((samples_per_terrain * 2, 1)) * self.cfg.wall_height
                    ray_origins = torch.from_numpy(np.hstack((points, heights))).type(torch.float32).to(self.device)

                    if self.cfg.prune_close_points_threshold is not None:
                        ray_origins = ray_origins[self._prune_close_points(ray_origins, viz=False)]

                    # filter points
                    ray_origins = self._point_filter(ray_origins)

                    terrain_sampled_points.append(torch.clone(ray_origins))
                    terrain_nb_points += ray_origins.shape[0]

                    # Store the terrain origin closest to each point
                    terrain_sampled_point_terrain_idxs.append(self.compute_point_terrain_idxs(ray_origins))

                # concatenate the sampled points and point terrain idxs
                sampled_points.append(torch.vstack(terrain_sampled_points)[:samples_per_terrain])
                sampled_point_terrain_idxs.append(
                    torch.vstack(terrain_sampled_point_terrain_idxs)[:samples_per_terrain]
                )
                sampled_nb_points += samples_per_terrain

        else:
            while sampled_nb_points < self.cfg.sample_points:
                # get raw samples origins
                points = sampler.random(self.cfg.sample_points * 2)  # we sample more points due to intensive filtering
                points = qmc.scale(
                    points,
                    [self._mesh_dimensions[2], self._mesh_dimensions[3]],
                    [self._mesh_dimensions[0], self._mesh_dimensions[1]],
                )
                heights = np.ones((self.cfg.sample_points * 2, 1)) * self.cfg.wall_height

                ray_origins = torch.from_numpy(np.hstack((points, heights))).type(torch.float32).to(self.device)

                if self.cfg.prune_close_points_threshold is not None:
                    ray_origins = ray_origins[self._prune_close_points(ray_origins, viz=False)]

                # filter points
                ray_origins = self._point_filter(ray_origins)

                sampled_points.append(torch.clone(ray_origins))
                sampled_nb_points += ray_origins.shape[0]

                if self.terrain_origins is None:
                    continue
                # Store the terrain origin closest to each point
                sampled_point_terrain_idxs.append(self.compute_point_terrain_idxs(ray_origins))

        self.points = torch.vstack(sampled_points)
        if self.terrain_origins is not None:
            self.point_terrain_idxs = torch.vstack(sampled_point_terrain_idxs)

        # remove close points
        if self.cfg.prune_close_points_threshold is not None:
            keep_filter = self._prune_close_points(self.points, viz=True)
            self.points = self.points[keep_filter]
            if self.terrain_origins is not None:
                self.point_terrain_idxs = self.point_terrain_idxs[keep_filter]

        # reduce to max number of sample points
        self.points = self.points[: self.cfg.sample_points]
        if self.terrain_origins is not None:
            self.point_terrain_idxs = self.point_terrain_idxs[: self.cfg.sample_points]

        # debug visualization
        if self.cfg.viz_points:
            omni.log.info(f"Visualizing points. Will do {self.cfg.viz_duration} render steps...")

            # in headless mode, we cannot visualize the graph and omni.debug.draw is not available
            try:
                from isaacsim.util.debug_draw import _debug_draw as omni_debug_draw

                draw_interface = omni_debug_draw.acquire_debug_draw_interface()
                draw_interface.draw_points(
                    self.points.tolist(),
                    [(0.0, 1.0, 0.0, 1)] * self.points.shape[0],
                    [10] * self.points.shape[0],
                )
                sim = SimulationContext.instance()
                for _ in range(self.cfg.viz_duration):
                    sim.render()

                # clear the drawn points and lines
                draw_interface.clear_points()
                draw_interface.clear_lines()

                omni.log.info("Finished visualizing points.")

            except ImportError:
                omni.log.info("Points Visualization is not available in headless mode.")

    def _construct_graph(self):
        # get filtered edges from sampled points
        (
            idx_edge_start,
            idx_edge_end,
            distance,
            idx_edge_start_filtered_coll,
            idx_edge_end_filtered_coll,
            idx_edge_start_filtered,
            idx_edge_end_filtered,
            idx_edge_start_filtered_sem,
            idx_edge_end_filtered_sem,
        ) = self._edge_filter(self.points)

        # init graph
        omni.log.info(f"Constructing graph with {idx_edge_start.shape[0]} edges")
        self.graph = nx.Graph()
        # add nodes with position and terrain_idx attributes
        self.graph.add_nodes_from(list(range(self.points.shape[0])))
        if self.terrain_origins is not None:
            pos_attr = {
                i: {"pos": self.points[i].cpu().numpy(), "terrain_idx": self.point_terrain_idxs[i].cpu().numpy()}
                for i in range(self.points.shape[0])
            }
            nx.set_node_attributes(self.graph, pos_attr)
        else:
            pos_attr = {i: {"pos": self.points[i].cpu().numpy()} for i in range(self.points.shape[0])}
            nx.set_node_attributes(self.graph, pos_attr)
        # add edges with distance attributes
        # NOTE: as the shortest path searching algorithm only stores integers
        self.graph.add_edges_from(list(map(tuple, np.stack((idx_edge_start, idx_edge_end), axis=1))))
        distance_attr = {
            (i, j): {"distance": distance[idx]} for idx, (i, j) in enumerate(zip(idx_edge_start, idx_edge_end))
        }
        nx.set_edge_attributes(self.graph, distance_attr)

        # remove nodes with no edges
        # NOTE: while the nodes are removed, the node ids and the self.point id are still the same, thus we don't prune
        #   the self.points tensor
        if hasattr(self, "isolated_points_ids"):
            self.isolated_points_ids += list(nx.isolates(self.graph))
        else:
            self.isolated_points_ids = list(nx.isolates(self.graph))
        self.graph.remove_nodes_from(self.isolated_points_ids)
        omni.log.info(f"Removed {len(self.isolated_points_ids)} isolated nodes")

        # add additional nodes to the graph
        if self.cfg.connect_graph_components:
            (
                idx_edge_start_all_components,
                idx_edge_end_all_components,
                idx_edge_start_filtered_coll_components,
                idx_edge_end_filtered_coll_components,
                idx_edge_start_filtered_components,
                idx_edge_end_filtered_components,
                idx_edge_start_filtered_sem_components,
                idx_edge_end_filtered_sem_components,
            ) = self._connect_graph_components()
            idx_edge_start = np.concatenate([idx_edge_start, idx_edge_start_all_components])
            idx_edge_end = np.concatenate([idx_edge_end, idx_edge_end_all_components])
            idx_edge_start_filtered_coll = np.concatenate(
                [idx_edge_start_filtered_coll, idx_edge_start_filtered_coll_components]
            )
            idx_edge_end_filtered_coll = np.concatenate(
                [idx_edge_end_filtered_coll, idx_edge_end_filtered_coll_components]
            )
            if idx_edge_start_filtered_components is not None and idx_edge_end_filtered_components is not None:
                idx_edge_start_filtered = np.concatenate([idx_edge_start_filtered, idx_edge_start_filtered_components])
                idx_edge_end_filtered = np.concatenate([idx_edge_end_filtered, idx_edge_end_filtered_components])
            if idx_edge_start_filtered_sem_components is not None and idx_edge_end_filtered_sem_components is not None:
                idx_edge_start_filtered_sem = np.concatenate(
                    [idx_edge_start_filtered_sem, idx_edge_start_filtered_sem_components]
                )
                idx_edge_end_filtered_sem = np.concatenate(
                    [idx_edge_end_filtered_sem, idx_edge_end_filtered_sem_components]
                )

        # get all shortest paths
        start = time.time()
        odom_goal_distances = dict(
            nx.all_pairs_dijkstra_path_length(self.graph, cutoff=self.cfg.max_path_length, weight="distance")
        )
        print(f"[TerrainAnalysis] Time taken to get all shortest paths: {time.time() - start} seconds")

        # summarize to samples
        # samples are in the format (node, connected neighbor, distance)
        samples = []
        terrain_idxs = []  # To store terrain indices
        neigh_terrain_idxs = []  # To store terrain indices of neighbors

        for key, value in odom_goal_distances.items():
            curr_samples = torch.zeros((len(value), 3))

            # Set node ID (key) in the first column, broadcast to match the number of neighbours.
            curr_samples[:, 0] = key

            # Set connected neighbours points (value.keys()) in the second column
            curr_samples[:, 1] = torch.tensor(list(value.keys()))

            # Set distances (value.values()) in the third column
            curr_samples[:, 2] = torch.tensor(list(value.values()))

            if self.cfg.keep_paths_in_subterrain and self.terrain_origins is not None:
                # Filter paths to only those that end in the same subterrain as they start.
                filter = (
                    self.point_terrain_idxs[curr_samples[:, 1].int()]
                    == self.point_terrain_idxs[curr_samples[:, 0].int()]
                )
                filter = filter.to(curr_samples.device)
                curr_samples = curr_samples[filter]

            # Append current samples
            samples.append(curr_samples)

            if self.terrain_origins is None:
                continue
            # Save the terrain idx of the start of the path
            terrain_idx = torch.tensor(self.graph.nodes[key]["terrain_idx"])
            terrain_idxs.append(terrain_idx[None, :].repeat(curr_samples.shape[0], 1))

            neigh_terrain_idx = torch.tensor(
                np.stack([self.graph.nodes[curr_neigh]["terrain_idx"] for curr_neigh in value.keys()])
            )
            neigh_terrain_idxs.append(neigh_terrain_idx)

        self.samples = torch.vstack(samples).to(self.device)

        if self.terrain_origins is not None:
            self.sample_terrain_origins = torch.vstack(terrain_idxs).to(self.device)
            self.sample_terrain_targets = torch.vstack(neigh_terrain_idxs).to(self.device)
            # Choose a random color for each self.terrain_origin
            colors = torch.rand((self.terrain_origins.reshape(-1, 3).shape[0], 3), device=self.device)
            # Make a list of colors for each sample
            terrain_idx = self.point_terrain_idxs[:, 0] * self.terrain_origins.shape[1] + self.point_terrain_idxs[:, 1]
            sample_terrain_colors = colors[terrain_idx].tolist()
            sample_terrain_colors = [tuple([colors[0], colors[1], colors[2], 1]) for colors in sample_terrain_colors]
        else:
            sample_terrain_colors = [(1.0, 0.5, 0, 1)] * self.points.shape[0]

        # debug visualization
        if self.cfg.viz_graph:
            omni.log.info(f"Visualizing graph. Will do {self.cfg.viz_duration} render steps...")

            # in headless mode, we cannot visualize the graph and omni.debug.draw is not available
            try:
                from isaacsim.util.debug_draw import _debug_draw as omni_debug_draw

                draw_interface = omni_debug_draw.acquire_debug_draw_interface()
                draw_interface.draw_points(
                    self.points.tolist(),
                    sample_terrain_colors,
                    [10] * self.points.shape[0],
                )
                for start_idx, goal_idx in zip(idx_edge_start, idx_edge_end):
                    draw_interface.draw_lines(
                        [self.points[start_idx].tolist()],
                        [self.points[goal_idx].tolist()],
                        [(0, 1, 0, 1)],
                        [1],
                    )
                for start_idx, goal_idx in zip(idx_edge_start_filtered_coll, idx_edge_end_filtered_coll):
                    draw_interface.draw_lines(
                        [self.points[start_idx].tolist()],
                        [self.points[goal_idx].tolist()],
                        [(1, 0, 0.28, 1)],
                        [1],
                    )
                if self.cfg.height_diff_threshold is not None:
                    for start_idx, goal_idx in zip(idx_edge_start_filtered, idx_edge_end_filtered):
                        draw_interface.draw_lines(
                            [self.points[start_idx].tolist()],
                            [self.points[goal_idx].tolist()],
                            [(1, 0, 0, 1)],
                            [1],
                        )
                if self.semantic_costs is not None and self.cfg.semantic_edge_filter:
                    for start_idx, goal_idx in zip(idx_edge_start_filtered_sem, idx_edge_end_filtered_sem):
                        draw_interface.draw_lines(
                            [self.points[start_idx].tolist()],
                            [self.points[goal_idx].tolist()],
                            [(1, 0.28, 0, 1)],
                            [1],
                        )

                sim = SimulationContext.instance()
                for _ in range(self.cfg.viz_duration):
                    sim.render()

                # clear the drawn points and lines
                draw_interface.clear_points()
                draw_interface.clear_lines()

                omni.log.info("Finished visualizing graph.")

            except ImportError:
                omni.log.info("Graph Visualization is not available in headless mode.")

    def _connect_graph_components(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        # identify the connected components
        connected_components = list(nx.connected_components(self.graph))
        omni.log.info(f"Found {len(connected_components)} connected components")

        # identify the edge nodes of the connected components
        vertices = []
        vertices_ids = []
        vertices_per_component = []
        valid_component_idx = 0
        for connected_component in connected_components:
            pts = self.points[list(connected_component)].detach().cpu().numpy()
            if pts.shape[0] < 4:
                continue
            if np.allclose(pts[:, 2], pts[0, 2], atol=0.01):
                # convex hull is not defined for a flat plane
                continue
            curr_vertices = ConvexHull(pts).vertices
            vertices.append(pts[curr_vertices])
            vertices_ids.append(np.array(list(connected_component))[curr_vertices])
            # increase valid component idx counter
            valid_component_idx += 1
            vertices_per_component.append(curr_vertices.shape[0])

        vertices = torch.tensor(np.vstack(vertices), device=self.device)
        vertices_ids = np.hstack(vertices_ids)

        # compute distance between vertices
        distances = torch.cdist(vertices, vertices)
        # get distances smaller than threshold
        distances_threshold = 5
        distances_thresholded = distances < distances_threshold
        # construct bool tensor which vertices belongs to the same component to filter connections
        same_component = torch.ones((vertices.shape[0], vertices.shape[0]), device=self.device, dtype=torch.bool)
        vertices_idx = torch.arange(vertices.shape[0], device=self.device)
        splits = torch.split(vertices_idx, vertices_per_component)
        splits_ids = []
        for split in splits:
            splits_ids.append(torch.cartesian_prod(split, split))
        splits_ids = torch.cat(splits_ids, dim=0)
        same_component[splits_ids[:, 0], splits_ids[:, 1]] = False
        # filter out connections that are within the same component
        distances_thresholded = distances_thresholded & same_component
        # because of the symmetric nature, set lower triangle to False\
        distances_thresholded = distances_thresholded & torch.triu(
            torch.ones((vertices.shape[0], vertices.shape[0]), device=self.device, dtype=torch.bool)
        )

        # get the vertice locations and sample new points in the space between the vertices
        start_idx, end_idx = torch.where(distances_thresholded)

        # if there are no cross-component connections within the distance threshold (e.g.
        # the graph is already a single connected component, as can happen on large open
        # terrains), there is nothing to bridge. Return empty edge sets early to avoid
        # querying an empty KD-tree in `_edge_filter` (which raises on a zero-size array).
        if start_idx.numel() == 0:
            omni.log.info("No disconnected graph components within the distance threshold to connect.")
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.copy(), empty.copy(), empty.copy(), None, None, None, None

        # sample new points in the space between the vertices
        vertices_direction = vertices[end_idx] - vertices[start_idx]
        vertices_direction_perpendicular = torch.linalg.cross(
            vertices_direction, torch.tensor([[0.0, 0.0, 1.0]], device=self.device)
        )

        alpha = torch.rand(self.cfg.num_samples_between_components, 1, 1, device=self.device)  # 0–1 along the line
        beta = (
            torch.rand(self.cfg.num_samples_between_components, 1, 1, device=self.device) - 0.5
        ) * 2  # ±1 perpendicular radius

        points = (
            vertices[start_idx].unsqueeze(0)
            + alpha * vertices_direction.unsqueeze(0)
            + beta * vertices_direction_perpendicular.unsqueeze(0)
        )
        points = points.reshape(-1, 3)

        # elevate points based on the height map
        points[:, 2] = self.get_height(points[:, :2])

        # filter points
        points = self._point_filter(points)

        # make sure all points are within the size of the environment
        # [x_max, y_max, x_min, y_min]
        decision_vector = torch.all(
            torch.cat(
                [
                    (points[:, 0] < self._mesh_dimensions[0]).unsqueeze(1),
                    (points[:, 1] < self._mesh_dimensions[1]).unsqueeze(1),
                    (points[:, 0] > self._mesh_dimensions[2]).unsqueeze(1),
                    (points[:, 1] > self._mesh_dimensions[3]).unsqueeze(1),
                ],
                dim=1,
            ),
            dim=1,
        )
        points = points[decision_vector]

        # get filtered edges between new points and original points
        unique_vertices_idx = torch.unique(torch.cat([start_idx, end_idx]))
        all_points = torch.vstack([vertices[unique_vertices_idx], points])
        all_points_ids = np.hstack([
            vertices_ids[unique_vertices_idx.cpu().numpy()],
            np.arange(self.points.shape[0], self.points.shape[0] + points.shape[0]),
        ])
        (
            idx_edge_start_all,
            idx_edge_end_all,
            distance_all,
            idx_edge_start_filtered_coll,
            idx_edge_end_filtered_coll,
            idx_edge_start_filtered,
            idx_edge_end_filtered,
            idx_edge_start_filtered_sem,
            idx_edge_end_filtered_sem,
        ) = self._edge_filter(all_points)

        idx_edge_start_filtered_coll = all_points_ids[idx_edge_start_filtered_coll]
        idx_edge_end_filtered_coll = all_points_ids[idx_edge_end_filtered_coll]
        if idx_edge_start_filtered is not None and idx_edge_end_filtered is not None:
            idx_edge_start_filtered = all_points_ids[idx_edge_start_filtered]
            idx_edge_end_filtered = all_points_ids[idx_edge_end_filtered]
        if idx_edge_start_filtered_sem is not None and idx_edge_end_filtered_sem is not None:
            idx_edge_start_filtered_sem = all_points_ids[idx_edge_start_filtered_sem]
            idx_edge_end_filtered_sem = all_points_ids[idx_edge_end_filtered_sem]

        # get terrain idxs of the new points
        if self.terrain_origins is not None:
            dists = torch.cdist(points, self.terrain_origins.reshape(-1, 3))
            point_terrain_idxs = torch.argmin(dists, dim=1)
            point_terrain_idxs = torch.concatenate(
                [
                    (point_terrain_idxs // self.terrain_origins.shape[1]).unsqueeze(1),
                    (point_terrain_idxs % self.terrain_origins.shape[1]).unsqueeze(1),
                ],
                dim=-1,
            )

        # add additional nodes to the graph
        self.graph.add_nodes_from(list(range(self.points.shape[0], self.points.shape[0] + points.shape[0])))
        pos_attr = {
            i: {"pos": points[i - self.points.shape[0]].cpu().numpy()}
            for i in range(self.points.shape[0], self.points.shape[0] + points.shape[0])
        }
        nx.set_node_attributes(self.graph, pos_attr)
        if self.terrain_origins is not None:
            terrain_attr = {
                i: {"terrain_idx": point_terrain_idxs[i - self.points.shape[0]].cpu().numpy()}
                for i in range(self.points.shape[0], self.points.shape[0] + points.shape[0])
            }
            nx.set_node_attributes(self.graph, terrain_attr)
        # add edges with distance attributes
        self.graph.add_edges_from(
            list(map(tuple, np.stack((all_points_ids[idx_edge_start_all], all_points_ids[idx_edge_end_all]), axis=1)))
        )
        distance_attr = {
            (all_points_ids[i], all_points_ids[j]): {"distance": distance_all[idx]}
            for idx, (i, j) in enumerate(zip(idx_edge_start_all, idx_edge_end_all))
        }
        nx.set_edge_attributes(self.graph, distance_attr)

        # remove isolated nodes from the graph
        if hasattr(self, "isolated_points_ids"):
            self.isolated_points_ids += list(nx.isolates(self.graph))
        else:
            self.isolated_points_ids = list(nx.isolates(self.graph))
        self.graph.remove_nodes_from(self.isolated_points_ids)

        # update points and point_terrain_idxs
        self.points = torch.vstack([self.points, points])
        if self.terrain_origins is not None:
            self.point_terrain_idxs = torch.vstack([self.point_terrain_idxs, point_terrain_idxs])

        return (
            all_points_ids[idx_edge_start_all],
            all_points_ids[idx_edge_end_all],
            idx_edge_start_filtered_coll,
            idx_edge_end_filtered_coll,
            idx_edge_start_filtered,
            idx_edge_end_filtered,
            idx_edge_start_filtered_sem,
            idx_edge_end_filtered_sem,
        )

    def split_samples_by_terrain(
        self,
        num_samples_per_terrain: int,
        min_path_length: float | None = None,
        max_path_length: float | None = None,
        filter_target_within_terrain: bool = True,
        terrain_level_sampling: bool = False,
        level_axes: Literal["row", "col"] = "row",
        return_intermediate_points: bool = False,
        max_number_of_intermediate_points: int = 15,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Split the samples by subterrain.

        Args:
            num_samples_per_terrain: Number of samples to sample per terrain.
            min_path_length: Minimum sample length. Default is None.
            max_path_length: Maximum sample length. Default is None.
            seed: Random seed. Default is 1.
            filter_target_within_terrain: If True, the target point will be within the same terrain as the start point. Default is True.
            terrain_level_sampling: If True, num_samples_per_terrain will be sampled for each terrain level instead of num_paths paths for the entire terrain. Default is False.
            level_axes: The axis along which the terrain levels are sampled, can be "row" or "col". Default is "row".
            return_intermediate_points: Whether to return the intermediate points. Default is False.
            max_number_of_intermediate_points: Maximum number of intermediate points to return. Default is 15.

        Returns:
            A tensor of shape [row, col, num_samples_per_terrain, 7] containing the sampled samples.
            A tensor of shape [row, col, num_samples_per_terrain, max_number_of_intermediate_points, 3] containing the intermediate points.

        """

        # get index of samples within length
        if min_path_length is not None and max_path_length is not None:
            within_length = (self.samples[:, 2] > min_path_length) & (self.samples[:, 2] <= max_path_length)
        elif min_path_length is not None:
            within_length = self.samples[:, 2] > min_path_length
        elif max_path_length is not None:
            within_length = self.samples[:, 2] <= max_path_length
        else:
            within_length = torch.ones(self.samples.shape[0], device=self.device, dtype=torch.bool)

        # only keep the samples whose start point offers enough free space to spawn the robot. Applied before the
        # per-terrain split so that each subterrain still contributes the same number of paths.
        num_within_length = int(within_length.sum().item())
        within_length &= self.spawn_valid_mask[self.samples[:, 0].long()]

        # report how strongly the spawn clearance restricts the start points and -- since the filter only applies to
        # the start of a path -- which share of the goals sits in space too tight for the robot to turn in
        goal_nodes = self.samples[within_length][:, 1].long()
        print(
            f"[TerrainAnalysis] Spawn clearance filter: {num_within_length} ->"
            f" {int(within_length.sum().item())} path samples,"
            f" {self.samples[within_length][:, 0].unique().numel()} unique start nodes and"
            f" {goal_nodes.unique().numel()} unique goal nodes (of {self.points.shape[0]} graph points)."
            f" {100.0 * (~self.spawn_valid_mask[goal_nodes]).float().mean().item():.1f}% of the goals only satisfy"
            f" the graph clearance of {self.robot_buffer_path}m, not the spawn clearance of"
            f" {self.cfg.robot_buffer_spawn}m."
        )

        # apply the within_length filter
        filtered_samples = self.samples[within_length]
        # returns a tensor [row_idx, col_idx]
        filtered_samples_subterrains_origins = self.sample_terrain_origins[within_length]

        # filter if start and end point within the same terrain
        if filter_target_within_terrain:
            filtered_samples_subterrains_targets = self.sample_terrain_targets[within_length]

            # filter target points within the same terrain as the start points
            same_terrain = torch.all(
                filtered_samples_subterrains_origins == filtered_samples_subterrains_targets, dim=-1
            )
            filtered_samples = filtered_samples[same_terrain]
            filtered_samples_subterrains_origins = filtered_samples_subterrains_origins[same_terrain]

        # randomly permute the filtered samples
        rand_idx = torch.randperm(filtered_samples.shape[0], device=self.device)

        # select the samples
        randomized_samples = filtered_samples[rand_idx]
        randomized_samples_subterrains_origins = filtered_samples_subterrains_origins[rand_idx]

        # filter edge cases
        assert (
            randomized_samples.shape[0] > 0
        ), f"[ERROR] No samples found with length [{min_path_length},{max_path_length}]"
        if randomized_samples.shape[0] < num_samples_per_terrain:
            omni.log.warn(
                f"Only {randomized_samples.shape[0]} samples found with length"
                f" [{min_path_length},{max_path_length}] instead of {num_samples_per_terrain}"
            )

        # Make a samples by terrain tensor for easy indexing in goal_command. We need the equivalent number of samples
        # per terrain, so we take the min number of samples in the terrains and trim each terrain's samples to that number.
        num_rows, num_cols = self.scene.terrain.terrain_origins.shape[:2]
        if level_axes == "row":
            level_dim = 0
            num_levels = num_rows
            mayor_num_levels = num_cols  # used to calc the correct idx
            major_level_axes = "col"
        elif level_axes == "col":
            level_dim = 1
            num_levels = num_cols
            mayor_num_levels = num_rows  # used to calc the correct idx
            major_level_axes = "row"
        else:
            raise ValueError(f"Invalid level_axes: {level_axes}")

        # intermediate points by terrain variables
        intermediate_points_by_terrain = None
        total_elapsed_time = 0

        if terrain_level_sampling:
            terrain_levels, samples_per_terrain_level = torch.unique(
                randomized_samples_subterrains_origins[:, level_dim], return_counts=True
            )
            assert len(terrain_levels) == num_levels, "Not all terrain levels have samples."
            if samples_per_terrain_level.min().item() < num_samples_per_terrain:
                omni.log.warn(
                    f"Only {samples_per_terrain_level.min().item()} samples found for terrain level"
                    f" {terrain_levels[samples_per_terrain_level.argmin().item()].item()} instead of"
                    f" {num_samples_per_terrain}"
                )
                samples_per_terrain_level = samples_per_terrain_level.min().item()
            else:
                samples_per_terrain_level = num_samples_per_terrain

            samples_by_terrain = torch.zeros(num_levels, samples_per_terrain_level, 7)
            if return_intermediate_points:
                intermediate_points_by_terrain = torch.zeros(
                    num_levels, samples_per_terrain_level, max_number_of_intermediate_points, 3
                )

            for curr_level in range(num_levels):
                mask = randomized_samples_subterrains_origins[:, level_dim] == curr_level
                clipped = randomized_samples[mask][:samples_per_terrain_level]
                samples_by_terrain[curr_level, :, :3] = self.points[clipped[:, 0].type(torch.int64)]
                samples_by_terrain[curr_level, :, 3:6] = self.points[clipped[:, 1].type(torch.int64)]
                samples_by_terrain[curr_level, :, 6] = clipped[:, 2]

                if intermediate_points_by_terrain is not None:
                    start_time = time.perf_counter()
                    for curr_sample_idx in range(clipped.shape[0]):
                        curr_intermediate_points = self.compute_intermediate_points(
                            int(clipped[curr_sample_idx, 0]), int(clipped[curr_sample_idx, 1]), return_ids=False
                        )
                        curr_num_intermediate_points = len(curr_intermediate_points)
                        if curr_num_intermediate_points > max_number_of_intermediate_points:
                            # randomly select max_number_of_intermediate_points intermediate points
                            curr_intermediate_points_idx = torch.randperm(curr_intermediate_points.shape[0])[
                                :max_number_of_intermediate_points
                            ]
                            curr_intermediate_points_idx = curr_intermediate_points_idx.sort()[0]
                            intermediate_points_by_terrain[curr_level, curr_sample_idx] = curr_intermediate_points[
                                curr_intermediate_points_idx
                            ]
                        else:
                            intermediate_points_by_terrain[
                                curr_level, curr_sample_idx, :curr_num_intermediate_points
                            ] = curr_intermediate_points
                            # fill with final point for other points
                            intermediate_points_by_terrain[
                                curr_level, curr_sample_idx, curr_num_intermediate_points:
                            ] = samples_by_terrain[curr_level, curr_sample_idx, 3:6]
                    elapsed = time.perf_counter() - start_time
                    total_elapsed_time += elapsed
        else:
            subterrain_idx_origins = (
                randomized_samples_subterrains_origins[:, level_dim] * mayor_num_levels
                + randomized_samples_subterrains_origins[:, 1 - level_dim]
            )
            env_samples, samples_per_terrain = torch.unique(subterrain_idx_origins, return_counts=True)
            assert len(env_samples) == num_rows * num_cols, (
                "Not all terrains have samples, missing for"
                f" {set(torch.arange(num_rows * num_cols).tolist()) - set(env_samples.tolist())}."
            )
            if samples_per_terrain.min().item() < num_samples_per_terrain / (num_rows * num_cols):
                pos_min_samples = torch.argmin(samples_per_terrain)
                pos_min_samples_level = pos_min_samples // mayor_num_levels
                pos_min_samples_mayor_level = pos_min_samples % mayor_num_levels

                omni.log.warn(
                    f"Only {samples_per_terrain.min().item()} samples found per terrain instead of"
                    f" {num_samples_per_terrain / (num_rows * num_cols)} for terrain "
                    f" {level_axes} {pos_min_samples_level} {major_level_axes} {pos_min_samples_mayor_level}"
                )
                samples_per_terrain = samples_per_terrain.min().item()
            else:
                samples_per_terrain = max(math.floor(num_samples_per_terrain / (num_rows * num_cols)), 1)

            # Make the return tensor, of shape [num_terrain_levels, num_terrain_types, num_samples_per_terrain, 7]
            samples_by_terrain = torch.zeros(num_levels, mayor_num_levels, samples_per_terrain, 7)
            if return_intermediate_points:
                intermediate_points_by_terrain = torch.zeros(
                    num_levels, mayor_num_levels, samples_per_terrain, max_number_of_intermediate_points, 3
                )

            for curr_num_level, curr_num_mayor_level in itertools.product(range(num_levels), range(mayor_num_levels)):
                mask = subterrain_idx_origins == int(curr_num_level * mayor_num_levels + curr_num_mayor_level)
                clipped = randomized_samples[mask][:samples_per_terrain]
                samples_by_terrain[curr_num_level, curr_num_mayor_level, :, :3] = self.points[
                    clipped[:, 0].type(torch.int64)
                ]
                samples_by_terrain[curr_num_level, curr_num_mayor_level, :, 3:6] = self.points[
                    clipped[:, 1].type(torch.int64)
                ]
                samples_by_terrain[curr_num_level, curr_num_mayor_level, :, 6] = clipped[:, 2]

                if intermediate_points_by_terrain is not None:
                    start_time = time.perf_counter()
                    for curr_sample_idx in range(clipped.shape[0]):
                        curr_intermediate_points = self.compute_intermediate_points(
                            int(clipped[curr_sample_idx, 0]), int(clipped[curr_sample_idx, 1]), return_ids=False
                        )
                        curr_num_intermediate_points = len(curr_intermediate_points)
                        if curr_num_intermediate_points > max_number_of_intermediate_points:
                            # randomly select max_number_of_intermediate_points intermediate points
                            curr_intermediate_points_idx = torch.randperm(curr_intermediate_points.shape[0])[
                                :max_number_of_intermediate_points
                            ]
                            curr_intermediate_points_idx = curr_intermediate_points_idx.sort()[0]
                            intermediate_points_by_terrain[curr_num_level, curr_num_mayor_level, curr_sample_idx] = (
                                curr_intermediate_points[curr_intermediate_points_idx]
                            )
                        else:
                            intermediate_points_by_terrain[
                                curr_num_level, curr_num_mayor_level, curr_sample_idx, :curr_num_intermediate_points
                            ] = curr_intermediate_points
                            # fill with final point for other points
                            intermediate_points_by_terrain[
                                curr_num_level, curr_num_mayor_level, curr_sample_idx, curr_num_intermediate_points:
                            ] = samples_by_terrain[curr_num_level, curr_num_mayor_level, curr_sample_idx, 3:6]
                    elapsed = time.perf_counter() - start_time
                    total_elapsed_time += elapsed

        omni.log.info(f"Time taken to compute intermediate points: {total_elapsed_time:.3f}s")

        return samples_by_terrain, intermediate_points_by_terrain

    """
    Mesh dimensions
    """

    def _get_mesh_dimensions(self) -> tuple[float, float, float, float, float, float]:
        # get min, max of the mesh in the xy plane
        # Get bounds of the terrain
        bounds = []

        def deep_flatten(nested_list):
            for item in nested_list:
                if isinstance(item, list):
                    yield from deep_flatten(item)  # recurse into sublist
                else:
                    yield item

        for mesh in list(deep_flatten(self._raycaster.meshes.values())):
            curr_bounds = torch.zeros((2, 3))
            curr_bounds[0] = torch.tensor(mesh.points).max(dim=0)[0]
            curr_bounds[1] = torch.tensor(mesh.points).min(dim=0)[0]
            bounds.append(curr_bounds)
        bounds = torch.vstack(bounds)
        x_min, y_min, z_min = bounds[:, 0].min().item(), bounds[:, 1].min().item(), bounds[:, 2].min().item()
        x_max, y_max, z_max = bounds[:, 0].max().item(), bounds[:, 1].max().item(), bounds[:, 2].max().item()
        return x_max, y_max, x_min, y_min, z_min, z_max

    def _get_usd_stage_dimensions(self) -> tuple[float, float, float, float, float, float]:
        # get all mesh prims
        mesh_prims = sim_utils.get_all_matching_child_prims(
            self.scene.terrain.cfg.prim_path, lambda prim: prim.GetTypeName() == "Mesh"
        )
        mesh_prims_name = [mesh_prim.GetName() for mesh_prim in mesh_prims]

        # if space limiter is given, only consider the meshes with the space limiter in the name
        if self.cfg.dim_limiter_prim:
            mesh_idx = [
                idx
                for idx, prim_name in enumerate(mesh_prims_name)
                if self.cfg.dim_limiter_prim.lower() in prim_name.lower()
            ]
        else:
            # remove ground plane since has infinite extent
            mesh_idx = [idx for idx, prim_name in enumerate(mesh_prims_name) if "groundplane" not in prim_name.lower()]

        mesh_prims = [mesh_prims[idx] for idx in mesh_idx]

        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        bbox = [self.compute_bbox_with_cache(bbox_cache, curr_prim) for curr_prim in mesh_prims]
        prim_max = np.vstack([list(prim_range.GetMax()) for prim_range in bbox])
        prim_min = np.vstack([list(prim_range.GetMin()) for prim_range in bbox])
        x_min, y_min, z_min = np.min(prim_min, axis=0)
        x_max, y_max, z_max = np.max(prim_max, axis=0)

        return x_max, y_max, x_min, y_min, z_min, z_max

    @staticmethod
    def compute_bbox_with_cache(cache: UsdGeom.BBoxCache, prim: Usd.Prim) -> Gf.Range3d:
        """
        Compute Bounding Box using ComputeWorldBound at UsdGeom.BBoxCache. More efficient if used multiple times.
        See https://graphics.pixar.com/usd/dev/api/class_usd_geom_b_box_cache.html

        Args:
            cache: A cached, i.e. `UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])`
            prim: A prim to compute the bounding box.
        Returns:
            A range (i.e. bounding box), see more at: https://graphics.pixar.com/usd/release/api/class_gf_range3d.html

        """
        bound = cache.ComputeWorldBound(prim)
        bound_range = bound.ComputeAlignedBox()
        return bound_range

    """
    Point filter functions
    """

    def _point_filter(self, points: torch.Tensor) -> torch.Tensor:
        """Perform point filtering.

        Filtering according to:
        - Wall filtering
        - Wall closeness filtering
        - Drop closeness filtering (if height difference threshold is provided)
        - Semantic cost filtering (if semantic cost mapping is provided and semantic point filtering is enabled)

        Will return the points at the height of the highest terrain point within the robot buffer around the current
        point plus the robot's height."""
        # filter points that are outside the mesh or inside walls
        points, points_outside_mesh = self._point_filter_wall(points)

        # filter points that are too close to walls
        points, points_too_close_to_walls = self._point_filter_wall_closeness(points, self.robot_buffer_path)

        # filter points that are too close to drops
        points_too_close_to_drops = None
        if self.cfg.height_diff_threshold is not None:
            points, points_too_close_to_drops = self._point_filter_drop_closeness(points, self.robot_buffer_path)

        # filter points based on semantic cost
        points_semantic_cost = None
        if self.semantic_costs is not None and self.cfg.semantic_point_filter:
            points, points_semantic_cost = self._point_filter_semantic_cost(points, sem_distance=self.robot_buffer_path)

        # reduce amount of points in the free space
        points, points_free_space = self._point_filter_free_space(points)

        # visualize the points
        if self.cfg.viz_graph:
            try:
                from isaacsim.util.debug_draw import _debug_draw as omni_debug_draw

                draw_interface = omni_debug_draw.acquire_debug_draw_interface()
                draw_interface.draw_points(
                    points.cpu().tolist(),
                    [(0.0, 1.0, 0.0, 1)] * points.shape[0],  # green
                    [5] * points.shape[0],
                )
                draw_interface.draw_points(
                    points_free_space.cpu().tolist(),
                    [(1.0, 0.0, 0.0, 1)] * points_free_space.shape[0],  # red
                    [5] * points_free_space.shape[0],
                )
                draw_interface.draw_points(
                    points_too_close_to_walls.cpu().tolist(),
                    [(0.0, 0.0, 1.0, 1)] * points_too_close_to_walls.shape[0],  # blue
                    [5] * points_too_close_to_walls.shape[0],
                )
                draw_interface.draw_points(
                    points_outside_mesh.cpu().tolist(),
                    [(1.0, 1.0, 0.0, 1)] * points_outside_mesh.shape[0],  # yellow
                    [5] * points_outside_mesh.shape[0],
                )
                if points_too_close_to_drops is not None:
                    draw_interface.draw_points(
                        points_too_close_to_drops.cpu().tolist(),
                        [(0.0, 1.0, 1.0, 1)] * points_too_close_to_drops.shape[0],  # cyan
                        [5] * points_too_close_to_drops.shape[0],
                    )
                if points_semantic_cost is not None:
                    draw_interface.draw_points(
                        points_semantic_cost.cpu().tolist(),
                        [(1.0, 0.5, 0.0, 1)] * points_semantic_cost.shape[0],  # orange
                        [5] * points_semantic_cost.shape[0],
                    )

                sim = SimulationContext.instance()
                for _ in range(int(self.cfg.viz_duration / 20)):
                    sim.render()

                # clear the drawn points and lines
                draw_interface.clear_points()
            except ImportError:
                omni.log.info("Graph Visualization is not available in headless mode.")

        if points.shape[0] == 0:
            return points

        ###
        # Height Processing of points
        ###

        # adjust the height of the points to the max height within the robot buffer
        points = self._point_max_z_robot_buffer(points)

        # set z height of samples to be at the robot's height above the terrain.
        points[:, 2] += self.cfg.robot_height
        if self.cfg.sample_height_random_range is not None:
            points[:, 2] += (
                torch.rand(points[:, 2].shape, device=points.device)
                * (self.cfg.sample_height_random_range[1] - self.cfg.sample_height_random_range[0])
                + self.cfg.sample_height_random_range[0]
            )

        return points

    def _point_filter_wall(self, ray_origins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # get ray directions in negative z direction
        ray_directions = torch.zeros((ray_origins.shape[0], 3), dtype=torch.float32, device=self.device)
        ray_directions[:, 2] = -1.0
        # elevate the ray origins to be above the height of the walls
        ray_origins[:, 2] += 1.0

        if self._raycaster is not None and "mesh_ids_wp" in self._raycaster_mesh_param:
            hit_point = raycast_dynamic_meshes(
                ray_starts=ray_origins.unsqueeze(0),
                ray_directions=ray_directions.unsqueeze(0),
                **self._raycaster_mesh_param,
            )[0].squeeze(0)
        elif self._raycaster is not None:
            hit_point = raycast_mesh(
                ray_starts=ray_origins.unsqueeze(0),
                ray_directions=ray_directions.unsqueeze(0),
                **self._raycaster_mesh_param,
            )[0].squeeze(0)
        else:
            hit_point = self._raycast_usd_stage(
                ray_starts=ray_origins,
                ray_directions=ray_directions,
            )[0]

        if self.cfg.door_filtering:
            hit_point, lower_height = self._door_filtering(hit_point, ray_origins, ray_directions)

        # filter points outside the mesh and within walls
        filter_inside_mesh = torch.isfinite(hit_point[..., 2])  # outside mesh
        if self.cfg.max_sample_height is not None:
            filter_outside_wall = hit_point[..., 2] < self.cfg.max_sample_height  # inside wall
        else:
            filter_outside_wall = hit_point[..., 2] < self.cfg.wall_height  # inside wall
        filter_combined = torch.all(torch.stack((filter_inside_mesh, filter_outside_wall), dim=1), dim=1)
        omni.log.verbose(
            f"Filtered {round(float((1 - filter_combined.sum() / ray_origins.shape[0]) * 100), 4)} % of"
            f" points ({ray_origins.shape[0] - filter_inside_mesh.sum()} outside of the mesh and"
            f" {ray_origins.shape[0] - filter_outside_wall.sum()} points inside wall)"
        )

        if self.cfg.viz_graph and self.cfg.door_filtering:
            try:
                from isaacsim.util.debug_draw import _debug_draw as omni_debug_draw

                draw_interface = omni_debug_draw.acquire_debug_draw_interface()
                if self.cfg.door_filtering:
                    draw_interface.draw_points(
                        hit_point[lower_height].cpu().tolist(),
                        [(0.0, 0.7, 0.0, 1)] * hit_point[lower_height].shape[0],
                        [5] * hit_point[lower_height].shape[0],
                    )
                    draw_interface.draw_points(
                        hit_point[~lower_height].cpu().tolist(),
                        [(0.0, 0.0, 0.7, 1)] * hit_point[~lower_height].shape[0],
                        [5] * hit_point[~lower_height].shape[0],
                    )
                else:
                    draw_interface.draw_points(
                        hit_point.cpu().tolist(),
                        [(0.0, 0.0, 0.7, 1)] * hit_point.shape[0],
                        [5] * hit_point.shape[0],
                    )

                sim = SimulationContext.instance()
                for _ in range(int(self.cfg.viz_duration / 20)):
                    sim.render()

                # clear the drawn points and lines
                draw_interface.clear_points()
            except ImportError:
                omni.log.info("Graph Visualization is not available in headless mode.")

        return ray_origins[filter_combined].type(torch.float32), ray_origins[~filter_combined].type(torch.float32)

    def _point_filter_wall_closeness(
        self, ray_origins: torch.Tensor, wall_distance: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        without_wall = self._point_filter_wall_closeness_mask(ray_origins, wall_distance)
        return ray_origins[without_wall].type(torch.float32), ray_origins[~without_wall].type(torch.float32)

    def _point_filter_wall_closeness_mask(self, ray_origins: torch.Tensor, wall_distance: float) -> torch.Tensor:
        """Mask of the points that have at least ``wall_distance`` of free space in every direction.

        .. note::
            The z-coordinate of ``ray_origins`` is modified in place to the robot height above the terrain."""
        if ray_origins.shape[0] == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)

        # reduce ground height to check for closeness to walls and other objects
        ground_height = self.get_height(ray_origins[..., :2])
        ray_origins[:, 2] = ground_height + self.cfg.robot_height

        # heights above the ground at which the horizontal rays are cast
        if self.cfg.point_filter_wall_closeness_heights is None:
            heights = torch.tensor([self.cfg.robot_height], device=self.device, dtype=torch.float32)
        else:
            heights = torch.tensor(
                self.cfg.point_filter_wall_closeness_heights, device=self.device, dtype=torch.float32
            )

        # replicate the sample points for every height -- shape (num_heights * num_points, 3)
        sample_origins = ray_origins.repeat(heights.shape[0], 1)
        sample_origins[:, 2] = (ground_height.unsqueeze(0) + heights.unsqueeze(1)).reshape(-1)

        # enforce a minimum distance to the walls
        angles = np.linspace(-np.pi, np.pi, self.cfg.point_filter_wall_closeness_discretization)
        ray_directions = tf.Rotation.from_euler("z", angles, degrees=False).as_matrix() @ np.array([1, 0, 0])
        ray_hit = []

        for ray_direction in ray_directions:
            ray_direction_torch = (
                torch.from_numpy(ray_direction).repeat(sample_origins.shape[0], 1).type(torch.float32).to(self.device)
            )

            if self._raycaster is not None and "mesh_ids_wp" in self._raycaster_mesh_param:
                distance = raycast_dynamic_meshes(
                    ray_starts=sample_origins.unsqueeze(0),
                    ray_directions=ray_direction_torch.unsqueeze(0),
                    max_dist=wall_distance,
                    return_distance=True,
                    **self._raycaster_mesh_param,
                )[1].squeeze(0)
            elif self._raycaster is not None:
                distance = raycast_mesh(
                    ray_starts=sample_origins.unsqueeze(0),
                    ray_directions=ray_direction_torch.unsqueeze(0),
                    max_dist=wall_distance,
                    return_distance=True,
                    **self._raycaster_mesh_param,
                )[1].squeeze(0)
            else:
                distance = self._raycast_usd_stage(
                    ray_starts=sample_origins,
                    ray_directions=ray_direction_torch,
                    max_dist=wall_distance,
                    return_distance=True,
                )[1]
            # a point is free in this direction only if no ray at any of the sampled heights hit
            ray_hit.append(torch.isinf(distance).view(heights.shape[0], -1).all(dim=0))

        # check if every point has the minimum distance in every direction
        without_wall = torch.all(torch.vstack(ray_hit), dim=0)

        omni.log.verbose(f"Filtered {ray_origins.shape[0] - without_wall.sum().item()} points too close to walls")
        return without_wall

    def _point_filter_drop_closeness(
        self, ray_origins: torch.Tensor, drop_distance: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        without_drop = self._point_filter_drop_closeness_mask(ray_origins, drop_distance)
        return ray_origins[without_drop].type(torch.float32), ray_origins[~without_drop].type(torch.float32)

    def _point_filter_drop_closeness_mask(self, ray_origins: torch.Tensor, drop_distance: float) -> torch.Tensor:
        """Mask of the points that are at least ``drop_distance`` away from a drop in every direction."""
        # enforce a minimum distance to the drops
        angles = np.linspace(-np.pi, np.pi, 20)
        ray_origins_offsets = tf.Rotation.from_euler("z", angles, degrees=False).as_matrix() @ np.array(
            [drop_distance, 0, 0]
        )
        point_heights = []

        # get height of the sample positions
        origin_height = self.get_height(ray_origins[..., :2])

        for ray_origin_offset in ray_origins_offsets:
            curr_ray_origins = ray_origins + torch.tensor(ray_origin_offset, device=self.device)
            # convert to height map idx
            point_heights.append(self.get_height(curr_ray_origins[..., :2]))

        # check if every point has the minimum distance in every direction
        without_drop = torch.all(
            torch.abs(torch.vstack(point_heights) - origin_height.unsqueeze(0)) < self.cfg.height_diff_threshold, dim=0
        )

        omni.log.verbose(f"Filtered {ray_origins.shape[0] - without_drop.sum().item()} points too close to walls")
        return without_drop

    def _point_filter_semantic_cost(self, ray_origins: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        filter_cost = self._point_filter_semantic_cost_mask(ray_origins, **kwargs)
        return ray_origins[filter_cost].type(torch.float32), ray_origins[~filter_cost].type(torch.float32)

    def _point_filter_semantic_cost_mask(self, ray_origins: torch.Tensor, **kwargs) -> torch.Tensor:
        """Mask of the points whose semantic cost is below the configured threshold.

        Kept as a separate method rather than inlined into :meth:`_point_filter_semantic_cost`: it is
        the extension point subclasses override to score points against their own cost source. In
        particular ``RiskTerrainAnalysis`` (next_gen_nav) replaces it to read the per-mesh risk value
        instead of raycasting the USD stage for a semantic class. Inlining it silently disables that
        override -- the base implementation then finds no hits on a risk terrain and
        ``_raycast_usd_stage`` raises ``ValueError("No hits found")``.
        """
        # raycast vertically down and get the corresponding face id
        ray_directions = torch.zeros((ray_origins.shape[0], 3), dtype=torch.float32, device=self.device)
        ray_directions[:, 2] = -1.0

        assert self.semantic_costs is not None, "Semantic cost mapping is not available"

        if isinstance(self._raycaster, MatterportRayCaster | MatterportRayCasterCamera):
            ray_face_ids = raycast_mesh(
                ray_starts=ray_origins.unsqueeze(0),
                ray_directions=ray_directions.unsqueeze(0),
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                return_face_id=True,
                **self._raycaster_mesh_param,
            )[3]

            # assign each hit the semantic class
            class_id = self._raycaster.face_id_category_mapping[self._raycaster.cfg.mesh_prim_paths[0]][
                ray_face_ids.flatten().type(torch.long)
            ]
            # map category index to reduced set
            class_id = self._raycaster.mapping_mpcat40[class_id.type(torch.long) - 1]

            # get class_id to cost mapping
            class_id_to_cost = torch.ones(len(self._raycaster.classes_mpcat40), device=self.device) * max(
                list(self.semantic_costs.values())
            )
            for class_name, class_cost in self.semantic_costs.items():
                class_id_to_cost[self._raycaster.classes_mpcat40 == class_name] = class_cost

            # get cost
            cost = class_id_to_cost[class_id.cpu()]
        else:
            ray_classes = self._raycast_usd_stage(
                ray_starts=ray_origins,
                ray_directions=ray_directions,
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                return_class=True,
            )[3]

            # get class to cost mapping
            if self.cfg.no_class_cost == "max":
                no_class_cost = max(list(self.semantic_costs.values()))
            elif self.cfg.no_class_cost == "min":
                no_class_cost = min(list(self.semantic_costs.values()))
            else:
                raise ValueError(f"Invalid no_class_cost value: {self.cfg.no_class_cost}")
            cost = torch.tensor(
                [
                    self.semantic_costs[ray_class] if ray_class is not None else no_class_cost
                    for ray_class in ray_classes
                ],
                device=self.device,
            )

        # filter points based on cost
        filter_cost = cost < self.cfg.semantic_cost_threshold
        omni.log.verbose(f"Filtered {ray_origins.shape[0] - filter_cost.sum().item()} points based on semantic cost")
        return filter_cost

    def _point_filter_free_space(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce amount of points in the free space"""
        # get subset of points with large clearance
        points_clearance, _ = self._point_filter_wall_closeness(points, self.robot_buffer_path * 2)
        if self.cfg.height_diff_threshold is not None:
            points_clearance, _ = self._point_filter_drop_closeness(points_clearance, self.robot_buffer_path * 2)
        if self.semantic_costs is not None and self.cfg.semantic_point_filter:
            points_clearance, _ = self._point_filter_semantic_cost(
                points_clearance, sem_distance=self.robot_buffer_path * 2
            )

        # find duplicates
        hash_points_clearance = row_hash(points_clearance)
        hash_points = row_hash(points)
        _, idx_dups, _ = np.intersect1d(
            hash_points.cpu().numpy(), hash_points_clearance.cpu().numpy(), return_indices=True
        )
        # remove 80% of points with large clearance
        mask = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
        idx_dups = idx_dups[torch.randperm(len(idx_dups))[: int(len(idx_dups) * 0.8)]]
        mask[idx_dups] = False
        return points[mask], points[~mask]

    def _prune_close_points(self, points: torch.Tensor, viz: bool = False) -> torch.Tensor:
        # round the points to avoid floating point precision issues
        points = torch.round(points, decimals=4)
        # Compute all pairwise distances (NxN)
        dist = torch.cdist(
            points.cpu(), points.cpu()
        )  # we do this operation on cpu because there were floating point precision issues and to save memory
        # Mark points that are closer than threshold (excluding self)
        mask = dist < self.cfg.prune_close_points_threshold
        mask.fill_diagonal_(False)
        # Keep only points that have no *earlier* neighbor within threshold
        # (this effectively simulates a greedy pruning)
        keep = torch.ones(points.shape[0], dtype=torch.bool)
        # Compute for upper-triangular matrix to keep first occurrence
        upper_mask = torch.triu(mask, diagonal=1)
        # If any point j is within threshold of an earlier i, drop j
        close_to_earlier = upper_mask.any(dim=0)
        keep &= ~close_to_earlier

        if self.cfg.viz_graph and viz:
            try:
                from isaacsim.util.debug_draw import _debug_draw as omni_debug_draw

                draw_interface = omni_debug_draw.acquire_debug_draw_interface()
                draw_interface.draw_points(
                    points[keep].cpu().tolist(),
                    [(0.0, 0.0, 0.7, 1)] * points[keep].shape[0],
                    [5] * points[keep].shape[0],
                )
                draw_interface.draw_points(
                    points[~keep].cpu().tolist(),
                    [(1.0, 0.0, 0.0, 1)] * points[~keep].shape[0],
                    [5] * points[~keep].shape[0],
                )

                sim = SimulationContext.instance()
                for _ in range(int(self.cfg.viz_duration / 10)):
                    sim.render()

                # clear the drawn points and lines
                draw_interface.clear_points()
            except ImportError:
                omni.log.info("Graph Visualization is not available in headless mode.")
        return keep.to(self.device)

    def _compute_spawn_valid_mask(self):
        """Determine which of the sampled points offer enough free space to spawn the robot.

        The graph points only have to satisfy the (smaller) :attr:`robot_buffer_path` clearance, as the robot can
        squeeze through narrow passages while navigating. On spawn, however, it has to be able to stand up and turn
        in place, so a larger :attr:`TerrainAnalysisCfg.robot_buffer_spawn` clearance is required. The resulting mask
        is applied to the start points of the sampled paths only, i.e. the graph itself stays untouched."""
        self._spawn_valid_fallback = False
        # nothing to do if both buffers are identical -- every graph point is a valid spawn point
        if self.cfg.robot_buffer_spawn <= self.robot_buffer_path:
            self._spawn_valid_mask = torch.ones(self.points.shape[0], dtype=torch.bool, device=self.device)
            self._viz_spawn_points(self._spawn_valid_mask)
            return

        # NOTE: work on a clone as the closeness filters modify the z-coordinate in place
        points = self.points.clone()

        mask = self._point_filter_wall_closeness_mask(points, self.cfg.robot_buffer_spawn)
        if self.cfg.height_diff_threshold is not None:
            mask &= self._point_filter_drop_closeness_mask(points, self.cfg.robot_buffer_spawn)
        if self.semantic_costs is not None and self.cfg.semantic_point_filter:
            mask &= self._point_filter_semantic_cost_mask(points, sem_distance=self.cfg.robot_buffer_spawn)

        if not torch.any(mask):
            omni.log.warn(
                f"No point offers the required spawn clearance of {self.cfg.robot_buffer_spawn}m. Falling back to all"
                f" graph points (clearance {self.robot_buffer_path}m) as spawn candidates."
            )
            mask = torch.ones(self.points.shape[0], dtype=torch.bool, device=self.device)
            self._spawn_valid_fallback = True
        else:
            print(
                f"[TerrainAnalysis] {int(mask.sum().item())} of {mask.shape[0]} graph points offer the required spawn"
                f" clearance of {self.cfg.robot_buffer_spawn}m (graph clearance {self.robot_buffer_path}m)."
            )

        self._spawn_valid_mask = mask.to(self.device)
        self._viz_spawn_points(self._spawn_valid_mask)

    def _viz_spawn_points(self, mask: torch.Tensor):
        """Draw all graph points, colored by whether the robot can be spawned there.

        Green points offer the required :attr:`TerrainAnalysisCfg.robot_buffer_spawn` clearance and are therefore
        the set of possible spawn positions, red points are graph nodes that can only be traversed.

        Args:
            mask: Boolean mask over :attr:`points` marking the spawn-valid points. Shape is [num_points]."""
        if not self.cfg.viz_spawn_points:
            return

        omni.log.info(
            f"Visualizing {int(mask.sum().item())} possible spawn positions (green) and"
            f" {int((~mask).sum().item())} traverse-only graph points (red). Will do"
            f" {self.cfg.viz_duration} render steps..."
        )

        # in headless mode, we cannot visualize the points and omni.debug.draw is not available
        try:
            from isaacsim.util.debug_draw import _debug_draw as omni_debug_draw

            draw_interface = omni_debug_draw.acquire_debug_draw_interface()

            spawn_points = self.points[mask].cpu().tolist()
            traverse_points = self.points[~mask].cpu().tolist()
            if traverse_points:
                draw_interface.draw_points(
                    traverse_points,
                    [(1.0, 0.0, 0.0, 1.0)] * len(traverse_points),  # red
                    [5] * len(traverse_points),
                )
            if spawn_points:
                draw_interface.draw_points(
                    spawn_points,
                    [(0.0, 1.0, 0.0, 1.0)] * len(spawn_points),  # green
                    [10] * len(spawn_points),
                )

            sim = SimulationContext.instance()
            for _ in range(self.cfg.viz_duration):
                sim.render()

            # clear the drawn points
            draw_interface.clear_points()

            omni.log.info("Finished visualizing possible spawn positions.")

        except ImportError:
            omni.log.info("Spawn Position Visualization is not available in headless mode.")

    def _point_max_z_robot_buffer(self, points: torch.Tensor) -> torch.Tensor:
        """Adjust the z-coordinate to the highest terrain point within the robot buffer around the current point."""

        assert (
            self.robot_buffer_path >= self.cfg.grid_resolution
        ), "Robot buffer path must be greater than grid resolution"

        # construct index offsets for the robot buffer
        offsets = torch.vstack([
            torch.tensor([i, j, 0.0])
            for i in np.linspace(
                -self.robot_buffer_path,
                self.robot_buffer_path,
                int(self.robot_buffer_path / self.cfg.grid_resolution) * 2 + 1,
            )
            for j in np.linspace(
                -self.robot_buffer_path,
                self.robot_buffer_path,
                int(self.robot_buffer_path / self.cfg.grid_resolution) * 2 + 1,
            )
            if i**2 + j**2 <= self.robot_buffer_path**2
        ])

        # apply offsets around the current starting position
        points_offsetted = points.unsqueeze(1).cpu() + offsets.unsqueeze(0)
        # get the height of the points
        heights = self.get_height(points_offsetted.reshape(-1, 3)[..., :2])
        heights = heights.view(points.shape[0], -1)
        # get the max height of the points
        points[..., 2] = torch.max(heights, dim=1)[0]
        return points

    """
    Edge filtering functions
    """

    def _edge_filter(self, points: torch.Tensor) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        # convert to numpy array
        points_np = points.cpu().numpy()

        # construct kdtree to find nearest neighbors of points
        # NOTE: query double number of connections and then prune to set with highest diversity in the directions
        kdtree = KDTree(points_np)
        _, nearest_neighbors_idx = kdtree.query(
            points_np, k=min((self.cfg.num_connections * 2) + 1, points_np.shape[0]), workers=-1
        )
        # remove first neighbor as it is the point itself
        nearest_neighbors_idx = torch.tensor(nearest_neighbors_idx[:, 1:], dtype=torch.int64, device=self.device)

        # filter edges with a smiliar direction
        nearest_neighbors_idx = self._edge_filter_similar_direction(points, nearest_neighbors_idx)

        # filter connections that collide with the environment
        idx_edge_start, idx_edge_end, distance, idx_edge_start_filtered_coll, idx_edge_end_filtered_coll = (
            self._edge_filter_mesh_collisions(points, nearest_neighbors_idx)
        )

        idx_edge_start_filtered = None
        idx_edge_end_filtered = None
        if self.cfg.height_diff_threshold is not None:
            (
                idx_edge_start,
                idx_edge_end,
                distance,
                idx_edge_start_filtered,
                idx_edge_end_filtered,
            ) = self._edge_filter_height_diff(points, idx_edge_start, idx_edge_end, distance)

        # filter edges based on semantic cost
        idx_edge_start_filtered_sem = None
        idx_edge_end_filtered_sem = None
        if self.semantic_costs is not None and self.cfg.semantic_edge_filter:
            (
                idx_edge_start,
                idx_edge_end,
                distance,
                idx_edge_start_filtered_sem,
                idx_edge_end_filtered_sem,
            ) = self._edge_filter_semantic_cost(points, idx_edge_start, idx_edge_end, distance)

        return (
            idx_edge_start,
            idx_edge_end,
            distance,
            idx_edge_start_filtered_coll,
            idx_edge_end_filtered_coll,
            idx_edge_start_filtered,
            idx_edge_end_filtered,
            idx_edge_start_filtered_sem,
            idx_edge_end_filtered_sem,
        )

    def _edge_filter_height_diff(
        self, points: torch.Tensor, idx_edge_start: np.ndarray, idx_edge_end: np.ndarray, distance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Filter edges based on height difference between points."""
        # compute height difference
        height_diff = torch.diff(
            self._height_grid, dim=0, append=torch.zeros(1, self._height_grid.shape[1], device=self.device)
        ) + torch.diff(self._height_grid, dim=1, append=torch.zeros(self._height_grid.shape[0], 1, device=self.device))
        height_diff = np.abs(height_diff.cpu().numpy()) > self.cfg.height_diff_threshold

        # identify which edges are on different heights
        if self.cfg.min_height_diff_edge_filter:
            edge_idx = torch.abs(points[idx_edge_start, 2] - points[idx_edge_end, 2]) > 0.1
        else:
            edge_idx = torch.ones(points[idx_edge_start, 2].shape[0], dtype=bool, device=self.device)

        # filter edges that are on different heights
        check_idx_edge_start = idx_edge_start[edge_idx.cpu().numpy()]
        check_idx_edge_end = idx_edge_end[edge_idx.cpu().numpy()]

        check_grid_idx_start = (
            (
                (
                    points[check_idx_edge_start, :2]
                    - torch.tensor([self._mesh_dimensions[2], self._mesh_dimensions[3]], device=self.device)
                )
                / self.cfg.grid_resolution
            )
            .int()
            .cpu()
            .numpy()
        )
        check_grid_idx_end = (
            (
                (
                    points[check_idx_edge_end, :2]
                    - torch.tensor([self._mesh_dimensions[2], self._mesh_dimensions[3]], device=self.device)
                )
                / self.cfg.grid_resolution
            )
            .int()
            .cpu()
            .numpy()
        )

        filter_idx = np.zeros(check_idx_edge_start.shape[0], dtype=bool)

        for idx, (edge_start_idx, edge_end_idx) in enumerate(zip(check_grid_idx_start, check_grid_idx_end)):
            grid_idx_x, grid_idx_y = line(edge_start_idx[0], edge_start_idx[1], edge_end_idx[0], edge_end_idx[1])

            filter_idx[idx] = np.any(height_diff[grid_idx_x, grid_idx_y])

        # set the indexes that should be removed in edge_idx to true
        edge_idx[edge_idx.clone()] = torch.tensor(filter_idx, device=self.device)
        edge_idx = edge_idx.cpu().numpy()
        # filter edges
        idx_edge_start_filtered = idx_edge_start[edge_idx]
        idx_edge_end_filtered = idx_edge_end[edge_idx]

        idx_edge_start = idx_edge_start[~edge_idx]
        idx_edge_end = idx_edge_end[~edge_idx]
        distance = distance[~edge_idx]

        return idx_edge_start, idx_edge_end, distance, idx_edge_start_filtered, idx_edge_end_filtered

    def _edge_filter_mesh_collisions(
        self, points: torch.Tensor, nearest_neighbors_idx: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Filter connections that collide with the environment."""
        # define origin and neighbor points
        origin_point = torch.repeat_interleave(points, repeats=self.cfg.num_connections, axis=0)
        neighbor_points = points[nearest_neighbors_idx, :].reshape(-1, 3)
        min_distance = torch.norm(origin_point - neighbor_points, dim=1)
        direction_normed = (neighbor_points - origin_point) / torch.norm(
            neighbor_points - origin_point, dim=1, keepdim=True
        )
        # check for collision with raycasting
        if self._raycaster is not None and "mesh_ids_wp" in self._raycaster_mesh_param:
            distance = raycast_dynamic_meshes(
                ray_starts=origin_point.unsqueeze(0),
                ray_directions=direction_normed.unsqueeze(0),
                max_dist=self.cfg.max_path_length,
                return_distance=True,
                **self._raycaster_mesh_param,
            )[1]
        elif self._raycaster is not None:
            distance = raycast_mesh(
                ray_starts=origin_point.unsqueeze(0),
                ray_directions=direction_normed.unsqueeze(0),
                max_dist=self.cfg.max_path_length,
                return_distance=True,
                **self._raycaster_mesh_param,
            )[1]
        else:
            distance = self._raycast_usd_stage(
                ray_starts=origin_point,
                ray_directions=direction_normed,
                max_dist=self.cfg.max_path_length,
                return_distance=True,
            )[1]

        distance[torch.isinf(distance)] = self.cfg.max_path_length
        # filter connections that collide with the environment
        collision = (distance < min_distance).reshape(-1, self.cfg.num_connections)

        # get edge indices
        idx_edge_start = np.repeat(np.arange(points.shape[0]), repeats=self.cfg.num_connections, axis=0)
        idx_edge_end = nearest_neighbors_idx.reshape(-1).cpu().numpy()

        return (
            idx_edge_start[~collision.reshape(-1).cpu().numpy()],
            idx_edge_end[~collision.reshape(-1).cpu().numpy()],
            min_distance[~collision.reshape(-1)].cpu().numpy(),
            idx_edge_start[collision.reshape(-1).cpu().numpy()],
            idx_edge_end[collision.reshape(-1).cpu().numpy()],
        )

    def _edge_filter_similar_direction(self, points: torch.Tensor, nearest_neighbors_idx: torch.Tensor) -> torch.Tensor:
        """Reduce the set of edges to a set with maximum directional diversity.

        Approach: farthest-point sampling (FPS) based on angular distance"""

        # NOTE: calculation done on cpu as experienced floating point issues on the GPU

        # compute direction between points
        direction = points.cpu().unsqueeze(1) - points.cpu()[nearest_neighbors_idx.cpu(), :]
        direction = direction / torch.norm(direction, dim=2, keepdim=True)

        # Compute cosine similarity matrix per point (N, M, M)
        # | Cosine similarity | Angle (approx.) | Interpretation                                      |
        # | ----------------- | --------------- | --------------------------------------------------- |
        # | `+1.0`            | 0°              | **Same direction** — vectors are perfectly aligned  |
        # | `+0.5`            | 60°             | **Similar direction**                               |
        # | `0.0`             | 90°             | **Orthogonal** — completely uncorrelated directions |
        # | `-0.5`            | 120°            | **Opposite-ish** — roughly pointing away            |
        # | `-1.0`            | 180°            | **Opposite direction** — exact inversion            |
        sim = torch.bmm(direction, direction.transpose(1, 2))  # cosine similarity

        selected_indices = torch.zeros((points.shape[0], self.cfg.num_connections), dtype=torch.long)
        selected_indices[:, 0] = nearest_neighbors_idx[:, 0]
        selected_mask = torch.zeros((points.shape[0], nearest_neighbors_idx.shape[1]), dtype=torch.bool)
        selected_mask[:, 0] = True

        # Maintain minimum distance to selected set for each candidate
        min_sim = sim[:, 0].clone()  # (N, M)
        all_indices = torch.arange(points.shape[0])
        for i in range(1, self.cfg.num_connections):
            # mask out already-selected edges
            masked_min_sim = min_sim.clone()
            masked_min_sim[selected_mask] = float("inf")

            # pick the candidate with the most negative cosine similarity
            next_idx = torch.argmin(masked_min_sim, dim=1)
            selected_indices[:, i] = nearest_neighbors_idx[all_indices, next_idx]
            selected_mask[all_indices, next_idx] = True

            # update min_sim with new selection
            new_sim = sim[all_indices, next_idx]  # (N, M)
            min_sim = torch.maximum(min_sim, new_sim)

        return selected_indices.to(nearest_neighbors_idx.device)

    def _edge_filter_semantic_cost(
        self, points: torch.Tensor, idx_edge_start: np.ndarray, idx_edge_end: np.ndarray, distance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Filter edges based on semantic cost between points."""
        grid_x, grid_y = torch.meshgrid(
            torch.linspace(
                self._mesh_dimensions[2],
                self._mesh_dimensions[0],
                int(np.ceil((self._mesh_dimensions[0] - self._mesh_dimensions[2]) / self.cfg.grid_resolution)),
                device=self.device,
            ),
            torch.linspace(
                self._mesh_dimensions[3],
                self._mesh_dimensions[1],
                int(np.ceil((self._mesh_dimensions[1] - self._mesh_dimensions[3]) / self.cfg.grid_resolution)),
                device=self.device,
            ),
            indexing="ij",
        )
        grid_z = torch.ones_like(grid_x, device=self.device) * (self.cfg.wall_height * 2)
        grid_points = torch.vstack((grid_x.flatten(), grid_y.flatten(), grid_z.flatten())).T
        direction = torch.zeros_like(grid_points, device=self.device)
        direction[:, 2] = -1.0

        if isinstance(self._raycaster, MatterportRayCaster | MatterportRayCasterCamera):
            # check for collision with raycasting
            ray_face_ids = raycast_mesh(
                ray_starts=grid_points.unsqueeze(0),
                ray_directions=direction.unsqueeze(0),
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                return_face_id=True,
                **self._raycaster_mesh_param,
            )[3].squeeze(0)

            # assign each hit the semantic class
            class_id = self._raycaster.face_id_category_mapping[self._raycaster.cfg.mesh_prim_paths[0]][
                ray_face_ids.flatten().type(torch.long)
            ]
            # map category index to reduced set
            class_id = self._raycaster.mapping_mpcat40[class_id.type(torch.long) - 1]

            # get class_id to cost mapping
            assert self.semantic_costs is not None, "Semantic cost mapping is not available"
            class_id_to_cost = torch.ones(len(self._raycaster.classes_mpcat40), device=self.device) * max(
                list(self.semantic_costs.values())
            )
            for class_name, class_cost in self.semantic_costs.items():
                class_id_to_cost[self._raycaster.classes_mpcat40 == class_name] = class_cost

            cost = class_id_to_cost[class_id.cpu()]
        else:
            ray_classes = self._raycast_usd_stage(
                ray_starts=grid_points,
                ray_directions=direction,
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                return_class=True,
            )[3]

            # get class to cost mapping
            assert self.semantic_costs is not None, "Semantic cost mapping is not available"
            if self.cfg.no_class_cost == "max":
                no_class_cost = max(list(self.semantic_costs.values()))
            elif self.cfg.no_class_cost == "min":
                no_class_cost = min(list(self.semantic_costs.values()))
            else:
                raise ValueError(f"Invalid no_class_cost value: {self.cfg.no_class_cost}")
            cost = torch.tensor(
                [
                    self.semantic_costs[ray_class] if ray_class is not None else no_class_cost
                    for ray_class in ray_classes
                ],
                device=self.device,
            )

        # get cost grid
        cost_grid = (
            cost.reshape(
                int(np.ceil((self._mesh_dimensions[0] - self._mesh_dimensions[2]) / self.cfg.grid_resolution)),
                int(np.ceil((self._mesh_dimensions[1] - self._mesh_dimensions[3]) / self.cfg.grid_resolution)),
            )
            .cpu()
            .numpy()
        )

        # get grid indexes of edges
        check_grid_idx_start = (
            (
                (
                    points[idx_edge_start, :2]
                    - torch.tensor([self._mesh_dimensions[2], self._mesh_dimensions[3]], device=points.device)
                )
                / self.cfg.grid_resolution
            )
            .int()
            .cpu()
            .numpy()
        )
        check_grid_idx_end = (
            (
                (
                    points[idx_edge_end, :2]
                    - torch.tensor([self._mesh_dimensions[2], self._mesh_dimensions[3]], device=points.device)
                )
                / self.cfg.grid_resolution
            )
            .int()
            .cpu()
            .numpy()
        )

        filter_idx = np.zeros(check_grid_idx_start.shape[0], dtype=bool)

        for idx, (edge_start_idx, edge_end_idx) in enumerate(zip(check_grid_idx_start, check_grid_idx_end)):
            grid_idx_x, grid_idx_y = line(edge_start_idx[0], edge_start_idx[1], edge_end_idx[0], edge_end_idx[1])

            filter_idx[idx] = np.any(cost_grid[grid_idx_x, grid_idx_y] > self.cfg.semantic_cost_threshold)

        # filter edges
        idx_edge_start_filtered = idx_edge_start[filter_idx]
        idx_edge_end_filtered = idx_edge_end[filter_idx]

        idx_edge_start = idx_edge_start[~filter_idx]
        idx_edge_end = idx_edge_end[~filter_idx]
        distance = distance[~filter_idx]

        return idx_edge_start, idx_edge_end, distance, idx_edge_start_filtered, idx_edge_end_filtered

    """
    Setup raycaster
    """

    def _setup_raycaster(self):
        # get the raycaster sensor that should be used to raycast against all the ground meshes
        if self.cfg.raycaster_sensor is not None and isinstance(
            self.scene.sensors[self.cfg.raycaster_sensor],
            MatterportRayCaster | MatterportRayCasterCamera | RayCaster | RayCasterCamera,
        ):
            self._raycaster: MatterportRayCaster | MatterportRayCasterCamera | RayCaster | RayCasterCamera = (
                self.scene.sensors[self.cfg.raycaster_sensor]
            )

            if hasattr(self._raycaster, "_mesh_ids_wp") and self._raycaster._mesh_ids_wp is not None:
                assert not isinstance(
                    self._raycaster, MatterportRayCaster | MatterportRayCasterCamera
                ), "Multi-mesh raycasting is not supported for MatterportRayCaster and MatterportRayCasterCamera"
                self._raycaster_mesh_param = {
                    "mesh_ids_wp": self._raycaster._mesh_ids_wp,
                }
            else:
                self._raycaster_mesh_param = {"mesh": self._raycaster.meshes[self._raycaster.cfg.mesh_prim_paths[0]]}

            # get mesh dimensions [x_max, y_max, x_min, y_min]
            self._mesh_dimensions = self._get_mesh_dimensions()

        else:
            # raycaster is not available in multi-mesh scenes (i.e. unreal meshes) as it only works with a single mesh
            # TODO (@pascal-roth) change when raycaster can handle multiple meshes
            self._raycaster = None

            # get mesh dimensions [x_max, y_max, x_min, y_min]
            self._mesh_dimensions = self._get_usd_stage_dimensions()

        self._mesh_height_dimensions = self._mesh_dimensions[4], self._mesh_dimensions[5]
        self._mesh_dimensions = self._mesh_dimensions[:4]
        self._mesh_dimensions = list(self._mesh_dimensions)

        if self.cfg.terrain_bounding_box is not None:
            terrain_bounding_box = list(self.cfg.terrain_bounding_box)

            # check that bounding box is within the mesh dimensions, otherwise limit the mesh dimensions
            if self.cfg.terrain_bounding_box[0] < self._mesh_dimensions[2]:
                omni.log.warn(
                    f"Terrain bounding box x_min {self.cfg.terrain_bounding_box[0]} is outside the mesh dimensions"
                    f" {self._mesh_dimensions[2]}, limiting the mesh dimensions"
                )
                terrain_bounding_box[0] = self._mesh_dimensions[2]
            if self.cfg.terrain_bounding_box[1] < self._mesh_dimensions[3]:
                omni.log.warn(
                    f"Terrain bounding box y_min {self.cfg.terrain_bounding_box[1]} is outside the mesh dimensions"
                    f" {self._mesh_dimensions[3]}, limiting the mesh dimensions"
                )
                terrain_bounding_box[1] = self._mesh_dimensions[3]
            if self.cfg.terrain_bounding_box[2] > self._mesh_dimensions[0]:
                omni.log.warn(
                    f"Terrain bounding box x_max {self.cfg.terrain_bounding_box[2]} is outside the mesh dimensions"
                    f" {self._mesh_dimensions[0]}, limiting the mesh dimensions"
                )
                terrain_bounding_box[2] = self._mesh_dimensions[0]
            if self.cfg.terrain_bounding_box[3] > self._mesh_dimensions[1]:
                omni.log.warn(
                    f"Terrain bounding box y_max {self.cfg.terrain_bounding_box[3]} is outside the mesh dimensions"
                    f" {self._mesh_dimensions[1]}, limiting the mesh dimensions"
                )
                terrain_bounding_box[3] = self._mesh_dimensions[1]

            # update mesh dimensions and reorder to fit the mesh dimensions format
            self._mesh_dimensions = [
                terrain_bounding_box[2],
                terrain_bounding_box[3],
                terrain_bounding_box[0],
                terrain_bounding_box[1],
            ]

        elif self.cfg.max_terrain_size is not None:
            # limit the size of the mesh if required (otherwise run out of memory)
            if self._mesh_dimensions[0] - self._mesh_dimensions[2] > self.cfg.max_terrain_size:
                omni.log.warn(f"Mesh is too large in the x dimension, limiting to {self.cfg.max_terrain_size} max")
                mesh_over_limit = (self._mesh_dimensions[0] - self._mesh_dimensions[2] - self.cfg.max_terrain_size) / 2
                self._mesh_dimensions[0] -= mesh_over_limit
                self._mesh_dimensions[2] += mesh_over_limit
            if self._mesh_dimensions[1] - self._mesh_dimensions[3] > self.cfg.max_terrain_size:
                omni.log.warn(f"Mesh is too large in the y dimension, limiting to {self.cfg.max_terrain_size} max")
                mesh_over_limit = (self._mesh_dimensions[1] - self._mesh_dimensions[3] - self.cfg.max_terrain_size) / 2
                self._mesh_dimensions[1] -= mesh_over_limit
                self._mesh_dimensions[3] += mesh_over_limit

    """
    Construct height map
    """

    def construct_height_map(self):
        # get dimensions and construct height grid with raycasting
        grid_x, grid_y = torch.meshgrid(
            torch.linspace(
                self._mesh_dimensions[2],
                self._mesh_dimensions[0],
                int(np.abs(np.ceil((self._mesh_dimensions[0] - self._mesh_dimensions[2]) / self.cfg.grid_resolution))),
                device=self.device,
            ),
            torch.linspace(
                self._mesh_dimensions[3],
                self._mesh_dimensions[1],
                int(np.abs(np.ceil((self._mesh_dimensions[1] - self._mesh_dimensions[3]) / self.cfg.grid_resolution))),
                device=self.device,
            ),
            indexing="ij",
        )
        grid_z = torch.ones_like(grid_x) * (self.cfg.wall_height * 2)
        grid_points = torch.vstack((grid_x.flatten(), grid_y.flatten(), grid_z.flatten())).T
        direction = torch.zeros_like(grid_points)
        direction[:, 2] = -1.0

        # check for collision with raycasting from the top
        if self._raycaster is not None and "mesh_ids_wp" in self._raycaster_mesh_param:
            hit_point = raycast_dynamic_meshes(
                ray_starts=grid_points.unsqueeze(0),
                ray_directions=direction.unsqueeze(0),
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                **self._raycaster_mesh_param,
            )[0].squeeze(0)
        elif self._raycaster is not None:
            hit_point = raycast_mesh(
                ray_starts=grid_points.unsqueeze(0),
                ray_directions=direction.unsqueeze(0),
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                **self._raycaster_mesh_param,
            )[0].squeeze(0)
        else:
            hit_point = self._raycast_usd_stage(
                ray_starts=grid_points,
                ray_directions=direction,
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
            )[0]

        # detection of doors inside walls
        # we raycast one more time shortly above the ground up and down, if the up raycast hits and is lower than the
        # initial raycast, the height of the down raycast will be used
        if self.cfg.door_filtering:
            # adopt the height
            grid_points[..., 2] = 0.5

            hit_point, lower_height = self._door_filtering(hit_point, grid_points, direction)

        # get the height grid
        self._height_grid = hit_point[:, 2].reshape(
            int(np.abs(np.ceil((self._mesh_dimensions[0] - self._mesh_dimensions[2]) / self.cfg.grid_resolution))),
            int(np.abs(np.ceil((self._mesh_dimensions[1] - self._mesh_dimensions[3]) / self.cfg.grid_resolution))),
        )

        if self.cfg.viz_height_map:
            omni.log.info(f"Visualizing height map. Will do {self.cfg.viz_duration} render steps...")

            # in headless mode, we cannot visualize the graph and omni.debug.draw is not available
            try:
                from isaacsim.util.debug_draw import _debug_draw as omni_debug_draw

                # add small offset to height grid to visualize it
                hit_point[:, 2] += 0.1

                draw_interface = omni_debug_draw.acquire_debug_draw_interface()
                if self.cfg.door_filtering:
                    draw_interface.draw_points(
                        hit_point[lower_height].cpu().tolist(),
                        [(0.0, 0.7, 0.0, 1)] * hit_point[lower_height].shape[0],
                        [5] * hit_point[lower_height].shape[0],
                    )
                    draw_interface.draw_points(
                        hit_point[~lower_height].cpu().tolist(),
                        [(0.0, 0.0, 0.7, 1)] * hit_point[~lower_height].shape[0],
                        [5] * hit_point[~lower_height].shape[0],
                    )
                else:
                    draw_interface.draw_points(
                        hit_point.cpu().tolist(),
                        [(0.0, 0.0, 0.7, 1)] * hit_point.shape[0],
                        [5] * hit_point.shape[0],
                    )

                sim = SimulationContext.instance()
                for _ in range(self.cfg.viz_duration):
                    sim.render()

                # clear the drawn points and lines
                draw_interface.clear_points()

                omni.log.info("Finished visualizing height map.")

            except ImportError:
                omni.log.warn("Height Map Visualization is not available in headless mode.")

    def _door_filtering(self, hit_point: torch.Tensor, ray_origins: torch.Tensor, ray_directions: torch.Tensor):
        # check for potential hit downwards
        if self._raycaster is not None and "mesh_ids_wp" in self._raycaster_mesh_param:
            hit_point_down = raycast_dynamic_meshes(
                ray_starts=ray_origins.unsqueeze(0),
                ray_directions=ray_directions.unsqueeze(0),
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                **self._raycaster_mesh_param,
            )[0].squeeze(0)
        elif self._raycaster is not None:
            hit_point_down = raycast_mesh(
                ray_starts=ray_origins.unsqueeze(0),
                ray_directions=ray_directions.unsqueeze(0),
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                **self._raycaster_mesh_param,
            )[0].squeeze(0)
        else:
            hit_point_down = self._raycast_usd_stage(
                ray_starts=ray_origins,
                ray_directions=ray_directions,
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
            )[0]

        # change the direction of the raycaster to the top
        ray_directions[:, 2] = 1.0

        # check for potential hit upwards
        if self._raycaster is not None and "mesh_ids_wp" in self._raycaster_mesh_param:
            hit_point_up = raycast_dynamic_meshes(
                ray_starts=ray_origins.unsqueeze(0),
                ray_directions=ray_directions.unsqueeze(0),
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                **self._raycaster_mesh_param,
            )[0].squeeze(0)
        elif self._raycaster is not None:
            hit_point_up = raycast_mesh(
                ray_starts=ray_origins.unsqueeze(0),
                ray_directions=ray_directions.unsqueeze(0),
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
                **self._raycaster_mesh_param,
            )[0].squeeze(0)
        else:
            hit_point_up = self._raycast_usd_stage(
                ray_starts=ray_origins,
                ray_directions=ray_directions,
                max_dist=self.cfg.wall_height * 2 - self._mesh_height_dimensions[0] + 1e2,
            )[0]

        # check if up height scan receives a hit and is lower than the initial height scan (from above the wall height)
        # and where the difference is larger than the height difference threshold
        lower_height = (
            (hit_point_up[..., 2] < (hit_point[..., 2] - 1e-3))
            & torch.isfinite(hit_point_up[..., 2])
            & ((hit_point_up[..., 2] - hit_point_down[..., 2]) > self.cfg.door_height_threshold)
            & torch.isfinite(hit_point_down[..., 2])
        )
        # override height with the lower height
        hit_point[lower_height] = hit_point_down[lower_height]

        return hit_point, lower_height

    """
    Raycaster helper functions
    """

    def _raycast_usd_stage(
        self,
        ray_starts: torch.Tensor,
        ray_directions: torch.Tensor,
        max_dist: float = 1e6,
        return_distance: bool = False,
        return_normal: bool = False,
        return_class: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, list | None]:
        """
        Perform raycasting over the entire loaded stage.

        Interface is the same as the normal raycast_mesh function without the option to provide specific meshes.

        Args:
            ray_starts: Tensor of shape (N, 3) containing the starting points of the rays.
            ray_directions: Tensor of shape (N, 3) containing the directions of the rays.
            max_dist: Maximum distance to raycast.
            return_distance: Whether to return the distance to the hit.
            return_normal: Whether to return the normal of the hit.
            return_class: Whether to return the class of the hit.

        Returns:
            hit_positions: Tensor of shape (N, 3) containing the positions of the hits.
            ray_distance: Tensor of shape (N,) containing the distances to the hits.
            ray_normal: Tensor of shape (N, 3) containing the normals of the hits.
            ray_class: List of length N containing the classes of the hits.

        Raises:
            ValueError: If no hits are found.

        .. note::
            This function is does not raycast against instanced prims which can lead to unexpected results.
        """

        hits = [
            get_physx_scene_query_interface().raycast_closest(carb.Float3(ray_single), carb.Float3(ray_dir), max_dist)
            for ray_single, ray_dir in zip(ray_starts.cpu().numpy(), ray_directions.cpu().numpy())
        ]

        # get all hit idx
        hit_idx = [idx for idx, single_hit in enumerate(hits) if single_hit["hit"]]

        if len(hit_idx) == 0:
            raise ValueError("No hits found")

        # hit positions
        hit_positions = torch.zeros_like(ray_starts).fill_(float("inf"))
        hit_positions[hit_idx] = torch.tensor([single_hit["position"] for single_hit in hits if single_hit["hit"]]).to(
            ray_starts.device
        )

        # get distance
        if return_distance:
            ray_distance = torch.zeros(ray_starts.shape[0], device=ray_starts.device).fill_(float("inf"))
            ray_distance[hit_idx] = torch.tensor(
                [single_hit["distance"] for single_hit in hits if single_hit["hit"]]
            ).to(ray_starts.device)
        else:
            ray_distance = None

        # get normal
        if return_normal:
            ray_normal = torch.zeros_like(ray_starts).fill_(float("inf"))
            ray_normal[hit_idx] = torch.tensor([single_hit["normal"] for single_hit in hits if single_hit["hit"]])
        else:
            ray_normal = None

        # get class
        if return_class:
            ray_class = [
                (get_semantics(prims_utils.get_prim_at_path(single_hit["collision"])) if single_hit["hit"] else None)
                for single_hit in hits
            ]
            # extract semantic classes with default values
            ray_class = [
                semantic_info["Semantics"][1] if semantic_info is not None and "Semantics" in semantic_info else None
                for semantic_info in ray_class
            ]
        else:
            ray_class = None

        return hit_positions, ray_distance, ray_normal, ray_class


class TerrainAnalysisSingleton(TerrainAnalysis):
    """Singleton class for terrain analysis.

    This class is a singleton and can only be instantiated once. Useful for a single terrain where terrain analysis
    only needs to be done once and then can be used by multiple modules.
    """

    _instance = None
    _terrain_analysis_initialized = False

    cfg: TerrainAnalysisSingletonCfg
    """The configuration parameters."""

    def __init__(self, cfg: TerrainAnalysisSingletonCfg, scene: InteractiveScene):
        if TerrainAnalysisSingleton._terrain_analysis_initialized:
            return
        TerrainAnalysisSingleton._terrain_analysis_initialized = True
        super().__init__(cfg, scene)

    def __new__(cls, *args, **kwargs) -> TerrainAnalysisSingleton:
        """Makes the class a singleton.

        Returns:
            TerrainAnalysisSingleton: The instance of the terrain analysis.
        """
        if TerrainAnalysisSingleton._instance is None:
            TerrainAnalysisSingleton._instance = super().__new__(cls)
        else:
            omni.log.info("Terrain Analysis is defined already, returning the previously defined one")
        return TerrainAnalysisSingleton._instance

    def __del__(self):
        super().__del__()
        TerrainAnalysisSingleton._instance = None

    @classmethod
    def instance(cls):
        """Get the instance of the class, if it was instantiated before

        Returns:
            TerrainAnalysisSingleton: TerrainAnalysisSingleton object or None

        Example:

        .. code-block:: python

            >>> # given that the class has already been instantiated before
            >>> terrain_analysis = TerrainAnalysisSingleton.instance()
            >>> terrain_analysis
            <nav_collectors.terrain_analysis.terrain_analysis.TerrainAnalysisSingleton object at 0x...>
        """
        return cls._instance
