# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, CUBOID_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.markers.visualization_markers import VisualizationMarkersCfg

from nav_tasks.utils.maths import vec_to_quat

CYLINDER_MARKER_CFG = VisualizationMarkersCfg(
    markers={
        "cylinder": sim_utils.CylinderCfg(
            radius=1,
            height=1,
            axis="X",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
        ),
    }
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .goal_command_base_cfg import GoalCommandBaseCfg


class GoalCommandBaseTerm(CommandTerm):
    r"""Base class for goal commands.

    This class is used to define the common visualization features for goal commands.
    """

    cfg: GoalCommandBaseCfg
    """Configuration for the command."""

    def __init__(self, cfg: GoalCommandBaseCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        # -- robot
        self.robot: Articulation = env.scene[cfg.asset_name]

        # -- goal commands: (x, y, z)
        self.pos_command_w = torch.zeros(self.num_envs, 3, device=self.device)

    def envs_to_teleport(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Envs that :func:`nav_tasks.mdp.reset_robot_position` with ``deterministic=True`` moves to their spawn.

        All given envs by default; a command that keeps some envs in place (e.g. after a reached goal) overrides it.
        """
        return env_ids

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Set the debug visualization for the command.

        Args:
            debug_vis (bool): Whether to enable debug visualization.
        """
        # create markers if necessary for the first time
        # for each marker type check that the correct command properties exist eg. need spawn position for spawn marker
        if debug_vis:
            if not hasattr(self, "box_goal_visualizer"):
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/position_goal"
                marker_cfg.markers["cuboid"].size = (0.3, 0.3, 0.3)
                marker_cfg.markers["cuboid"].visual_material.diffuse_color = (1.0, 0.15, 0.0)
                marker_cfg.markers["cuboid"].visual_material.roughness = 0.7
                marker_cfg.markers["cuboid"].visual_material.metallic = 1.0
                self.box_goal_visualizer = VisualizationMarkers(marker_cfg)
                self.box_goal_visualizer.set_visibility(True)
            if self.cfg.vis_line and not hasattr(self, "line_to_goal_visualiser"):
                marker_cfg = CYLINDER_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/line_to_goal"
                marker_cfg.markers["cylinder"].height = 1
                marker_cfg.markers["cylinder"].radius = 0.05
                self.line_to_goal_visualiser = VisualizationMarkers(marker_cfg)
                self.line_to_goal_visualiser.set_visibility(True)
            if self.cfg.vis_heading and not hasattr(self, "heading_goal_visualizer"):
                # -- goal
                marker_cfg = GREEN_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/heading_goal"
                marker_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
                self.heading_goal_visualizer = VisualizationMarkers(marker_cfg)
                # -- current
                marker_cfg = BLUE_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/heading_current"
                marker_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
                self.heading_visualizer = VisualizationMarkers(marker_cfg)
        else:
            if hasattr(self, "box_goal_visualizer"):
                self.box_goal_visualizer.set_visibility(False)
            if self.cfg.vis_line and hasattr(self, "line_to_goal_visualiser"):
                self.line_to_goal_visualiser.set_visibility(False)
            if self.cfg.vis_heading and hasattr(self, "heading_goal_visualizer"):
                self.heading_goal_visualizer.set_visibility(False)
                self.heading_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event, env_ids: Sequence[int] | None = None):
        """Callback function for the debug visualization."""
        if env_ids is None:
            env_ids = slice(None)

        # update goal marker if it exists
        self.box_goal_visualizer.visualize(self.pos_command_w[env_ids])

        if self.cfg.vis_line:
            # update the line marker
            # calculate the difference vector between the robot root position and the goal position
            difference = self.pos_command_w - self.robot.data.body_pos_w[:, 0, :3]
            # calculate the scale of the arrow (Mx3)
            difference_norm = torch.norm(difference, dim=1)
            # translate half of the length along difference axis; out of place: body_pos_w is a view of the
            # articulation's cached pose buffer (and an inference tensor when the caller steps in inference mode)
            translations = self.robot.data.body_pos_w[:, 0, :3] + difference / 2
            # scale along x axis
            scales = torch.vstack(
                [difference_norm, torch.ones_like(difference_norm), torch.ones_like(difference_norm)]
            ).T
            # convert the difference vector to a quaternion
            difference = torch.nn.functional.normalize(difference, dim=1)
            x_vec = torch.tensor([1, 0, 0]).float().to(self.pos_command_w.device)
            angle = -torch.acos(difference @ x_vec)
            axis = torch.linalg.cross(difference, x_vec.expand_as(difference))
            quat = math_utils.quat_from_angle_axis(angle, axis)

            # apply transforms
            self.line_to_goal_visualiser.visualize(
                translations=translations[env_ids], scales=scales[env_ids], orientations=quat[env_ids]
            )

        if self.cfg.vis_heading:
            # -- resolve the scales and quaternions
            vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_velocity_to_goal_arrow(self.command[:, :3])
            vel_arrow_scale, vel_arrow_quat = self._resolve_velocity_to_arrow(
                self.robot.data.root_lin_vel_b, remove_z=True
            )
            # display markers
            base_pos_w = self.robot.data.root_pos_w.clone()
            base_pos_w[:, 2] += self.cfg.vis_heading_height
            self.heading_goal_visualizer.visualize(
                base_pos_w[env_ids], vel_des_arrow_quat[env_ids], vel_des_arrow_scale[env_ids]
            )
            self.heading_visualizer.visualize(base_pos_w[env_ids], vel_arrow_quat[env_ids], vel_arrow_scale[env_ids])

    def _resolve_velocity_to_goal_arrow(self, velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the XY base velocity command to arrow direction rotation."""
        # obtain default scale of the marker
        default_scale = self.heading_goal_visualizer.cfg.markers["arrow"].scale

        # arrow-scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(velocity, dim=1) * 3.0
        arrow_quat = vec_to_quat(velocity)
        # convert quaternion to world frame using the , pitch and roll of the robot
        full_quat = self.robot.data.root_quat_w
        # q_yaw = yaw_quat(self.robot.data.root_quat_w)
        arrow_quat = math_utils.quat_mul(full_quat, arrow_quat)

        return arrow_scale, arrow_quat

    def _resolve_velocity_to_arrow(
        self, velocity: torch.Tensor, remove_z: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the XY base velocity command to arrow direction rotation."""
        # obtain default scale of the marker
        default_scale = self.heading_visualizer.cfg.markers["arrow"].scale
        if remove_z:
            velocity = velocity.clone()
            velocity[:, 2] = 0.0
        # arrow-scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(velocity, dim=1) * 3.0
        arrow_quat = vec_to_quat(velocity)
        # convert quaternion to world frame using the yaw of the robot
        q_yaw = math_utils.yaw_quat(self.robot.data.root_quat_w)
        arrow_quat = math_utils.quat_mul(q_yaw, arrow_quat)

        return arrow_scale, arrow_quat
