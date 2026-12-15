# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import cv2
import inspect
import numpy as np
import open3d as o3d
import os
import time
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import omni.log
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import Camera, RayCasterCamera
from isaaclab.sim import SimulationContext
from isaaclab.utils import noise

from .base import ManagerBasedEnvDummy, SensorBase

if TYPE_CHECKING:
    from .camera_cfg import CameraSensorCfg


class CameraSensor(SensorBase):
    """Camera sensor.

    The resulting folder structure is as follows:

    ``` graphql
    cfg.data_dir
    ├── camera_poses.txt                    # format: x y z qw qx qy qz
    ├── cfg.cameras.keys[0]                 # required
    |   ├── intrinsics.txt                  # K-matrix (3x3)
    |   ├── annotator_0                     # first annotator in the dict of the first camera
    |   |   ├── xxxx.png                    # images saved with 4 digits, e.g. 0000.png
    |   ├── annotator_1                     # second annotator in the dict of the first camera (optional)
    |   |   ├── xxxx.png                    # images saved with 4 digits, e.g. 0000.png
    ├── cfg.cameras.keys[1]                 # optional
    |   ├── intrinsics.txt                  # K-matrix (3x3)
    |   ├── annotator_0                     # first annotator in the dict of the second camera
    |   |   ├── xxxx.png                    # images saved with 4 digits, e.g. 0000.png
    |   ├── annotator_1                     # second annotator in the dict of the second camera (optional)
    |   |   ├── xxxx.png                    # images saved with 4 digits, e.g. 0000.png
    ```

    """

    cfg: CameraSensorCfg

    def __init__(self, cfg: CameraSensorCfg, scene: InteractiveScene):
        super().__init__(cfg, scene)

        # get sim context
        self.sim = SimulationContext.instance()

        self.camera_names_list = []
        term_number = 0
        if self.cfg.cameras is not None:
            # update camera names list
            self.camera_names_list.extend(self.cfg.cameras.keys())

            # number of different images / obs terms to render
            term_number += len(self.cfg.cameras)

        if self.cfg.obs_term_cfg is not None:
            # init dummy env
            self._env = ManagerBasedEnvDummy(self.scene)

            if not isinstance(self.cfg.obs_term_cfg, list):
                self.cfg.obs_term_cfg = [self.cfg.obs_term_cfg]

            # check if the camera name is provided for each observation term
            if isinstance(self.cfg.obs_term_camera_name, list):
                assert len(self.cfg.obs_term_camera_name) == len(self.cfg.obs_term_cfg)
                self.obs_term_camera_name_list = self.cfg.obs_term_camera_name
                self.camera_names_list.extend(self.cfg.obs_term_camera_name)
            elif isinstance(self.cfg.obs_term_camera_name, str):
                self.obs_term_camera_name_list = [self.cfg.obs_term_camera_name] * len(self.cfg.obs_term_cfg)
                self.camera_names_list.extend([self.cfg.obs_term_camera_name])
            elif self.cfg.obs_term_camera_name is None:
                self.obs_term_camera_name_list = []
            else:
                raise ValueError(f"Invalid type for cfg.obs_term_camera_name: {type(self.cfg.obs_term_camera_name)}")

            # initialize the term if it is a class
            for term_idx, term_cfg in enumerate(self.cfg.obs_term_cfg):
                if inspect.isclass(term_cfg.func):
                    omni.log.info(f"Initializing term '{term_cfg.func.__name__}'.")
                    term_cfg.func = term_cfg.func(cfg=term_cfg, env=self._env)

                # update camera names list
                if self.cfg.obs_term_camera_name is None:
                    assert hasattr(term_cfg, "sensor_cfg") or (
                        hasattr(term_cfg, "params") and "sensor_cfg" in term_cfg.params
                    ), (
                        "sensor_cfg not found in the observation term configuration, please provide a camera name as"
                        f" attr `obs_term_camera_name`. Current term_cfg: {term_cfg}"
                    )
                    if hasattr(term_cfg, "sensor_cfg"):
                        assert isinstance(term_cfg.sensor_cfg.name, str), (
                            f"sensor_cfg.name is not a string (instead: {type(term_cfg.sensor_cfg.name)} with value"
                            f" {term_cfg.sensor_cfg.name}), please provide a camera name"
                        )
                        self.camera_names_list.append(term_cfg.sensor_cfg.name)
                        self.obs_term_camera_name_list.append(term_cfg.sensor_cfg.name)
                    elif hasattr(term_cfg, "params") and "sensor_cfg" in term_cfg.params:
                        assert isinstance(term_cfg.params["sensor_cfg"].name, str), (
                            f"sensor_cfg.name is not a string (instead: {type(term_cfg.params['sensor_cfg'].name)} with"
                            f" value {term_cfg.params['sensor_cfg'].name}), please provide a camera name"
                        )
                        self.camera_names_list.append(term_cfg.params["sensor_cfg"].name)
                        self.obs_term_camera_name_list.append(term_cfg.params["sensor_cfg"].name)
                    else:
                        raise ValueError(f"Invalid sensor_cfg in the observation term configuration: {term_cfg}")

            # update term number
            term_number += len(self.cfg.obs_term_cfg)

        # init buffer for point cloud
        if self.cfg.generate_point_cloud:
            self._pcd_points = []
        # init image index buffer
        self._term_idx = [0] * term_number
        # init time buffer
        self._used_time = 0.0

    def pre_collection(self, samples: torch.Tensor, filedir: str):
        filedir = os.path.join(filedir, "images")
        if self.cfg.cameras is not None:
            # create directory for images
            for cam, annotator in self.cfg.cameras.items():
                [os.makedirs(os.path.join(filedir, cam, curr_annotator), exist_ok=True) for curr_annotator in annotator]

            # save camera configurations
            omni.log.info(f"Saving camera configurations to {filedir}.")
            for cam in self.cfg.cameras.keys():
                # perform render updates to fill buffers if usd cameras are used
                if isinstance(self.scene.sensors[cam], Camera):
                    for _ in range(5):
                        self.sim.render()
                os.makedirs(os.path.join(filedir, cam), exist_ok=True)
                np.savetxt(
                    os.path.join(filedir, cam, "intrinsics.txt"),
                    self.scene.sensors[cam].data.intrinsic_matrices[0].cpu().numpy(),
                    delimiter=",",
                )

        if self.cfg.obs_term_cfg is not None:
            # make sure the new output directory exists
            for obs_term_idx, obs_term_cfg in enumerate(self.cfg.obs_term_cfg):
                os.makedirs(
                    os.path.join(filedir, self.obs_term_camera_name_list[obs_term_idx], obs_term_cfg.func.__name__),
                    exist_ok=True,
                )

        # init a filter samples object
        self._sample_filter = torch.zeros(samples.shape[0], dtype=torch.bool, device=self.scene.device)

        # save the initial camera offsets
        if self.cfg.apply_original_offset:
            self._camera_pos_offset = {}
            self._camera_quat_offset = {}
            for cam in self.camera_names_list:
                self._camera_pos_offset[cam] = self.scene.sensors[cam]._offset_pos.clone()
                self._camera_quat_offset[cam] = self.scene.sensors[cam]._offset_quat.clone()

    def post_collection(self, samples: torch.Tensor, filedir: str):
        # Save the complete point cloud as PLY
        if self.cfg.generate_point_cloud and len(self._pcd_points) > 0:
            pcd_points = np.concatenate(self._pcd_points, axis=0)
            print(f"Generating point cloud from {len(pcd_points)} points.")
            if self.cfg.downsample_point_cloud_voxel_size is not None:
                pcd_points = (
                    np.unique((pcd_points // self.cfg.downsample_point_cloud_voxel_size).astype(np.int32), axis=0)
                    * self.cfg.downsample_point_cloud_voxel_size
                )

            ply_filename = os.path.join(filedir, "images", "point_cloud.ply")
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pcd_points)
            assert o3d.io.write_point_cloud(ply_filename, pcd)
            omni.log.info(f"Saved complete point cloud to {ply_filename}.")

        # save camera poses
        # TODO: check that this updates the samples in the SensorDataSampling object
        samples = samples[~self._sample_filter]
        np.savetxt(os.path.join(filedir, "images", "camera_poses.txt"), samples.cpu().numpy(), delimiter=",")

    ###
    # Executed logic around the simulation update
    #
    # pre_sim_update
    # scene.write_data_to_sim()
    # post_sim_update
    #
    ###

    def pre_sim_update(self, positions: torch.Tensor, orientations: torch.Tensor, env_ids: torch.Tensor):
        # set camera positions
        for cam in self.camera_names_list:
            if self.cfg.apply_original_offset:
                # apply original offset to the new positions
                pos_w = positions + math_utils.quat_apply(orientations, self._camera_pos_offset[cam][env_ids])
                quat_w = math_utils.quat_mul(orientations, self._camera_quat_offset[cam][env_ids])

            self.scene.sensors[cam].set_world_poses(
                positions=pos_w,
                orientations=quat_w,
                env_ids=env_ids,
                convention="world",
            )

    def post_sim_update(
        self,
        samples_idx: torch.Tensor,
        env_ids: torch.Tensor,
        filedir: str,
        slice_bounding_box: tuple[float, float, float, float] | None = None,
    ):
        # start time
        start_time = time.time()

        # collect the output
        image_data = {}
        if self.cfg.cameras is not None:
            for cam_idx, curr_cam_annotator in enumerate(self.cfg.cameras.items()):
                cam, annotator = curr_cam_annotator

                for curr_annotator in annotator:
                    image_data[(cam, curr_annotator)] = self.scene.sensors[cam].data.output[curr_annotator]

        if self.cfg.obs_term_cfg is not None:
            for obs_term_idx, obs_term_cfg in enumerate(self.cfg.obs_term_cfg):
                # get the mdp output
                curr_output = obs_term_cfg.func(self._env, **obs_term_cfg.params)

                # apply post-processing
                if obs_term_cfg.modifiers is not None:
                    for modifier in obs_term_cfg.modifiers:
                        curr_output = modifier.func(curr_output, **modifier.params)
                if isinstance(obs_term_cfg.noise, noise.NoiseCfg):
                    curr_output = obs_term_cfg.noise.func(curr_output, obs_term_cfg.noise)
                elif isinstance(obs_term_cfg.noise, noise.NoiseModelCfg) and obs_term_cfg.noise.func is not None:
                    curr_output = obs_term_cfg.noise.func(curr_output)
                if obs_term_cfg.clip:
                    curr_output = curr_output.clip_(min=obs_term_cfg.clip[0], max=obs_term_cfg.clip[1])
                if obs_term_cfg.scale is not None:
                    curr_output = curr_output.mul_(obs_term_cfg.scale)

                # save the output for the current function
                image_data[(self.obs_term_camera_name_list[obs_term_idx], obs_term_cfg.func.__name__)] = curr_output

        # check validaty of the image data
        image_filter = self.check_image_validity(image_data)
        self._sample_filter[samples_idx] = image_filter[env_ids]

        # image modifiers
        image_data = self.modify_images(image_data)

        # render
        for term_idx, (cam, annotator) in enumerate(image_data.keys()):

            # save images
            for idx in range(samples_idx.shape[0]):
                if image_filter[idx]:
                    continue

                # semantic segmentation or RGB
                if (
                    image_data[(cam, annotator)].shape[-1] == 3
                    or image_data[(cam, annotator)].shape[-1] == 4
                    or image_data[(cam, annotator)].shape[1] == 3
                    or image_data[(cam, annotator)].shape[1] == 4
                ):
                    assert cv2.imwrite(
                        os.path.join(filedir, "images", cam, annotator, self._image_filename(term_idx, ".png")),
                        cv2.cvtColor(
                            image_data[(cam, annotator)][idx].cpu().numpy().astype(np.uint8),
                            cv2.COLOR_RGB2BGR,
                        ),
                    )
                # depth
                else:
                    depth_image = image_data[(cam, annotator)][idx]

                    if self.cfg.save_depth_npy:
                        np.save(
                            os.path.join(filedir, "images", cam, annotator, self._image_filename(term_idx, ".npy")),
                            depth_image.cpu().numpy(),
                        )

                    if len(depth_image.shape) == 3:
                        depth_image = depth_image.squeeze()
                    depth_image_np = depth_image.cpu().numpy()
                    png_path = os.path.join(filedir, "images", cam, annotator, self._image_filename(term_idx, ".png"))
                    if self.cfg.depth_format == "float32_rgba_png":
                        # bit-pack raw float32 depth into a 4-channel uint8 image, matching TartanGround's
                        # on-disk depth encoding (decoded downstream via `depth_rgba.view("<f4")`)
                        depth_rgba = depth_image_np.astype("<f4").reshape(*depth_image_np.shape, 1).view(np.uint8)
                        assert cv2.imwrite(png_path, depth_rgba)
                    else:
                        assert cv2.imwrite(png_path, np.uint16(depth_image_np * self.cfg.depth_scale))

                    # Check if point cloud generation is enabled
                    if self.cfg.generate_point_cloud and annotator == "distance_to_image_plane":
                        # Convert depth image to point cloud
                        intrinsics = self.scene.sensors[cam].data.intrinsic_matrices[0]
                        points = math_utils.unproject_depth(
                            depth_image, intrinsics, is_ortho=annotator == "distance_to_image_plane"
                        )
                        points = points.reshape(-1, 3)

                        # transform points to world frame
                        points = math_utils.transform_points(
                            points,
                            self.scene.sensors[cam].data.pos_w[idx],
                            self.scene.sensors[cam].data.quat_w_ros[idx],
                        )

                        # filter points that are clipped
                        if self.scene.sensors[cam].cfg.depth_clipping_behavior == "zero":
                            point_filter = depth_image > 0
                        elif self.scene.sensors[cam].cfg.depth_clipping_behavior == "max" and isinstance(
                            self.scene.sensors[cam], Camera
                        ):
                            point_filter = depth_image < self.scene.sensors[cam].cfg.spawn.clipping_range[1]
                        elif self.scene.sensors[cam].cfg.depth_clipping_behavior == "max" and isinstance(
                            self.scene.sensors[cam], RayCasterCamera
                        ):
                            point_filter = depth_image < self.scene.sensors[cam].cfg.max_distance
                        else:
                            point_filter = torch.ones_like(depth_image, dtype=torch.bool)

                        points = points[point_filter.transpose(0, 1).reshape(-1)]

                        # filter points that are outside the slice bounding box
                        # bounding box is in the format [x_max, y_max, x_min, y_min]
                        if slice_bounding_box is not None and self.cfg.slice_pc:
                            point_filter = (
                                (points[:, 0] < slice_bounding_box[0])
                                & (points[:, 0] > slice_bounding_box[2])
                                & (points[:, 1] < slice_bounding_box[1])
                                & (points[:, 1] > slice_bounding_box[3])
                            )
                            points = points[point_filter]

                        if self.cfg.downsample_point_cloud_factor is not None:
                            points = points[:: self.cfg.downsample_point_cloud_factor]
                        if self.cfg.downsample_point_cloud_voxel_size is not None:
                            points = (
                                torch.unique(
                                    (points // self.cfg.downsample_point_cloud_voxel_size).type(torch.int32),
                                    dim=0,
                                )
                                * self.cfg.downsample_point_cloud_voxel_size
                            )

                        # Append points to the complete point cloud
                        self._pcd_points.append(points.cpu().numpy())

                self._term_idx[term_idx] += 1

                if sum(self._term_idx) % 100 == 0:
                    print(
                        f"Rendered {sum(self._term_idx)} images in {(time.time() - start_time + self._used_time):.4f}s."
                    )

        # update time
        self._used_time += time.time() - start_time

    ###
    # Helper functions
    ###

    def _image_filename(self, term_idx: int, extension: str) -> str:
        """Build the filename for a saved image, applying :attr:`CameraSensorCfg.filename_prefix`."""
        return f"{self.cfg.filename_prefix}{str(self._term_idx[term_idx]).zfill(4)}{extension}"

    def check_image_validity(self, image_data: dict) -> torch.Tensor:
        """Return False for valid images."""
        return torch.zeros(self.scene.num_envs, dtype=torch.bool, device=self.scene.device)

    def modify_images(self, image_data: dict) -> dict:
        return image_data
