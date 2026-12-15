# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.configclass import configclass

from .base_cfg import SensorBaseCfg
from .camera import CameraSensor


@configclass
class CameraSensorCfg(SensorBaseCfg):
    """Camera sensor configuration."""

    class_type: type[CameraSensor] = CameraSensor
    """Class type of the sensor."""

    ###
    # Camera Configuration
    ###
    cameras: dict[str, list[str]] | None = {
        "camera_0": ["semantic_segmentation"],
        "camera_1": ["distance_to_image_plane"],
    }
    """Dict of cameras and corresponding annotators to use for the sensor data sampling."""

    depth_scale: float | None = 1000.0
    """Scaling factor for the depth values.

    Only used when :attr:`depth_format` is ``"uint16_png"``.
    """

    depth_format: Literal["uint16_png", "float32_rgba_png"] = "uint16_png"
    """Format used when saving depth ``.png`` files.

    - ``"uint16_png"``: single-channel image storing ``depth * depth_scale`` as uint16 (default).
    - ``"float32_rgba_png"``: raw float32 depth (in meters, unscaled) bit-packed into a 4-channel uint8
      image. This matches the on-disk depth format used by the TartanGround dataset, which decodes the
      PNG via ``depth_rgba.view("<f4")``. Use this to produce depth images directly compatible with
      code paths written for TartanGround.
    """

    filename_prefix: str = ""
    """Prefix prepended to every saved image filename (before the zero-padded frame index).

    Useful e.g. for the nav_encoder dataset, whose auto-discovery matches files containing a domain
    substring (like "depth") in the filename.
    """

    obs_term_cfg: list[ObservationTermCfg] | ObservationTermCfg | None = None
    """Observation term configuration.

    If provided, the output of the observation term will be saved.
    """

    obs_term_camera_name: list[str] | str | None = None
    """Name of the camera used in the observation term(s).

    If not provided, will search for a `sensor_cfg` in the observation term configuration.
    """

    ###
    # Sampling Configuration
    ###

    apply_original_offset: bool = True
    """Whether to apply the original offset to the camera to the sampled positions and orientations."""

    save_depth_npy: bool = False
    """Whether to save the depth images in addition to png images as numpy arrays.

    .. note::
        For numpy arrays, the depth values are not scaled by the attr:`depth_scale` factor.
    """

    ###
    # Point Cloud Generation
    # NOTE: only available for the `distance_to_image_plane` annotator
    ###
    generate_point_cloud: bool = True
    """Whether to generate a point cloud from the depth images."""

    downsample_point_cloud_factor: int | None = 16
    """Downsample the point cloud generated from each image by a factor.

    Useful to reduce memory usage when generating a large number of data samples.
    Moreover, for high resolution cameras, the point cloud can be very dense without points providing additional information.
    """

    downsample_point_cloud_voxel_size: float | None = 0.05
    """Voxel size to use for the downsampling of the point cloud. If None, no downsampling is applied."""

    slice_pc: bool = False
    """Whether to slice the point cloud into the same slices as the image viewpoints."""
