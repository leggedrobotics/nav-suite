# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import MISSING

from isaaclab.utils import configclass

from ..terrain_analysis import TerrainAnalysisCfg, TerrainAnalysisSingletonCfg
from .sensors.base_cfg import SensorBaseCfg


@configclass
class SensorDataSamplingCfg:
    """Configuration for the sensor data sampling."""

    ###
    # Sensor Configuration
    ###
    sensor_data_handlers: list[SensorBaseCfg] = MISSING
    """List of sensor data handlers that include the logic of how the sensor data is treated."""

    ###
    # Sampling Configuration
    ###
    terrain_analysis: TerrainAnalysisCfg | TerrainAnalysisSingletonCfg = TerrainAnalysisCfg(raycaster_sensor="camera_0")
    """Name of the camera object in the scene definition used for the terrain analysis."""

    construct_graph: bool = True
    """Whether to construct the terrain analysis graph after point sampling. Default is True.

    The graph brings additional point and edge filtering which can be useful for data collection but will increase
    the sampling time, especially for large sampling numbers. Furthermore, the z-angle is determined based on the point
    neighbors which can be useful for image sampling. If set to False, the z-angle is randomly sampled between -pi and
    pi."""

    sample_points: int = 10000
    """Number of random points to sample."""

    x_angle_range: tuple[float, float] = (-2.5, 2.5)
    y_angle_range: tuple[float, float] = (-2, 5)  # negative angle means in isaac convention: look down
    """Range of the x and y angle of the sensor (in degrees), will be randomly selected according to a uniform distribution"""

    height: float = 0.5
    """Height to use for the random points."""

    height_randomization: tuple[float, float] | None = None
    """Range of the height randomization to apply to the sampled points."""

    sliced_sampling: tuple[float, float] | None = None
    """Sliced sampling of the sample points. If None, no slicing is applied.

    If a tuple is provided, the points will be sampled in slices of the given width and length. That means, the terrain
    will be split into slices and for each slice, the number of sample points as given to the
    :func:`nav_suite.collectors.sensor_data_sampling.SensorDataSampling.sample_sensor_data` method is generated.
    """

    ###
    # Saving Configuration
    ###
    save_path: str | None = None
    """Directory to save the sensor data samples.

    If None, the directory is the same as the one of the obj file. Default is None."""

    # debug
    debug_viz: bool = True
    """Whether to visualize the sampled points and orientations."""
