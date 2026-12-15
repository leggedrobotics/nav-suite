# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the ray-cast sensor."""

from __future__ import annotations

from collections.abc import Callable

from isaaclab.sensors.ray_caster.patterns.patterns_cfg import PatternBaseCfg
from isaaclab.utils import configclass

from . import patterns


@configclass
class FootScanPatternCfg(PatternBaseCfg):

    func: Callable = patterns.foot_scan_pattern

    radii: tuple[float, ...] = (0.08, 0.16, 0.26, 0.36, 0.48)
    num_points: tuple[int, ...] = (6, 8, 10, 12, 16)
    direction: tuple = (0.0, 0.0, -1.0)
    mean: float = 0.05
    std: float = 0.1
