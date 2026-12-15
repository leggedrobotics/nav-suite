# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import patterns_cfg


def foot_scan_pattern(cfg: patterns_cfg.FootScanPatternCfg, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The foot scan pattern for ray casting.

    The scan pattern consists of multiple circular patterns around the foot.

    Args:
        cfg: The config for the pattern.
        device: The device

    Returns:
        ray_starts: The starting positions of the rays
        ray_directions: The ray directions
    """
    pattern = []
    for i, r in enumerate(cfg.radii):
        for j in range(cfg.num_points[i]):
            angle = 2.0 * math.pi * j / cfg.num_points[i]
            x = r * math.cos(angle)
            y = r * math.sin(angle)
            z = 0.0
            pattern.append([x, y, z])
    ray_starts = torch.tensor(pattern, dtype=torch.float).to(device)

    ray_directions = torch.zeros_like(ray_starts)
    ray_directions[..., :] = torch.tensor(list(cfg.direction), device=device)
    return ray_starts, ray_directions
