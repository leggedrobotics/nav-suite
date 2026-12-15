# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch


def lin_interp(start_step: int, end_step: int, start_val: float, end_val: float, current_step: int) -> float:
    """Linearly interpolate a parameter between two values.

    Args:
        start_step: The step at which the parameter starts.
        end_step: The step at which the parameter ends.
        start_val: The parameter value at the start.
        end_val: The parameter value at the end.
        current_step: The current step.

    Returns:
        The interpolated parameter value.
    """
    num_steps = end_step - start_step
    new_value = (
        start_val
        + (min(end_step - start_step, max(0.0, current_step - start_step))) * (end_val - start_val) / num_steps
    )

    return new_value


def row_hash(x: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
    """Hash a row-wise tensor"""
    base = 1000003
    if isinstance(x, torch.Tensor):
        return (x * base ** torch.arange(x.size(1), device=x.device)).sum(dim=1)
    elif isinstance(x, np.ndarray):
        return (x * base ** np.arange(x.shape[1])).sum(axis=1)
    else:
        raise ValueError(f"Unsupported type: {type(x)}")


@torch.jit.script
def vec_to_quat(v: torch.Tensor) -> torch.Tensor:
    """
    Converts a unit vector to a quaternion representing the rotation from the X-axis to the vector v.

    Args:
        v (torch.Tensor): A tensor of shape (..., 3) representing the unit vectors.

    Returns:
        torch.Tensor: A tensor of shape (..., 4) representing the quaternions.
    """
    # Ensure v is a unit vector
    norm_v = v / torch.clamp(torch.norm(v, dim=-1, keepdim=True), min=1e-8)

    # Reference vector (X-axis)
    a = torch.tensor([1.0, 0.0, 0.0], device=norm_v.device, dtype=norm_v.dtype).expand_as(norm_v)

    # Compute dot and cross products
    dot = torch.sum(a * norm_v, dim=-1, keepdim=True)
    w = torch.cross(a, norm_v, dim=-1)

    # Compute quaternion components
    s = torch.sqrt((1.0 + dot) * 0.5).clamp(min=1e-8)  # Avoid division by zero
    q = torch.cat([s, w / (2.0 * s)], dim=-1)

    # Handle edge case when dot == -1 (vectors are opposite)
    mask = (dot < -0.999999).squeeze(-1)
    if mask.any():
        # Choose an arbitrary orthogonal vector
        orthogonal = torch.cross(
            a[mask],
            torch.tensor([0.0, 1.0, 0.0], device=norm_v.device, dtype=norm_v.dtype).expand_as(a[mask]),
            dim=-1,
        )
        orthogonal = orthogonal / torch.norm(orthogonal, dim=-1, keepdim=True)
        q[mask] = torch.cat([torch.zeros_like(s[mask]), orthogonal], dim=-1)

    # Normalize the quaternion
    q = q / torch.norm(q, dim=-1, keepdim=True)
    return q
