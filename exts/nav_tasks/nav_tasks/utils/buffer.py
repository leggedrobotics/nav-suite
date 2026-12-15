# Copyright (c) 2025-2026, The Nav-Suite Project Developers (https://github.com/leggedrobotics/nav-suite/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from collections import deque

from .maths import row_hash


class RollingBuffer:
    def __init__(self, num_envs, device, buffer_size=5):
        self.num_envs = num_envs
        self.buffer_size = buffer_size
        self.device = device
        self.buffer = torch.full((num_envs, buffer_size), -1.0, device=self.device, dtype=torch.float)
        self.current_index = torch.zeros(num_envs, dtype=torch.long, device=self.device)

    def add(self, results, env_ids):
        """
        Add new results to the buffer for specific environments.

        Args:
        results (torch.Tensor): A boolean tensor of shape (len(env_ids),) where True
                                indicates a successful task attempt.
        env_ids (torch.Tensor): A tensor of environment IDs to update.
        """
        indices = self.current_index[env_ids] % self.buffer_size
        self.buffer[env_ids, indices] = results[env_ids]
        self.current_index[env_ids] += 1
        # self.current_index.clamp_(max=1e7)  # Avoid overflow issues

    def clear(self, env_ids):
        """
        Clear the buffer for specified environments.

        Args:
        env_ids (torch.Tensor): A tensor of environment IDs to clear.
        """
        self.buffer[env_ids] = -1.0
        self.current_index[env_ids] = 0

    def get_success_rate(self):
        """
        Calculate the success rate for each environment based on the last 5 attempts.

        Returns:
        torch.Tensor: A tensor of shape (num_envs,) containing the success rates.
        """
        # Calculate the number of valid entries (ignoring -1 values)
        valid_entries = (self.buffer >= 0).sum(dim=1).clamp(min=1)  # Avoid division by zero by clamping to at least 1

        # Calculate the success count for entries > 0
        success_count = (self.buffer > 0).sum(dim=1)

        # Calculate the success rate
        success_rate = success_count.float() / valid_entries.float()

        return success_rate

    def get_success_rate_mean(self):
        """
        Calculate the mean success rate across all environments.

        Returns:
        float: The mean success rate.
        """
        return self.get_success_rate().mean().item()

    def get_mean_value(self):
        """
        Calculate the mean value across all environments.

        Returns:
        float: The mean value.
        """
        return self.buffer[self.buffer > 0].mean().item()

    def is_full(self):
        """
        Check if the buffer is full for all environments.

        Returns:
        torch.Tensor: A boolean tensor of shape (num_envs,) indicating if each
                      environment's buffer is full.
        """
        return self.current_index >= self.buffer_size


class SamplesRollingBuffer:
    """Sampling Rolling Buffer"""

    def __init__(self, num_samples: int, sample_shape: tuple[int], device: str, success_metric_window: int = 1000):
        self.num_samples = num_samples
        self.sample_shape = sample_shape
        self.device = device

        # create empty sample buffer
        self.buffer = torch.zeros(num_samples, *sample_shape, device=self.device)
        self.buffer_sim_step = torch.zeros(num_samples, device=self.device, dtype=torch.long)
        # current fill idx
        self.fill_idx = 0

        # create buffers for internal variables
        self._decision_mask = torch.zeros(num_samples, device=self.device, dtype=torch.bool)

        # rolling window of metrics (1=success, 0=failure) of the samples
        self.metric_window = success_metric_window
        self._recent_outcomes = deque(maxlen=success_metric_window)

    @property
    def success_rate(self) -> float:
        """Moving average success rate over last `metric_window` events"""
        if len(self._recent_outcomes) == 0:
            return 0.0
        return sum(self._recent_outcomes) / len(self._recent_outcomes)

    def add(self, samples: torch.Tensor, sim_step: int):
        """Add samples to the buffer"""
        # 1) Compute hashes
        hash_samples = row_hash(samples)
        hash_buffer = row_hash(self.buffer)

        # 2) Find duplicates
        _, idx_dups, idx_dups_buffer = np.intersect1d(
            hash_buffer.cpu().numpy(), hash_samples.cpu().numpy(), return_indices=True
        )

        # 3) Keep only new samples
        mask = torch.ones(samples.size(0), dtype=torch.bool, device=self.device)
        if len(idx_dups) > 0:
            # Confirm true duplicates to avoid hash collisions
            hash_match_mask = hash_samples[:, None] == hash_buffer[None, :]
            exact_match = (samples[:, None, :] == self.buffer[None, :, :]).all(-1)
            duplicates = (hash_match_mask & exact_match).any(dim=1)
            mask &= ~duplicates

            # check based on sim step if duplicate due to multiple termination condition by comparing occurred sim step
            num_duplicates_different_sim_step = int((self.buffer_sim_step[idx_dups_buffer] != sim_step).sum().item())
            if num_duplicates_different_sim_step > 0:
                # record failures of duplicates
                self._recent_outcomes.extend([0] * num_duplicates_different_sim_step)  # 0 = failure

        if not mask.any():
            return  # nothing to add

        samples = samples[mask]

        # 4) Roll tensor
        self.buffer = self.buffer.roll(samples.shape[0], dims=0)
        self.buffer_sim_step = self.buffer_sim_step.roll(samples.shape[0], dims=0)
        # 5) add new samples
        self.buffer[: samples.shape[0]] = samples.to(self.device)
        self.buffer_sim_step[: samples.shape[0]] = torch.full((samples.shape[0],), sim_step, device=self.device)
        # 6) update fill idx
        self.fill_idx = min(self.num_samples, self.fill_idx + samples.shape[0])

    def remove(self, samples: torch.Tensor):
        """Remove samples from the buffer"""
        # 1) Compute hashes
        samples = samples.to(self.device)
        hash_samples = row_hash(samples)
        hash_buffer = row_hash(self.buffer)

        # 2) Sort and search
        sorted_hashB, idxB = torch.sort(hash_buffer)
        pos = torch.searchsorted(sorted_hashB, hash_samples)
        # -- Clamp to valid range (avoid OOB)
        pos = torch.clamp(pos, 0, len(sorted_hashB) - 1)

        # 3) Candidate matches (based on hash)
        candidate_idx = idxB[pos]
        # -- Verify equality row-wise (to avoid hash collision or missing entries)
        is_valid = (self.buffer[candidate_idx] == samples).all(dim=1)
        # -- Keep only confirmed matches
        valid_idx = candidate_idx[is_valid]

        if len(valid_idx) == 0:
            return

        # 4) Count and record successes
        num_removed = len(valid_idx)
        self._recent_outcomes.extend([1] * num_removed)  # 1 = success

        # 5) create a mask to remove
        self._decision_mask.fill_(True)
        self._decision_mask[valid_idx] = False

        # 6) remove samples from buffer and add zeros
        self.buffer = torch.cat(
            [self.buffer[self._decision_mask], torch.zeros(len(valid_idx), *self.sample_shape, device=self.device)],
            dim=0,
        )
        self.buffer_sim_step = torch.cat(
            [self.buffer_sim_step[self._decision_mask], torch.zeros(len(valid_idx), device=self.device)], dim=0
        )

        # 7) reduce fill idx
        self.fill_idx = max(0, self.fill_idx - len(valid_idx))
