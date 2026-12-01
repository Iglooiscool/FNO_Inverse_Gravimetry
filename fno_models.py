"""FNO construction and Task 3 boundary-signal transformations."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from neuralop.models import FNO


def build_fno(n_modes: int = 16, hidden_channels: int = 64, n_layers: int = 4) -> FNO:
    """Build the 2D FNO specified for the gravimetry task."""

    return FNO(n_modes=(n_modes, n_modes), hidden_channels=hidden_channels, in_channels=2, out_channels=1, n_layers=n_layers)


def to_fno_input_broadcast(gradients: torch.Tensor, grid_size: int = 32) -> torch.Tensor:
    """Broadcast real and imaginary boundary signals along complementary grid axes."""

    measurement_points = gradients.shape[1] // 2
    values = gradients.reshape(gradients.shape[0], 2, measurement_points)
    values = functional.interpolate(values, size=grid_size, mode="linear", align_corners=True)
    real_grid = values[:, 0].unsqueeze(1).expand(-1, grid_size, -1)
    imaginary_grid = values[:, 1].unsqueeze(2).expand(-1, -1, grid_size)
    return torch.stack((real_grid, imaginary_grid), dim=1)


def to_fno_input_polar(gradients: torch.Tensor, grid_size: int = 32, angular_samples: int = 64) -> torch.Tensor:
    """Map interpolated boundary values to Cartesian pixels by their polar angle."""

    measurement_points = gradients.shape[1] // 2
    values = gradients.reshape(gradients.shape[0], 2, measurement_points)
    boundary = functional.interpolate(values, size=angular_samples, mode="linear", align_corners=True)
    axis = torch.linspace(-1.0, 1.0, grid_size, device=gradients.device, dtype=gradients.dtype)
    grid_x, grid_y = torch.meshgrid(axis, axis, indexing="xy")
    angles = torch.remainder(torch.atan2(grid_y, grid_x), 2.0 * torch.pi)
    angle_indices = (angles / (2.0 * torch.pi) * (angular_samples - 1)).long().reshape(-1)
    return boundary[:, :, angle_indices].reshape(gradients.shape[0], 2, grid_size, grid_size)


def to_fno_output(masks: torch.Tensor) -> torch.Tensor:
    """Add the FNO channel axis to binary mask targets."""

    return masks.unsqueeze(1).float()
