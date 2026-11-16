"""Cartesian and polar FNO models plus their fixed coordinate transforms."""

from __future__ import annotations

import numpy as np
import torch
from neuralop.models import FNO


def build_fno(n_modes: int = 16, hidden_channels: int = 32, n_layers: int = 4) -> FNO:
    """Build the shared 2D FNO used by both baseline representations."""

    return FNO(
        n_modes=(n_modes, n_modes),
        in_channels=5,
        out_channels=1,
        hidden_channels=hidden_channels,
        n_layers=n_layers,
        positional_embedding=None,
    )


def build_cartesian_fno(n_modes: int = 16, hidden_channels: int = 32, n_layers: int = 4) -> FNO:
    """Build the Cartesian baseline FNO."""

    return build_fno(n_modes, hidden_channels, n_layers)


def build_polar_fno(n_modes: int = 16, hidden_channels: int = 32, n_layers: int = 4) -> FNO:
    """Build the polar baseline FNO with the same capacity as Cartesian."""

    return build_fno(n_modes, hidden_channels, n_layers)


class CartesianInputAdapter:
    """Convert a batch of boundary measurements into fixed x-y FNO fields."""

    def __init__(self, axis: np.ndarray, measurement_points: int, device: torch.device):
        coordinates = torch.as_tensor(axis, device=device, dtype=torch.float32)
        grid_x, grid_y = torch.meshgrid(coordinates, coordinates, indexing="xy")
        angles = torch.remainder(torch.atan2(grid_y, grid_x), 2.0 * torch.pi)
        positions = angles * measurement_points / (2.0 * torch.pi)
        self.lower = torch.floor(positions).long() % measurement_points
        self.upper = (self.lower + 1) % measurement_points
        self.fraction = (positions - self.lower).unsqueeze(0)
        radius = torch.sqrt(grid_x**2 + grid_y**2)
        self.coordinates = torch.stack((grid_x, grid_y, radius)).unsqueeze(0)

    def __call__(self, measurements: torch.Tensor) -> torch.Tensor:
        lower_values = measurements[:, :, self.lower]
        upper_values = measurements[:, :, self.upper]
        boundary_field = lower_values * (1.0 - self.fraction) + upper_values * self.fraction
        return torch.cat((boundary_field, self.coordinates.expand(measurements.shape[0], -1, -1, -1)), dim=1)


class PolarInputAdapter:
    """Convert a batch of boundary measurements into fixed radius-angle fields."""

    def __init__(self, radii: np.ndarray, angles: np.ndarray, device: torch.device):
        radius_values = torch.as_tensor(radii, device=device, dtype=torch.float32)
        angle_values = torch.as_tensor(angles, device=device, dtype=torch.float32)
        radius_grid, angle_grid = torch.meshgrid(radius_values, angle_values, indexing="ij")
        self.coordinates = torch.stack((radius_grid, torch.sin(angle_grid), torch.cos(angle_grid))).unsqueeze(0)

    def __call__(self, measurements: torch.Tensor) -> torch.Tensor:
        boundary_field = measurements.unsqueeze(2).expand(-1, -1, self.coordinates.shape[2], -1)
        return torch.cat((boundary_field, self.coordinates.expand(measurements.shape[0], -1, -1, -1)), dim=1)


class CartesianProjector:
    """Leave Cartesian FNO logits on their native evaluation grid."""

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        return logits


class PolarProjector:
    """Convert polar FNO logits to the shared Cartesian evaluation grid."""

    def __init__(self, axis: np.ndarray, device: torch.device):
        coordinates = torch.as_tensor(axis, device=device, dtype=torch.float32)
        grid_x, grid_y = torch.meshgrid(coordinates, coordinates, indexing="xy")
        radius = torch.sqrt(grid_x**2 + grid_y**2)
        angle = torch.remainder(torch.atan2(grid_y, grid_x), 2.0 * torch.pi)
        radial_index = radius * 2.0 - 1.0
        angular_index = angle / torch.pi - 1.0
        self.sample_grid = torch.stack((angular_index, radial_index), dim=-1).unsqueeze(0)

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        sample_grid = self.sample_grid.expand(logits.shape[0], -1, -1, -1)
        return torch.nn.functional.grid_sample(logits, sample_grid, align_corners=True, padding_mode="zeros")


def build_input_adapter(
    representation: str,
    axis: np.ndarray,
    radii: np.ndarray,
    angles: np.ndarray,
    measurement_points: int,
    device: torch.device,
) -> CartesianInputAdapter | PolarInputAdapter:
    """Create one reusable input transform for all train/validation/test batches."""

    if representation == "cartesian":
        return CartesianInputAdapter(axis, measurement_points, device)
    if representation == "polar":
        return PolarInputAdapter(radii, angles, device)
    raise ValueError(f"Unsupported representation: {representation}")


def build_output_projector(
    representation: str, axis: np.ndarray, device: torch.device
) -> CartesianProjector | PolarProjector:
    """Create the shared-Cartesian-grid evaluation transform."""

    if representation == "cartesian":
        return CartesianProjector()
    if representation == "polar":
        return PolarProjector(axis, device)
    raise ValueError(f"Unsupported representation: {representation}")


# A future geometry-informed FNO belongs here. It will use the same saved
# measurements and add a differentiable gravimetry-consistency loss.
