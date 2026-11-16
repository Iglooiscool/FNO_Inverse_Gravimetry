"""Geometry-Informed Neural Operators for gravimetry reconstruction."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from neuralop.models import GINO


def _unit_circle_geometry(measurement_points: int) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * torch.pi, measurement_points + 1)[:-1]
    return torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).unsqueeze(0)


def _cartesian_geometry(axis: np.ndarray) -> torch.Tensor:
    values = torch.as_tensor(axis, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(values, values, indexing="xy")
    return torch.stack((grid_x, grid_y), dim=-1)


def _polar_geometry(radii: np.ndarray, angles: np.ndarray) -> torch.Tensor:
    radius_values = torch.as_tensor(radii, dtype=torch.float32)
    angle_values = torch.as_tensor(angles, dtype=torch.float32)
    radius_grid, angle_grid = torch.meshgrid(radius_values, angle_values, indexing="ij")
    return torch.stack((radius_grid * torch.cos(angle_grid), radius_grid * torch.sin(angle_grid)), dim=-1)


def _polar_cell_centers(size: int) -> tuple[np.ndarray, np.ndarray]:
    radii = (np.arange(size, dtype=np.float32) + 0.5) / size
    angles = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False, dtype=np.float32)
    return radii, angles


class GravimetryGINO(nn.Module):
    """GINO wrapper mapping boundary measurements directly to a mask grid."""

    def __init__(
        self,
        input_geometry: torch.Tensor,
        latent_queries: torch.Tensor,
        output_queries: torch.Tensor,
        output_shape: tuple[int, int],
        n_modes: int,
        hidden_channels: int,
        n_layers: int,
        input_radius: float,
        output_radius: float,
    ):
        super().__init__()
        self.register_buffer("input_geometry", input_geometry)
        self.register_buffer("latent_queries", latent_queries.unsqueeze(0))
        self.register_buffer("output_queries", output_queries.reshape(1, -1, 2))
        self.output_shape = output_shape
        self.operator = GINO(
            in_channels=2,
            out_channels=1,
            gno_coord_dim=2,
            in_gno_radius=input_radius,
            out_gno_radius=output_radius,
            # The input GNO's linear transform multiplies its learned geometry
            # features by the two real/imaginary boundary-measurement channels.
            fno_in_channels=2,
            fno_n_modes=(n_modes, n_modes),
            fno_hidden_channels=hidden_channels,
            fno_n_layers=n_layers,
            gno_use_open3d=False,
            gno_use_torch_scatter=False,
        )

    def forward(self, measurements: torch.Tensor) -> torch.Tensor:
        """Convert batch x channels x sensors into batch x 1 x mask rows x columns."""

        point_features = measurements.transpose(1, 2)
        logits = self.operator(
            self.input_geometry,
            self.latent_queries,
            self.output_queries,
            x=point_features,
        )
        return logits.reshape(measurements.shape[0], 1, *self.output_shape)


def build_cartesian_gino(
    axis: np.ndarray,
    measurement_points: int,
    latent_size: int = 32,
    n_modes: int = 12,
    hidden_channels: int = 32,
    n_layers: int = 4,
) -> GravimetryGINO:
    """Build a GINO from unit-circle data to a Cartesian reconstruction grid."""

    latent_axis = np.linspace(-1.0, 1.0, latent_size, dtype=np.float32)
    latent_geometry = _cartesian_geometry(latent_axis)
    output_geometry = _cartesian_geometry(axis)
    return GravimetryGINO(
        _unit_circle_geometry(measurement_points),
        latent_geometry,
        output_geometry,
        output_geometry.shape[:2],
        n_modes,
        hidden_channels,
        n_layers,
        input_radius=0.18,
        output_radius=0.15,
    )


def build_polar_gino(
    radii: np.ndarray,
    angles: np.ndarray,
    measurement_points: int,
    latent_size: int = 32,
    n_modes: int = 12,
    hidden_channels: int = 32,
    n_layers: int = 4,
) -> GravimetryGINO:
    """Build a GINO with radius-angle latent and output grids in physical x-y space."""

    latent_radii, latent_angles = _polar_cell_centers(latent_size)
    latent_geometry = _polar_geometry(latent_radii, latent_angles)
    output_geometry = _polar_geometry(radii, angles)
    return GravimetryGINO(
        _unit_circle_geometry(measurement_points),
        latent_geometry,
        output_geometry,
        output_geometry.shape[:2],
        n_modes,
        hidden_channels,
        n_layers,
        input_radius=0.18,
        output_radius=0.15,
    )
