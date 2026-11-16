"""Simple shape definitions and sampling for the gravimetry FNO dataset."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class Shape(ABC):
    """Common interface for shapes that can be converted to binary masks."""

    @property
    @abstractmethod
    def type(self) -> str: """Stable shape-family name."""

    @abstractmethod
    def compute_mask(self, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:  """Return True at grid points inside the shape."""


def rotated_coords(grid_x: np.ndarray, grid_y: np.ndarray, center: tuple[float, float], theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Express grid coordinates in a rotated shape's local coordinate system."""

    center_x, center_y = center
    shifted_x = grid_x - center_x
    shifted_y = grid_y - center_y
    
    return (
        shifted_x * np.cos(theta) + shifted_y * np.sin(theta),
        -shifted_x * np.sin(theta) + shifted_y * np.cos(theta),
    )
    

@dataclass(frozen=True)
class Circle(Shape):
    """A filled circle defined by a radius and a center."""

    radius: float
    center: tuple[float, float] = (0.0, 0.0)

    @property
    def type(self) -> str:
        return "circle"

    def compute_mask(self, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
        if self.radius <= 0:raise ValueError("circle radius must be positive")
        
        center_x, center_y = self.center
        
        return (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2 <= self.radius**2


@dataclass(frozen=True)
class Ellipse(Shape):
    """A rotated, filled ellipse."""

    a: float
    b: float
    theta: float
    center: tuple[float, float] = (0.0, 0.0)

    @property
    def type(self) -> str: return "ellipse"

    def compute_mask(self, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
        if self.a <= 0 or self.b <= 0: raise ValueError("ellipse axes must be positive")
        
        local_x, local_y = rotated_coords(grid_x, grid_y, self.center, self.theta)
        
        return (local_x / self.a) ** 2 + (local_y / self.b) ** 2 <= 1.0


@dataclass(frozen=True)
class Rectangle(Shape):
    """A rotated, filled rectangle."""

    width: float
    height: float
    theta: float
    center: tuple[float, float] = (0.0, 0.0)

    @property
    def type(self) -> str: return "rectangle"

    def compute_mask(self, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
        if self.width <= 0 or self.height <= 0: raise ValueError("rectangle width and height must be positive")
        
        local_x, local_y = rotated_coords(grid_x, grid_y, self.center, self.theta)
        
        return (np.abs(local_x) <= self.width / 2.0) & (np.abs(local_y) <= self.height / 2.0)


@dataclass(frozen=True)
class Annulus(Shape):
    """A ring with an inner radius, outer radius, and center."""

    outer_radius: float
    inner_radius: float
    center: tuple[float, float] = (0.0, 0.0)

    @property
    def type(self) -> str: return "annulus"
    
    def compute_mask(self, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
        if self.inner_radius < 0 or self.outer_radius <= self.inner_radius:  raise ValueError("annulus must satisfy outer_radius > inner_radius >= 0")
        
        center_x, center_y = self.center
        squared_distance = (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2
        
        return (squared_distance <= self.outer_radius**2) & (squared_distance >= self.inner_radius**2)


@dataclass(frozen=True)
class TwoCircles(Shape):
    """Two disconnected circles represented by one binary mask."""

    radius1: float
    center1: tuple[float, float]
    radius2: float
    center2: tuple[float, float]

    @property
    def type(self) -> str: return "two_circles"

    def compute_mask(self, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
        if self.radius1 <= 0 or self.radius2 <= 0: raise ValueError("circle radii must be positive")
        
        first_x, first_y = self.center1
        second_x, second_y = self.center2
        
        first_circle = (grid_x - first_x) ** 2 + (grid_y - first_y) ** 2 <= self.radius1**2
        second_circle = (grid_x - second_x) ** 2 + (grid_y - second_y) ** 2 <= self.radius2**2
        
        return first_circle | second_circle


def sample_random_shape(rng: np.random.Generator, shape_type: str) -> Shape:
    """Sample one shape using the original project's parameter ranges."""

    center = lambda: (float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6)))
    if shape_type == "circle":
        return Circle(float(rng.uniform(0.15, 0.55)), center())
    if shape_type == "ellipse":
        return Ellipse(float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.1, 0.6)), float(rng.uniform(0, np.pi)), center())
    if shape_type == "rectangle":
        return Rectangle(float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.2, 0.7)), float(rng.uniform(0, np.pi)), center())
    if shape_type == "annulus":
        outer_radius = float(rng.uniform(0.3, 0.8))
        return Annulus(outer_radius, float(rng.uniform(0.05, min(0.4, outer_radius * 0.5))), center())
    if shape_type == "two_circles":
        return TwoCircles(float(rng.uniform(0.1, 0.35)), center(), float(rng.uniform(0.1, 0.35)), center())
    raise ValueError(f"unsupported shape type: {shape_type}")


def create_fixed_benchmark_shapes() -> list[tuple[str, Shape]]:
    """Return the original five fixed shapes used for visual comparison."""

    return [
        ("ellipse", Ellipse(a=0.6, b=0.3, theta=np.pi / 4.0, center=(0.1, 0.1))),
        ("circle", Circle(radius=0.5, center=(-0.1, -0.1))),
        ("annulus", Annulus(outer_radius=0.7, inner_radius=0.3)),
        ("rectangle", Rectangle(width=0.8, height=0.4, theta=np.pi / 6.0, center=(0.2, -0.1))),
        ("two_circles", TwoCircles(radius1=0.3, center1=(-0.4, 0.3), radius2=0.25, center2=(0.4, -0.2))),
    ]
