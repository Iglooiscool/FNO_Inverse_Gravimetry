"""Generate the permanent gravimetry benchmark dataset once."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from shapes import Shape, create_fixed_benchmark_shapes, sample_random_shape


# Change these three values when a new benchmark size is needed.
TRAIN_SAMPLES = 10_000
VALIDATION_SAMPLES = 1_000
TEST_SAMPLES = 1_000

SEED = 42
GRID_SIZE = 64
MEASUREMENT_POINTS = 64
COEFFICIENT_ORDER = 8
NOISE_SIGMA = 0.0
SHAPE_WEIGHTS = (
    ("two_circles", 0.45),
    ("rectangle", 0.25),
    ("ellipse", 0.15),
    ("annulus", 0.10),
    ("circle", 0.05),
)
DEFAULT_DATASET_PATH = Path("shapes/benchmark_v1.npz")
DEFAULT_METADATA_PATH = Path("shapes/benchmark_v1_metadata.json")


def make_grids(grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create matching Cartesian and polar grids for the same unit disk."""

    axis = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    cartesian_x, cartesian_y = np.meshgrid(axis, axis, indexing="xy")
    radii = np.linspace(0.0, 1.0, grid_size, dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * np.pi, grid_size, endpoint=False, dtype=np.float32)
    polar_r, polar_theta = np.meshgrid(radii, angles, indexing="ij")
    polar_x = polar_r * np.cos(polar_theta)
    polar_y = polar_r * np.sin(polar_theta)
    return cartesian_x, cartesian_y, polar_x, polar_y, angles


def build_coefficient_basis(grid_x: np.ndarray, grid_y: np.ndarray, coefficient_order: int) -> np.ndarray:
    """Precompute the discrete integral used by the original gravimetry model."""

    spacing = float(grid_x[0, 1] - grid_x[0, 0])
    complex_grid = (grid_x + 1j * grid_y).reshape(-1)
    orders = np.arange(coefficient_order + 1)[:, None]
    return (complex_grid[None, :] ** orders) * (spacing * spacing / (4.0 * np.pi))


def boundary_gradient(coefficients: np.ndarray, measurement_points: int) -> np.ndarray:
    """Evaluate the original complex boundary-gradient measurements."""

    angles = np.linspace(0.0, 2.0 * np.pi, measurement_points, endpoint=False)
    boundary_points = np.exp(1j * angles)
    orders = np.arange(coefficients.size)
    return 2.0 * (boundary_points[:, None] ** (orders[None, :] + 1)) @ np.conj(coefficients)


def sample_shape(rng: np.random.Generator) -> Shape:
    """Sample from the original project shape-family distribution."""

    names, weights = zip(*SHAPE_WEIGHTS)
    shape_type = str(rng.choice(names, p=weights))
    return sample_random_shape(rng, shape_type)


def shape_record(shape: Shape) -> dict[str, object]:
    """Store parameters as JSON metadata without relying on pickle files."""

    record = asdict(shape)
    record["type"] = shape.type
    return record


def build_split(
    count: int,
    rng: np.random.Generator,
    cartesian_x: np.ndarray,
    cartesian_y: np.ndarray,
    polar_x: np.ndarray,
    polar_y: np.ndarray,
    coefficient_basis: np.ndarray,
    measurement_points: int,
    noise_sigma: float,
    fixed_shapes: list[tuple[str, Shape]] | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
    """Build one saved split from random or fixed physical shapes."""

    entries = fixed_shapes if fixed_shapes is not None else [(None, sample_shape(rng)) for _ in range(count)]
    sample_count = len(entries)
    height, width = cartesian_x.shape
    polar_height, polar_width = polar_x.shape
    measurements = np.empty((sample_count, 2, measurement_points), dtype=np.float32)
    cartesian_masks = np.empty((sample_count, height, width), dtype=np.uint8)
    polar_masks = np.empty((sample_count, polar_height, polar_width), dtype=np.uint8)
    shape_types: list[str] = []
    records: list[dict[str, object]] = []

    for index, (name, shape) in enumerate(entries):
        cartesian_mask = shape.compute_mask(cartesian_x, cartesian_y)
        coefficients = coefficient_basis @ cartesian_mask.reshape(-1)
        gradient = boundary_gradient(coefficients, measurement_points)
        if noise_sigma > 0.0:
            gradient += rng.normal(0.0, noise_sigma, gradient.shape) + 1j * rng.normal(0.0, noise_sigma, gradient.shape)
        measurements[index] = np.stack((gradient.real, gradient.imag)).astype(np.float32)
        cartesian_masks[index] = cartesian_mask
        polar_masks[index] = shape.compute_mask(polar_x, polar_y)
        shape_types.append(shape.type)
        record = shape_record(shape)
        record["name"] = name or shape.type
        records.append(record)

    return {
        "measurements": measurements,
        "cartesian_masks": cartesian_masks,
        "polar_masks": polar_masks,
        "shape_types": np.asarray(shape_types, dtype="U16"),
    }, records


def generate_dataset(args: argparse.Namespace) -> None:
    """Create the saved benchmark and its human-readable metadata."""

    dataset_path = Path(args.output)
    metadata_path = dataset_path.with_name(f"{dataset_path.stem}_metadata.json")
    if dataset_path.exists() and not args.overwrite:
        raise FileExistsError(f"{dataset_path} already exists; use --overwrite to replace it")
    if metadata_path.exists() and not args.overwrite:
        raise FileExistsError(f"{metadata_path} already exists; use --overwrite to replace it")

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cartesian_x, cartesian_y, polar_x, polar_y, angles = make_grids(args.grid_size)
    basis = build_coefficient_basis(cartesian_x, cartesian_y, args.coefficient_order)
    split_counts = {
        "train": args.train_samples,
        "validation": args.validation_samples,
        "test": args.test_samples,
    }
    arrays: dict[str, np.ndarray] = {}
    shape_metadata: dict[str, list[dict[str, object]]] = {}

    for split_name, count in split_counts.items():
        split, records = build_split(
            count, rng, cartesian_x, cartesian_y, polar_x, polar_y, basis, args.measurement_points, args.noise_sigma
        )
        arrays.update({f"{split_name}_{key}": value for key, value in split.items()})
        shape_metadata[split_name] = records

    fixed_split, fixed_records = build_split(
        0,
        rng,
        cartesian_x,
        cartesian_y,
        polar_x,
        polar_y,
        basis,
        args.measurement_points,
        args.noise_sigma,
        fixed_shapes=create_fixed_benchmark_shapes(),
    )
    arrays.update({f"fixed_{key}": value for key, value in fixed_split.items()})
    arrays["cartesian_axis"] = cartesian_x[0]
    arrays["polar_radii"] = np.linspace(0.0, 1.0, args.grid_size, dtype=np.float32)
    arrays["polar_angles"] = angles
    np.savez_compressed(dataset_path, **arrays)

    metadata = {
        "dataset_version": "benchmark_v1",
        "seed": args.seed,
        "split_counts": {**split_counts, "fixed": len(fixed_records)},
        "grid_size": args.grid_size,
        "measurement_points": args.measurement_points,
        "coefficient_order": args.coefficient_order,
        "noise_sigma": args.noise_sigma,
        "shape_weights": dict(SHAPE_WEIGHTS),
        "shape_parameters": {**shape_metadata, "fixed": fixed_records},
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved permanent benchmark dataset to {dataset_path}")
    print(f"Saved benchmark metadata to {metadata_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the permanent FNO gravimetry benchmark.")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--train-samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument("--validation-samples", type=int, default=VALIDATION_SAMPLES)
    parser.add_argument("--test-samples", type=int, default=TEST_SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--grid-size", type=int, default=GRID_SIZE)
    parser.add_argument("--measurement-points", type=int, default=MEASUREMENT_POINTS)
    parser.add_argument("--coefficient-order", type=int, default=COEFFICIENT_ORDER)
    parser.add_argument("--noise-sigma", type=float, default=NOISE_SIGMA)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    generate_dataset(parse_args())
