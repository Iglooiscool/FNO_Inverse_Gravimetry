"""Generate the balanced 32x32 FNO gravimetry benchmark."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import Shape, create_fixed_benchmark_shapes, sample_random_shape


TRAIN_SAMPLES = 10_000
VALIDATION_SAMPLES = 1_000
TEST_SAMPLES = 1_000
GRID_SIZE = 32
MEASUREMENT_POINTS = 64
COEFFICIENT_ORDER = 8
NOISE_SIGMA = 0.0
SEED = 42
SHAPE_TYPES = ("ellipse", "annulus", "rectangle", "two_circles")
DATASET_PATH = Path(__file__).with_name("benchmark.npz")


def make_grids() -> tuple[np.ndarray, np.ndarray]:
    axis = np.linspace(-1.0, 1.0, GRID_SIZE, dtype=np.float32)
    return np.meshgrid(axis, axis, indexing="xy")


def build_coefficient_basis(grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    spacing = float(grid_x[0, 1] - grid_x[0, 0])
    points = (grid_x + 1j * grid_y).reshape(-1)
    orders = np.arange(COEFFICIENT_ORDER + 1)[:, None]
    return points[None, :] ** orders * (spacing * spacing / (4.0 * np.pi))


def boundary_gradient(coefficients: np.ndarray) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, MEASUREMENT_POINTS, endpoint=False)
    boundary = np.exp(1j * angles)
    orders = np.arange(coefficients.size)
    return 2.0 * (boundary[:, None] ** (orders[None, :] + 1)) @ np.conj(coefficients)


def build_split(count: int, rng: np.random.Generator, grid_x: np.ndarray, grid_y: np.ndarray, basis: np.ndarray):
    if count % len(SHAPE_TYPES):
        raise ValueError("Split sizes must be divisible by the number of shape families")

    samples_per_type = count // len(SHAPE_TYPES)
    shapes = [sample_random_shape(rng, shape_type) for shape_type in SHAPE_TYPES for _ in range(samples_per_type)]
    rng.shuffle(shapes)
    gradients = np.empty((count, 2 * MEASUREMENT_POINTS), dtype=np.float32)
    masks = np.empty((count, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    type_ids = np.empty(count, dtype=np.int64)
    records: list[dict[str, object]] = []

    for index, shape in enumerate(shapes):
        mask = shape.compute_mask(grid_x, grid_y)
        gradient = boundary_gradient(basis @ mask.reshape(-1))
        if NOISE_SIGMA:
            gradient += rng.normal(0.0, NOISE_SIGMA, gradient.shape) + 1j * rng.normal(0.0, NOISE_SIGMA, gradient.shape)
        gradients[index] = np.concatenate((gradient.real, gradient.imag)).astype(np.float32)
        masks[index] = mask
        type_ids[index] = SHAPE_TYPES.index(shape.type)
        record = asdict(shape)
        record["type"] = shape.type
        records.append(record)
    return gradients, masks, type_ids, records


def generate_dataset() -> None:
    rng = np.random.default_rng(SEED)
    grid_x, grid_y = make_grids()
    basis = build_coefficient_basis(grid_x, grid_y)
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, object] = {"shape_types": SHAPE_TYPES, "shape_parameters": {}}
    for split_name, count in (("train", TRAIN_SAMPLES), ("validation", VALIDATION_SAMPLES), ("test", TEST_SAMPLES)):
        gradients, masks, type_ids, records = build_split(count, rng, grid_x, grid_y, basis)
        arrays[f"X_gradients_{split_name}"] = gradients
        arrays[f"Y_masks_{split_name}"] = masks
        arrays[f"shape_ids_{split_name}"] = type_ids
        metadata["shape_parameters"][split_name] = records

    fixed_shapes = [shape for _, shape in create_fixed_benchmark_shapes()]
    fixed_gradients = np.empty((len(fixed_shapes), 2 * MEASUREMENT_POINTS), dtype=np.float32)
    fixed_masks = np.empty((len(fixed_shapes), GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    fixed_ids = np.empty(len(fixed_shapes), dtype=np.int64)
    for index, shape in enumerate(fixed_shapes):
        mask = shape.compute_mask(grid_x, grid_y)
        gradient = boundary_gradient(basis @ mask.reshape(-1))
        fixed_gradients[index] = np.concatenate((gradient.real, gradient.imag)).astype(np.float32)
        fixed_masks[index] = mask
        fixed_ids[index] = SHAPE_TYPES.index(shape.type)
    arrays["X_gradients_fixed"] = fixed_gradients
    arrays["Y_masks_fixed"] = fixed_masks
    arrays["shape_ids_fixed"] = fixed_ids
    arrays["shape_types"] = np.asarray(SHAPE_TYPES)
    arrays["axis"] = grid_x[0]
    np.savez_compressed(DATASET_PATH, **arrays)
    metadata.update({"seed": SEED, "grid_size": GRID_SIZE, "measurement_points": MEASUREMENT_POINTS, "coefficient_order": COEFFICIENT_ORDER, "noise_sigma": NOISE_SIGMA})
    DATASET_PATH.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved dataset to {DATASET_PATH}")


if __name__ == "__main__":
    generate_dataset()
