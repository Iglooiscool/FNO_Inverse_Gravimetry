"""Generate matched clean and noisy 32x32 FNO gravimetry benchmarks."""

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
SEED = 42
SHAPE_FRACTIONS = {
    "circle": 0.10,
    "ellipse": 0.15,
    "annulus": 0.25,
    "rectangle": 0.25,
    "two_circles": 0.25,
}
NOISE_LEVELS = {"clean": 0.0, "noise_05": 0.05, "noise_10": 0.10}
DATASET_DIRECTORY = Path(__file__).parent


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


def sample_counts(total: int) -> dict[str, int]:
    counts = {name: int(total * fraction) for name, fraction in SHAPE_FRACTIONS.items()}
    if sum(counts.values()) != total:
        raise ValueError("Shape fractions must produce exact split sizes")
    return counts


def build_clean_split(count: int, rng: np.random.Generator, grid_x: np.ndarray, grid_y: np.ndarray, basis: np.ndarray):
    shapes = [sample_random_shape(rng, name) for name, quantity in sample_counts(count).items() for _ in range(quantity)]
    rng.shuffle(shapes)
    gradients = np.empty((count, 2 * MEASUREMENT_POINTS), dtype=np.float32)
    masks = np.empty((count, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    type_ids = np.empty(count, dtype=np.int64)
    shape_types = tuple(SHAPE_FRACTIONS)
    records: list[dict[str, object]] = []
    for index, shape in enumerate(shapes):
        mask = shape.compute_mask(grid_x, grid_y)
        gradient = boundary_gradient(basis @ mask.reshape(-1))
        gradients[index] = np.concatenate((gradient.real, gradient.imag)).astype(np.float32)
        masks[index] = mask
        type_ids[index] = shape_types.index(shape.type)
        records.append({**asdict(shape), "type": shape.type})
    return gradients, masks, type_ids, records


def build_fixed_split(grid_x: np.ndarray, grid_y: np.ndarray, basis: np.ndarray):
    entries = create_fixed_benchmark_shapes()
    shape_types = tuple(SHAPE_FRACTIONS)
    gradients = np.empty((len(entries), 2 * MEASUREMENT_POINTS), dtype=np.float32)
    masks = np.empty((len(entries), GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    type_ids = np.empty(len(entries), dtype=np.int64)
    for index, (_, shape) in enumerate(entries):
        mask = shape.compute_mask(grid_x, grid_y)
        gradients[index] = np.concatenate((boundary_gradient(basis @ mask.reshape(-1)).real, boundary_gradient(basis @ mask.reshape(-1)).imag)).astype(np.float32)
        masks[index] = mask
        type_ids[index] = shape_types.index(shape.type)
    return gradients, masks, type_ids


def add_noise(gradients: np.ndarray, noise_sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Match the prior project: add independent Gaussian noise to real and imaginary values."""

    if noise_sigma == 0.0:
        return gradients.copy()
    components = gradients.reshape(-1, 2, MEASUREMENT_POINTS)
    noise = rng.normal(0.0, noise_sigma, components.shape).astype(np.float32)
    return (components + noise).reshape(gradients.shape)


def write_dataset(name: str, noise_fraction: float, clean_arrays: dict[str, np.ndarray], metadata: dict[str, object], reference_scale: float) -> None:
    noise_sigma = noise_fraction * reference_scale
    rng = np.random.default_rng(SEED + round(noise_fraction * 10_000))
    arrays = {key: value.copy() for key, value in clean_arrays.items()}
    for split_name in ("train", "validation", "test", "fixed"):
        key = f"X_gradients_{split_name}"
        arrays[key] = add_noise(clean_arrays[key], noise_sigma, rng)
    dataset_path = DATASET_DIRECTORY / f"benchmark_{name}.npz"
    dataset_path.with_suffix(".json").write_text(
        json.dumps({**metadata, "noise_fraction": noise_fraction, "noise_sigma": noise_sigma, "reference_scale": reference_scale}, indent=2),
        encoding="utf-8",
    )
    np.savez_compressed(dataset_path, **arrays)
    print(f"Saved {dataset_path.name} with noise sigma={noise_sigma:.6g}")


def generate_datasets() -> None:
    rng = np.random.default_rng(SEED)
    grid_x, grid_y = make_grids()
    basis = build_coefficient_basis(grid_x, grid_y)
    clean_arrays: dict[str, np.ndarray] = {"shape_types": np.asarray(tuple(SHAPE_FRACTIONS)), "axis": grid_x[0]}
    shape_parameters: dict[str, list[dict[str, object]]] = {}
    for split_name, count in (("train", TRAIN_SAMPLES), ("validation", VALIDATION_SAMPLES), ("test", TEST_SAMPLES)):
        gradients, masks, type_ids, records = build_clean_split(count, rng, grid_x, grid_y, basis)
        clean_arrays[f"X_gradients_{split_name}"] = gradients
        clean_arrays[f"Y_masks_{split_name}"] = masks
        clean_arrays[f"shape_ids_{split_name}"] = type_ids
        shape_parameters[split_name] = records
    fixed_gradients, fixed_masks, fixed_ids = build_fixed_split(grid_x, grid_y, basis)
    clean_arrays["X_gradients_fixed"] = fixed_gradients
    clean_arrays["Y_masks_fixed"] = fixed_masks
    clean_arrays["shape_ids_fixed"] = fixed_ids
    reference_scale = float(np.sqrt(np.mean(clean_arrays["X_gradients_train"] ** 2)))
    metadata = {
        "seed": SEED,
        "grid_size": GRID_SIZE,
        "measurement_points": MEASUREMENT_POINTS,
        "coefficient_order": COEFFICIENT_ORDER,
        "shape_fractions": SHAPE_FRACTIONS,
        "shape_parameters": shape_parameters,
        "noise_definition": "independent Gaussian noise is added to every real and imaginary gradient value",
    }
    for name, noise_fraction in NOISE_LEVELS.items():
        write_dataset(name, noise_fraction, clean_arrays, metadata, reference_scale)


if __name__ == "__main__":
    generate_datasets()
