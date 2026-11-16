"""Load the permanent benchmark and provide efficient CPU-to-GPU batches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class BenchmarkLoaders:
    """Saved-data loaders and immutable grids needed by an FNO experiment."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader
    fixed: DataLoader
    axis: np.ndarray
    radii: np.ndarray
    angles: np.ndarray
    measurement_points: int
    input_mean: np.ndarray
    input_std: np.ndarray
    fixed_names: tuple[str, ...]


def _normalize_measurements(train: np.ndarray, *other_splits: np.ndarray) -> tuple[np.ndarray, ...]:
    """Normalize real and imaginary channels using training data only."""

    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    normalized = tuple((values - mean).astype(np.float32) / std.astype(np.float32) for values in (train, *other_splits))
    return (*normalized, mean.squeeze(), std.squeeze())


def _loader(
    measurements: np.ndarray,
    targets: np.ndarray,
    cartesian_targets: np.ndarray,
    batch_size: int,
    shuffle: bool,
    pin_memory: bool,
    num_workers: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(measurements),
        torch.from_numpy(targets).unsqueeze(1).float(),
        torch.from_numpy(cartesian_targets).unsqueeze(1).float(),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_memory,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )


def _limit(values: np.ndarray, maximum: int | None) -> np.ndarray:
    """Return a deterministic prefix for fast experiment smoke tests."""

    if maximum is None:
        return values
    if maximum < 1:
        raise ValueError("sample limits must be positive")
    return values[:maximum]


def load_benchmark(
    dataset_path: Path,
    representation: str,
    batch_size: int,
    use_cuda: bool,
    num_workers: int = 0,
    max_train_samples: int | None = None,
    max_validation_samples: int | None = None,
    max_test_samples: int | None = None,
) -> BenchmarkLoaders:
    """Load one immutable benchmark without generating any new examples."""

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}. Run generate_dataset.py once first.")
    if representation not in {"cartesian", "polar"}:
        raise ValueError(f"Unsupported representation: {representation}")

    with np.load(dataset_path, allow_pickle=False) as dataset:
        train_measurements, validation_measurements, test_measurements, fixed_measurements, mean, std = _normalize_measurements(
            dataset["train_measurements"],
            dataset["validation_measurements"],
            dataset["test_measurements"],
            dataset["fixed_measurements"],
        )
        target_name = f"{representation}_masks"
        train_targets = dataset[f"train_{target_name}"].astype(np.float32)
        validation_targets = dataset[f"validation_{target_name}"].astype(np.float32)
        test_targets = dataset[f"test_{target_name}"].astype(np.float32)
        train_cartesian_targets = dataset["train_cartesian_masks"].astype(np.float32)
        validation_cartesian_targets = dataset["validation_cartesian_masks"].astype(np.float32)
        test_cartesian_targets = dataset["test_cartesian_masks"].astype(np.float32)
        fixed_targets = dataset[f"fixed_{target_name}"].astype(np.float32)
        fixed_cartesian_targets = dataset["fixed_cartesian_masks"].astype(np.float32)
        fixed_names = tuple(str(value) for value in dataset["fixed_shape_types"])
        axis = dataset["cartesian_axis"].copy()
        radii = dataset["polar_radii"].copy()
        angles = dataset["polar_angles"].copy()

    train_measurements = _limit(train_measurements, max_train_samples)
    validation_measurements = _limit(validation_measurements, max_validation_samples)
    test_measurements = _limit(test_measurements, max_test_samples)
    train_targets = _limit(train_targets, max_train_samples)
    validation_targets = _limit(validation_targets, max_validation_samples)
    test_targets = _limit(test_targets, max_test_samples)
    train_cartesian_targets = _limit(train_cartesian_targets, max_train_samples)
    validation_cartesian_targets = _limit(validation_cartesian_targets, max_validation_samples)
    test_cartesian_targets = _limit(test_cartesian_targets, max_test_samples)

    pin_memory = use_cuda
    return BenchmarkLoaders(
        train=_loader(train_measurements, train_targets, train_cartesian_targets, batch_size, True, pin_memory, num_workers),
        validation=_loader(validation_measurements, validation_targets, validation_cartesian_targets, batch_size, False, pin_memory, num_workers),
        test=_loader(test_measurements, test_targets, test_cartesian_targets, batch_size, False, pin_memory, num_workers),
        fixed=_loader(fixed_measurements, fixed_targets, fixed_cartesian_targets, batch_size, False, pin_memory, num_workers),
        axis=axis,
        radii=radii,
        angles=angles,
        measurement_points=train_measurements.shape[-1],
        input_mean=mean,
        input_std=std,
        fixed_names=fixed_names,
    )
