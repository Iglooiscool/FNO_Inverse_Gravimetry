"""Load the compact Task 3 gravimetry benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class BenchmarkLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    fixed: DataLoader
    shape_types: tuple[str, ...]
    measurement_points: int
    grid_size: int


def _normalize(train: np.ndarray, *other_splits: np.ndarray) -> tuple[np.ndarray, ...]:
    measurement_points = train.shape[1] // 2
    train_channels = train.reshape(-1, 2, measurement_points)
    mean = train_channels.mean(axis=(0, 2), keepdims=True)
    std = train_channels.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)

    def normalize(values: np.ndarray) -> np.ndarray:
        channels = values.reshape(-1, 2, measurement_points)
        return ((channels - mean) / std).reshape(values.shape).astype(np.float32)

    return tuple(normalize(values) for values in (train, *other_splits))


def _loader(gradients: np.ndarray, masks: np.ndarray, shape_ids: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(gradients), torch.from_numpy(masks), torch.from_numpy(shape_ids))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


def load_benchmark(dataset_path: Path, batch_size: int) -> BenchmarkLoaders:
    """Load normalized gradient vectors and 32x32 masks from one benchmark file."""

    with np.load(dataset_path, allow_pickle=False) as dataset:
        train, validation, test, fixed = _normalize(
            dataset["X_gradients_train"],
            dataset["X_gradients_validation"],
            dataset["X_gradients_test"],
            dataset["X_gradients_fixed"],
        )
        train_masks = dataset["Y_masks_train"].astype(np.float32)
        validation_masks = dataset["Y_masks_validation"].astype(np.float32)
        test_masks = dataset["Y_masks_test"].astype(np.float32)
        fixed_masks = dataset["Y_masks_fixed"].astype(np.float32)
        train_ids = dataset["shape_ids_train"]
        validation_ids = dataset["shape_ids_validation"]
        test_ids = dataset["shape_ids_test"]
        fixed_ids = dataset["shape_ids_fixed"]
        shape_types = tuple(str(value) for value in dataset["shape_types"])

    return BenchmarkLoaders(
        _loader(train, train_masks, train_ids, batch_size, True),
        _loader(validation, validation_masks, validation_ids, batch_size, False),
        _loader(test, test_masks, test_ids, batch_size, False),
        _loader(fixed, fixed_masks, fixed_ids, batch_size, False),
        shape_types,
        train.shape[1] // 2,
        train_masks.shape[-1],
    )
