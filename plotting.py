"""Small plotting helpers for saved FNO benchmark results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_fixed_benchmark_plot(
    logits: np.ndarray,
    targets: np.ndarray,
    names: tuple[str, ...],
    output_path: Path,
    formulation: str,
) -> None:
    """Save true and reconstructed masks for the five fixed original shapes."""

    probabilities = 1.0 / (1.0 + np.exp(-logits[:, 0]))
    figure, axes = plt.subplots(2, len(names), figsize=(3 * len(names), 6), constrained_layout=True)
    for index, name in enumerate(names):
        axes[0, index].imshow(targets[index, 0], origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[0, index].set_title(name.replace("_", " "))
        axes[1, index].imshow(probabilities[index], origin="lower", cmap="viridis", vmin=0, vmax=1)
        axes[0, index].set_axis_off()
        axes[1, index].set_axis_off()
    axes[0, 0].set_ylabel("True mask")
    axes[1, 0].set_ylabel("FNO probability")
    figure.suptitle(f"{formulation.title()} FNO fixed benchmark")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_training_history(history: dict[str, list[float]], output_path: Path) -> None:
    """Save validation snapshots of loss and reconstruction metrics."""

    epochs = range(1, len(history["validation_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(epochs, history["train_loss"], label="train loss")
    axes[0].plot(epochs, history["validation_loss"], label="validation loss")
    axes[0].set_xlabel("validation snapshot")
    axes[0].set_ylabel("BCE loss")
    axes[0].legend()
    axes[1].plot(epochs, history["validation_dice"], label="Dice")
    axes[1].plot(epochs, history["validation_iou"], label="IoU")
    axes[1].set_xlabel("validation snapshot")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
