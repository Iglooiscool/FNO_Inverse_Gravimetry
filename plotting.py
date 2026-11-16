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
    representation: str,
    noise_sigma: float,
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
    figure.suptitle(f"{representation.title()} FNO fixed benchmark | noise sigma={noise_sigma:g}")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
