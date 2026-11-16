"""Small reusable trainer for the Cartesian and polar FNO baselines."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    learning_rate: float
    validation_every: int
    early_stopping_patience: int
    min_epochs: int


@dataclass
class TrainingResult:
    history: dict[str, list[float]]
    best_validation_dice: float
    best_validation_iou: float
    test_dice: float
    test_iou: float
    best_state: dict
    last_state: dict


def make_loss_weights(representation: str, axis: np.ndarray, radii: np.ndarray, device: torch.device) -> torch.Tensor:
    """Create physical-area weights once instead of rebuilding them every batch."""

    if representation == "cartesian":
        values = torch.as_tensor(axis, device=device, dtype=torch.float32)
        grid_x, grid_y = torch.meshgrid(values, values, indexing="xy")
        return (grid_x**2 + grid_y**2 <= 1.0).float().unsqueeze(0).unsqueeze(0)
    if representation == "polar":
        return torch.as_tensor(radii, device=device, dtype=torch.float32).view(1, 1, -1, 1)
    raise ValueError(f"Unsupported representation: {representation}")


def weighted_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Average BCE over equal physical area, not merely equal grid cells."""

    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (losses * weights).sum() / weights.expand_as(losses).sum()


def copy_model_state(model: torch.nn.Module) -> dict:
    """Copy parameter state while dropping NeuralOperator's non-parameter metadata."""

    return {name: copy.deepcopy(value) for name, value in model.state_dict().items() if name != "_metadata"}


def dice_iou(logits: torch.Tensor, targets: torch.Tensor, domain_mask: torch.Tensor) -> tuple[float, float]:
    """Measure binary reconstruction quality on the shared unit-disk domain."""

    predictions = (torch.sigmoid(logits) >= 0.5) & domain_mask
    targets = targets.bool() & domain_mask
    intersection = (predictions & targets).sum(dim=(1, 2, 3)).float()
    prediction_area = predictions.sum(dim=(1, 2, 3)).float()
    target_area = targets.sum(dim=(1, 2, 3)).float()
    dice = ((2.0 * intersection + 1.0) / (prediction_area + target_area + 1.0)).mean().item()
    iou = ((intersection + 1.0) / (prediction_area + target_area - intersection + 1.0)).mean().item()
    return dice, iou


def evaluate_model(
    model: torch.nn.Module,
    forward_batch,
    loader: DataLoader,
    output_projector,
    loss_weights: torch.Tensor,
    domain_mask: torch.Tensor,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, float]:
    """Evaluate batches without retaining autograd state."""

    model.eval()
    total_loss = total_dice = total_iou = 0.0
    total_samples = 0
    with torch.inference_mode():
        for measurements, targets, cartesian_targets in loader:
            measurements = measurements.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            cartesian_targets = cartesian_targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = forward_batch(measurements)
                loss = weighted_loss(logits, targets, loss_weights)
            projected_logits = output_projector(logits.float())
            dice, iou = dice_iou(projected_logits, cartesian_targets, domain_mask)
            batch_size = measurements.shape[0]
            total_loss += loss.item() * batch_size
            total_dice += dice * batch_size
            total_iou += iou * batch_size
            total_samples += batch_size
    return total_loss / total_samples, total_dice / total_samples, total_iou / total_samples


def train_model(
    model: torch.nn.Module,
    forward_batch,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    test_loader: DataLoader,
    output_projector,
    loss_weights: torch.Tensor,
    domain_mask: torch.Tensor,
    device: torch.device,
    config: TrainingConfig,
) -> TrainingResult:
    """Train one FNO or GINO with shared batching, metrics, and early stopping."""

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    # NeuralOperator FNO layers contain ComplexFloat spectral parameters, which
    # PyTorch GradScaler cannot unscale. Keep this path in stable float32.
    use_amp = False
    history: dict[str, list[float]] = {"train_loss": [], "validation_loss": [], "validation_dice": [], "validation_iou": []}
    best_state = None
    best_validation_loss = float("inf")
    best_validation_dice = 0.0
    best_validation_iou = 0.0
    wait_count = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for measurements, targets, _ in train_loader:
            measurements = measurements.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = forward_batch(measurements)
                loss = weighted_loss(logits, targets, loss_weights)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * measurements.shape[0]
            total_samples += measurements.shape[0]

        train_loss = total_loss / total_samples
        if epoch % config.validation_every != 0 and epoch != config.epochs:
            continue
        validation_loss, validation_dice, validation_iou = evaluate_model(
            model, forward_batch, validation_loader, output_projector, loss_weights, domain_mask, device, use_amp
        )
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["validation_dice"].append(validation_dice)
        history["validation_iou"].append(validation_iou)
        print(
            f"Epoch {epoch:3d} | loss={train_loss:.5f} | validation dice={validation_dice:.4f} "
            f"| validation IoU={validation_iou:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_validation_dice = validation_dice
            best_validation_iou = validation_iou
            best_state = copy_model_state(model)
            wait_count = 0
        elif epoch >= config.min_epochs:
            wait_count += 1
            if wait_count >= config.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    last_state = copy_model_state(model)
    if best_state is not None:
        model.load_state_dict(best_state)
    _, test_dice, test_iou = evaluate_model(
        model, forward_batch, test_loader, output_projector, loss_weights, domain_mask, device, use_amp
    )
    return TrainingResult(history, best_validation_dice, best_validation_iou, test_dice, test_iou, best_state or last_state, last_state)


def predict_fixed(
    model: torch.nn.Module,
    forward_batch,
    loader: DataLoader,
    output_projector,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return fixed-benchmark Cartesian logits and target masks for plotting."""

    model.eval()
    logits_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    with torch.inference_mode():
        for measurements, _, cartesian_targets in loader:
            measurements = measurements.to(device, non_blocking=True)
            logits = output_projector(forward_batch(measurements))
            logits_rows.append(logits.cpu().numpy())
            target_rows.append(cartesian_targets.numpy())
    return np.concatenate(logits_rows), np.concatenate(target_rows)
