"""Training and evaluation for the Task 3 FNO benchmark."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from fno_models import to_fno_output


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
    test_dice: float
    test_iou: float
    test_per_shape: dict[str, dict[str, float]]
    best_state: dict
    last_state: dict


def make_domain_mask(grid_size: int, device: torch.device) -> torch.Tensor:
    axis = torch.linspace(-1.0, 1.0, grid_size, device=device)
    grid_x, grid_y = torch.meshgrid(axis, axis, indexing="xy")
    return (grid_x.square() + grid_y.square() <= 1.0).unsqueeze(0).unsqueeze(0)


def weighted_loss(logits: torch.Tensor, targets: torch.Tensor, domain_mask: torch.Tensor) -> torch.Tensor:
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (losses * domain_mask).sum() / domain_mask.expand_as(losses).sum()


def dice_iou(logits: torch.Tensor, targets: torch.Tensor, domain_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    predictions = (torch.sigmoid(logits) >= 0.5) & domain_mask
    targets = targets.bool() & domain_mask
    intersection = (predictions & targets).sum(dim=(1, 2, 3)).float()
    prediction_area = predictions.sum(dim=(1, 2, 3)).float()
    target_area = targets.sum(dim=(1, 2, 3)).float()
    return (
        (2.0 * intersection + 1.0) / (prediction_area + target_area + 1.0),
        (intersection + 1.0) / (prediction_area + target_area - intersection + 1.0),
    )


def evaluate_model(model: torch.nn.Module, transform, loader: DataLoader, domain_mask: torch.Tensor, device: torch.device, shape_types: tuple[str, ...]):
    model.eval()
    total_loss = total_dice = total_iou = 0.0
    total_samples = 0
    per_shape = {name: {"dice": 0.0, "iou": 0.0, "count": 0} for name in shape_types}
    with torch.inference_mode():
        for gradients, masks, shape_ids in loader:
            gradients = gradients.to(device, non_blocking=True)
            targets = to_fno_output(masks.to(device, non_blocking=True))
            logits = model(transform(gradients))
            loss = weighted_loss(logits, targets, domain_mask)
            dice, iou = dice_iou(logits, targets, domain_mask)
            total_loss += loss.item() * gradients.shape[0]
            total_dice += dice.sum().item()
            total_iou += iou.sum().item()
            total_samples += gradients.shape[0]
            for shape_id in shape_ids.unique().tolist():
                selected = shape_ids == shape_id
                name = shape_types[shape_id]
                count = int(selected.sum())
                per_shape[name]["dice"] += dice[selected.to(device)].sum().item()
                per_shape[name]["iou"] += iou[selected.to(device)].sum().item()
                per_shape[name]["count"] += count
    for values in per_shape.values():
        if values["count"]:
            values["dice"] /= values["count"]
            values["iou"] /= values["count"]
    return total_loss / total_samples, total_dice / total_samples, total_iou / total_samples, per_shape


def train_model(model: torch.nn.Module, transform, train_loader: DataLoader, validation_loader: DataLoader, test_loader: DataLoader, domain_mask: torch.Tensor, device: torch.device, shape_types: tuple[str, ...], config: TrainingConfig) -> TrainingResult:
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = {"train_loss": [], "validation_loss": [], "validation_dice": [], "validation_iou": []}
    best_state = None
    best_validation_loss = float("inf")
    wait_count = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = total_samples = 0
        for gradients, masks, _ in train_loader:
            gradients = gradients.to(device, non_blocking=True)
            targets = to_fno_output(masks.to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_loss(model(transform(gradients)), targets, domain_mask)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * gradients.shape[0]
            total_samples += gradients.shape[0]
        train_loss = total_loss / total_samples
        if epoch % config.validation_every and epoch != config.epochs:
            continue
        validation_loss, validation_dice, validation_iou, _ = evaluate_model(
            model, transform, validation_loader, domain_mask, device, shape_types
        )
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["validation_dice"].append(validation_dice)
        history["validation_iou"].append(validation_iou)
        print(f"Epoch {epoch:3d} | loss={train_loss:.5f} | validation Dice={validation_dice:.4f} | validation IoU={validation_iou:.4f}")
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            wait_count = 0
        elif epoch >= config.min_epochs:
            wait_count += 1
            if wait_count >= config.early_stopping_patience:
                break

    last_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    _, test_dice, test_iou, test_per_shape = evaluate_model(model, transform, test_loader, domain_mask, device, shape_types)
    return TrainingResult(history, test_dice, test_iou, test_per_shape, best_state or last_state, last_state)


def predict_fixed(model: torch.nn.Module, transform, loader: DataLoader, device: torch.device):
    model.eval()
    logits_rows = []
    target_rows = []
    with torch.inference_mode():
        for gradients, masks, _ in loader:
            logits_rows.append(model(transform(gradients.to(device))).cpu())
            target_rows.append(to_fno_output(masks))
    return torch.cat(logits_rows).numpy(), torch.cat(target_rows).numpy()
