"""Task 7 two-stage DNN-to-coefficient and MLP-to-mask baseline."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from training import dice_iou


COEFFICIENT_ORDER = 8


def _build_mlp(input_dim: int, output_dim: int, hidden_dims: tuple[int, ...], dropout_rates: tuple[float, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous_dim = input_dim
    for index, hidden_dim in enumerate(hidden_dims):
        layers.extend((nn.Linear(previous_dim, hidden_dim), nn.ReLU()))
        if index < len(dropout_rates) and dropout_rates[index] > 0:
            layers.append(nn.Dropout(dropout_rates[index]))
        previous_dim = hidden_dim
    layers.append(nn.Linear(previous_dim, output_dim))
    return nn.Sequential(*layers)


class GradientToCoefficientDNN(nn.Module):
    """Task 7 Stage 1 DNN: boundary gradients to complex coefficient features."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.network = _build_mlp(input_dim, output_dim, (128, 256, 128), (0.2, 0.2, 0.2))

    def forward(self, gradients: torch.Tensor) -> torch.Tensor:
        return self.network(gradients)


class CoefficientToMaskMLP(nn.Module):
    """Task 7 Stage 2 MLP: predicted coefficients to flattened mask logits."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.network = _build_mlp(input_dim, output_dim, (256, 256), ())

    def forward(self, coefficients: torch.Tensor) -> torch.Tensor:
        return self.network(coefficients)


@dataclass
class TwoStageResult:
    history: dict[str, list[float]]
    coefficient_history: dict[str, list[float]]
    test_dice: float
    test_iou: float
    test_per_shape: dict[str, dict[str, float]]
    best_state: dict[str, dict]
    last_state: dict[str, dict]


def coefficient_features(masks: torch.Tensor, grid_size: int, coefficient_order: int = COEFFICIENT_ORDER) -> torch.Tensor:
    """Recover the generator's real/imaginary moment features from mask targets."""

    axis = torch.linspace(-1.0, 1.0, grid_size, device=masks.device, dtype=masks.dtype)
    grid_x, grid_y = torch.meshgrid(axis, axis, indexing="xy")
    points = torch.complex(grid_x, grid_y).reshape(-1)
    orders = torch.arange(coefficient_order + 1, device=masks.device)
    spacing = axis[1] - axis[0]
    basis = points.unsqueeze(0).pow(orders.unsqueeze(1)) * (spacing.square() / (4.0 * torch.pi))
    coefficients = masks.reshape(masks.shape[0], -1).to(basis.dtype) @ basis.transpose(0, 1)
    return torch.cat((coefficients.real, coefficients.imag), dim=1).float()


def _normalization(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = values.mean(dim=0, keepdim=True)
    std = values.std(dim=0, keepdim=True).clamp_min(1e-8)
    return mean, std


def _normalized_coefficients(masks: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, grid_size: int) -> torch.Tensor:
    return (coefficient_features(masks, grid_size) - mean) / std


def _coefficient_loss(model: nn.Module, loader: DataLoader, mean: torch.Tensor, std: torch.Tensor, grid_size: int, device: torch.device) -> float:
    model.eval()
    total_loss = total_samples = 0.0
    with torch.inference_mode():
        for gradients, masks, _ in loader:
            gradients = gradients.to(device, non_blocking=True)
            targets = _normalized_coefficients(masks.to(device, non_blocking=True), mean, std, grid_size)
            total_loss += torch.nn.functional.mse_loss(model(gradients), targets, reduction="sum").item()
            total_samples += targets.numel()
    return total_loss / total_samples


def _mask_evaluation(
    dnn: nn.Module,
    mlp: nn.Module,
    loader: DataLoader,
    domain_mask: torch.Tensor,
    coefficient_mean: torch.Tensor,
    coefficient_std: torch.Tensor,
    device: torch.device,
    shape_types: tuple[str, ...],
) -> tuple[float, float, float, dict[str, dict[str, float]]]:
    dnn.eval()
    mlp.eval()
    total_loss = total_dice = total_iou = total_samples = 0.0
    per_shape = {name: {"dice": 0.0, "iou": 0.0, "count": 0} for name in shape_types}
    with torch.inference_mode():
        for gradients, masks, shape_ids in loader:
            gradients = gradients.to(device, non_blocking=True)
            targets = masks.to(device, non_blocking=True).unsqueeze(1).float()
            logits = mlp(dnn(gradients)).reshape_as(targets)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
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
    for metrics in per_shape.values():
        if metrics["count"]:
            metrics["dice"] /= metrics["count"]
            metrics["iou"] /= metrics["count"]
    return total_loss / total_samples, total_dice / total_samples, total_iou / total_samples, per_shape


def train_two_stage(
    train_loader: DataLoader,
    validation_loader: DataLoader,
    test_loader: DataLoader,
    domain_mask: torch.Tensor,
    device: torch.device,
    shape_types: tuple[str, ...],
    grid_size: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    min_epochs: int,
) -> tuple[GradientToCoefficientDNN, CoefficientToMaskMLP, TwoStageResult]:
    """Train the Task 7 DNN then MLP on the existing benchmark loaders."""

    del batch_size  # Loaders already own the configured batch size.
    train_masks = train_loader.dataset.tensors[1].to(device)
    coefficient_mean, coefficient_std = _normalization(coefficient_features(train_masks, grid_size))
    coefficient_dim = coefficient_mean.shape[1]
    dnn = GradientToCoefficientDNN(train_loader.dataset.tensors[0].shape[1], coefficient_dim).to(device)
    dnn_optimizer = torch.optim.Adam(dnn.parameters(), lr=learning_rate)
    coefficient_history = {"train_loss": [], "validation_loss": []}
    best_dnn_state = None
    best_dnn_loss = float("inf")
    dnn_wait = 0

    for epoch in range(1, epochs + 1):
        dnn.train()
        total_loss = total_values = 0.0
        for gradients, masks, _ in train_loader:
            gradients = gradients.to(device, non_blocking=True)
            targets = _normalized_coefficients(masks.to(device, non_blocking=True), coefficient_mean, coefficient_std, grid_size)
            dnn_optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(dnn(gradients), targets)
            loss.backward()
            dnn_optimizer.step()
            total_loss += loss.item() * targets.numel()
            total_values += targets.numel()
        train_loss = total_loss / total_values
        validation_loss = _coefficient_loss(dnn, validation_loader, coefficient_mean, coefficient_std, grid_size, device)
        coefficient_history["train_loss"].append(train_loss)
        coefficient_history["validation_loss"].append(validation_loss)
        print(f"DNN epoch {epoch:3d} | coefficient MSE={train_loss:.6f} | validation MSE={validation_loss:.6f}")
        if validation_loss < best_dnn_loss:
            best_dnn_loss = validation_loss
            best_dnn_state = copy.deepcopy(dnn.state_dict())
            dnn_wait = 0
        elif epoch >= min_epochs:
            dnn_wait += 1
            if dnn_wait >= patience:
                break
    last_dnn_state = copy.deepcopy(dnn.state_dict())
    if best_dnn_state is not None:
        dnn.load_state_dict(best_dnn_state)

    mlp = CoefficientToMaskMLP(coefficient_dim, grid_size * grid_size).to(device)
    mlp_optimizer = torch.optim.Adam(mlp.parameters(), lr=learning_rate)
    history = {"train_loss": [], "validation_loss": [], "validation_dice": [], "validation_iou": []}
    best_mlp_state = None
    best_validation_loss = float("inf")
    mlp_wait = 0
    for epoch in range(1, epochs + 1):
        dnn.eval()
        mlp.train()
        total_loss = total_samples = 0.0
        for gradients, masks, _ in train_loader:
            gradients = gradients.to(device, non_blocking=True)
            targets = masks.to(device, non_blocking=True).unsqueeze(1).float()
            # The DNN is frozen here, but the MLP still needs a normal tensor for backpropagation.
            with torch.no_grad():
                predicted_coefficients = dnn(gradients)
            mlp_optimizer.zero_grad(set_to_none=True)
            logits = mlp(predicted_coefficients).reshape_as(targets)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            mlp_optimizer.step()
            total_loss += loss.item() * gradients.shape[0]
            total_samples += gradients.shape[0]
        train_loss = total_loss / total_samples
        validation_loss, validation_dice, validation_iou, _ = _mask_evaluation(
            dnn, mlp, validation_loader, domain_mask, coefficient_mean, coefficient_std, device, shape_types
        )
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["validation_dice"].append(validation_dice)
        history["validation_iou"].append(validation_iou)
        print(f"MLP epoch {epoch:3d} | mask BCE={train_loss:.5f} | validation Dice={validation_dice:.4f} | validation IoU={validation_iou:.4f}")
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_mlp_state = copy.deepcopy(mlp.state_dict())
            mlp_wait = 0
        elif epoch >= min_epochs:
            mlp_wait += 1
            if mlp_wait >= patience:
                break
    last_mlp_state = copy.deepcopy(mlp.state_dict())
    if best_mlp_state is not None:
        mlp.load_state_dict(best_mlp_state)
    _, test_dice, test_iou, test_per_shape = _mask_evaluation(
        dnn, mlp, test_loader, domain_mask, coefficient_mean, coefficient_std, device, shape_types
    )
    result = TwoStageResult(
        history,
        coefficient_history,
        test_dice,
        test_iou,
        test_per_shape,
        {"dnn": best_dnn_state or last_dnn_state, "mlp": best_mlp_state or last_mlp_state},
        {"dnn": last_dnn_state, "mlp": last_mlp_state},
    )
    return dnn, mlp, result


def predict_fixed(dnn: nn.Module, mlp: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Task 7 two-stage logits and targets for the shared fixed plot."""

    dnn.eval()
    mlp.eval()
    logits_rows = []
    target_rows = []
    with torch.inference_mode():
        for gradients, masks, _ in loader:
            logits_rows.append(mlp(dnn(gradients.to(device))).reshape(-1, 1, masks.shape[-2], masks.shape[-1]).cpu())
            target_rows.append(masks.unsqueeze(1).float())
    return torch.cat(logits_rows), torch.cat(target_rows)
