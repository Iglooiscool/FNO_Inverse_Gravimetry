"""Train one Task 3 FNO gravimetry reconstruction model."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from dnn_mlp_model import CoefficientToMaskMLP, GradientToCoefficientDNN, coefficient_features, predict_fixed as predict_two_stage_fixed, train_two_stage
from fno_data import load_benchmark
from fno_models import build_fno, to_fno_input_broadcast, to_fno_input_polar, to_fno_output
from plotting import save_fixed_benchmark_plot, save_training_history
from training import TrainingConfig, make_domain_mask, predict_fixed, train_model


DATASET_PATH = Path("shapes/benchmark_noise_05.npz")
MODEL = "dnn_mlp"  # "fno" or "dnn_mlp"
FORMULATION = "broadcast"  # "broadcast" or "polar"
EXPERIMENT_NAME = "dnn_mlp_clean"
OUTPUT_DIRECTORY = Path("results")
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
N_MODES = 16
HIDDEN_CHANNELS = 64
N_LAYERS = 4
VALIDATION_EVERY = 5
PATIENCE = 10
MIN_EPOCHS = 20
SEED = 42


def select_transform(formulation: str):
    if formulation == "broadcast":
        return to_fno_input_broadcast
    if formulation == "polar":
        return to_fno_input_polar
    raise ValueError("FORMULATION must be 'broadcast' or 'polar'")


def run_dnn_mlp(data, domain_mask: torch.Tensor, device: torch.device) -> None:
    """Train the Task 7 DNN-to-coefficient then MLP-to-mask baseline."""

    gradients, masks, _ = next(iter(data.train))
    coefficient_dim = coefficient_features(masks[:8].to(device), data.grid_size).shape[1]
    dnn = GradientToCoefficientDNN(gradients.shape[1], coefficient_dim).to(device)
    mlp = CoefficientToMaskMLP(coefficient_dim, data.grid_size * data.grid_size).to(device)
    with torch.inference_mode():
        coefficients = dnn(gradients[:8].to(device))
        predictions = mlp(coefficients).reshape(8, 1, data.grid_size, data.grid_size)
    assert coefficients.shape == (8, coefficient_dim)
    assert predictions.shape == (8, 1, data.grid_size, data.grid_size)
    print(f"DNN input shape: {gradients[:8].shape}\nCoefficient shape: {coefficients.shape}\nMLP output shape: {predictions.shape}\nTwo-stage forward pass succeeded.")

    torch.manual_seed(SEED)
    dnn, mlp, result = train_two_stage(
        data.train,
        data.validation,
        data.test,
        domain_mask,
        device,
        data.shape_types,
        data.grid_size,
        EPOCHS,
        BATCH_SIZE,
        LEARNING_RATE,
        PATIENCE,
        MIN_EPOCHS,
    )
    output_directory = OUTPUT_DIRECTORY / EXPERIMENT_NAME
    output_directory.mkdir(parents=True, exist_ok=True)
    fixed_logits, fixed_targets = predict_two_stage_fixed(dnn, mlp, data.fixed, device)
    save_fixed_benchmark_plot(fixed_logits.numpy(), fixed_targets.numpy(), data.shape_types, output_directory / "fixed_benchmark.png", MODEL)
    save_training_history(result.history, output_directory / "training_history.png")
    torch.save(result.best_state, output_directory / "best_model.pt")
    torch.save(result.last_state, output_directory / "last_model.pt")
    summary = {
        "model": MODEL,
        "test_dice": result.test_dice,
        "test_iou": result.test_iou,
        "test_per_shape": result.test_per_shape,
        "coefficient_history": result.coefficient_history,
        "history": result.history,
    }
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Test Dice={result.test_dice:.4f} | Test IoU={result.test_iou:.4f}")


def main() -> None:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_benchmark(DATASET_PATH, BATCH_SIZE)
    domain_mask = make_domain_mask(data.grid_size, device)
    if MODEL == "dnn_mlp":
        run_dnn_mlp(data, domain_mask, device)
        return
    if MODEL != "fno":
        raise ValueError("MODEL must be 'fno' or 'dnn_mlp'")
    transform = select_transform(FORMULATION)
    model = build_fno(N_MODES, HIDDEN_CHANNELS, N_LAYERS).to(device)

    gradients, masks, _ = next(iter(data.train))
    inputs = transform(gradients[:8].to(device))
    targets = to_fno_output(masks[:8].to(device))
    with torch.inference_mode():
        predictions = model(inputs)
    assert inputs.shape == (8, 2, data.grid_size, data.grid_size)
    assert predictions.shape == targets.shape
    print(f"Input shape: {inputs.shape}\nOutput shape: {predictions.shape}\nTarget shape: {targets.shape}\nForward pass succeeded.")

    result = train_model(
        model,
        transform,
        data.train,
        data.validation,
        data.test,
        domain_mask,
        device,
        data.shape_types,
        TrainingConfig(EPOCHS, LEARNING_RATE, VALIDATION_EVERY, PATIENCE, MIN_EPOCHS),
    )
    output_directory = OUTPUT_DIRECTORY / EXPERIMENT_NAME
    output_directory.mkdir(parents=True, exist_ok=True)
    fixed_logits, fixed_targets = predict_fixed(model, transform, data.fixed, device)
    save_fixed_benchmark_plot(fixed_logits, fixed_targets, data.shape_types, output_directory / "fixed_benchmark.png", FORMULATION)
    save_training_history(result.history, output_directory / "training_history.png")
    torch.save(result.best_state, output_directory / "best_model.pt")
    torch.save(result.last_state, output_directory / "last_model.pt")
    summary = {
        "formulation": FORMULATION,
        "test_dice": result.test_dice,
        "test_iou": result.test_iou,
        "test_per_shape": result.test_per_shape,
        "history": result.history,
    }
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Test Dice={result.test_dice:.4f} | Test IoU={result.test_iou:.4f}")
    for name, metrics in result.test_per_shape.items():
        print(f"{name}: Dice={metrics['dice']:.4f} | IoU={metrics['iou']:.4f}")


if __name__ == "__main__":
    main()
