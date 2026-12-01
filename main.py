"""Train one Task 3 FNO gravimetry reconstruction model."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from fno_data import load_benchmark
from fno_models import build_fno, to_fno_input_broadcast, to_fno_input_polar, to_fno_output
from plotting import save_fixed_benchmark_plot, save_training_history
from training import TrainingConfig, make_domain_mask, predict_fixed, train_model


DATASET_PATH = Path("shapes/benchmark.npz")
FORMULATION = "polar"  # "broadcast" or "polar"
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


def main() -> None:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_benchmark(DATASET_PATH, BATCH_SIZE)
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

    domain_mask = make_domain_mask(data.grid_size, device)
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
    output_directory = OUTPUT_DIRECTORY / FORMULATION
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
