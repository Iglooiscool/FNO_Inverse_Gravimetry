"""Run an FNO or GINO gravimetry experiment on the permanent benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fno_data import load_benchmark
from fno_models import build_cartesian_fno, build_input_adapter, build_output_projector, build_polar_fno
from gino_models import build_cartesian_gino, build_polar_gino
from plotting import save_fixed_benchmark_plot
from training import TrainingConfig, make_loss_weights, predict_fixed, train_model


def build_experiment_model(args: argparse.Namespace, data, device: torch.device):
    """Build a model and a common measurement-to-logit callable."""

    if args.model == "fno":
        builder = build_cartesian_fno if args.representation == "cartesian" else build_polar_fno
        model = builder(args.n_modes, args.hidden_channels, args.layers).to(device)
        adapter = build_input_adapter(
            args.representation, data.axis, data.radii, data.angles, data.measurement_points, device
        )
        return model, lambda measurements: model(adapter(measurements))

    if args.representation == "cartesian":
        model = build_cartesian_gino(
            data.axis, data.measurement_points, args.gino_latent_size, args.n_modes, args.hidden_channels, args.layers
        ).to(device)
    else:
        model = build_polar_gino(
            data.radii, data.angles, data.measurement_points, args.gino_latent_size, args.n_modes, args.hidden_channels, args.layers
        ).to(device)
    return model, model


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_benchmark(args.dataset, args.representation, args.batch_size, device.type == "cuda", args.num_workers)
    model, forward_batch = build_experiment_model(args, data, device)
    output_projector = build_output_projector(args.representation, data.axis, device)
    loss_weights = make_loss_weights(args.representation, data.axis, data.radii, device)
    domain_mask = make_loss_weights("cartesian", data.axis, data.radii, device).bool()
    result = train_model(
        model,
        forward_batch,
        data.train,
        data.validation,
        data.test,
        output_projector,
        loss_weights,
        domain_mask,
        device,
        TrainingConfig(args.epochs, args.learning_rate, args.validation_every, args.patience, args.min_epochs),
    )

    output_dir = args.output_dir / f"{args.model}_{args.representation}"
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed_logits, fixed_targets = predict_fixed(model, forward_batch, data.fixed, output_projector, device)
    metadata = json.loads(args.dataset.with_name(f"{args.dataset.stem}_metadata.json").read_text(encoding="utf-8"))
    noise_sigma = float(metadata["noise_sigma"])
    save_fixed_benchmark_plot(
        fixed_logits, fixed_targets, data.fixed_names, output_dir / "fixed_benchmark.png", args.representation, noise_sigma
    )
    torch.save(result.best_state, output_dir / "best_model.pt")
    torch.save(result.last_state, output_dir / "last_model.pt")
    summary = {
        "model": args.model,
        "representation": args.representation,
        "test_dice": result.test_dice,
        "test_iou": result.test_iou,
        "best_validation_dice": result.best_validation_dice,
        "best_validation_iou": result.best_validation_iou,
        "input_mean": data.input_mean.tolist(),
        "input_std": data.input_std.tolist(),
        "noise_sigma": noise_sigma,
        "history": result.history,
        "args": vars(args),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Test dice={result.test_dice:.4f} | test IoU={result.test_iou:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fno", "gino"), required=True)
    parser.add_argument("--representation", choices=("cartesian", "polar"), required=True)
    parser.add_argument("--dataset", type=Path, default=Path("shapes/benchmark_v1.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--n-modes", type=int, default=12)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--gino-latent-size", type=int, default=32)
    parser.add_argument("--validation-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
