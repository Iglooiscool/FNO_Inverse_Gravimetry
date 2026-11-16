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
        settings = {
            "n_modes": args.n_modes or 16,
            "hidden_channels": args.hidden_channels or 32,
            "layers": args.layers or 4,
        }
        model = builder(settings["n_modes"], settings["hidden_channels"], settings["layers"]).to(device)
        adapter = build_input_adapter(
            args.representation, data.axis, data.radii, data.angles, data.measurement_points, device
        )
        return model, lambda measurements: model(adapter(measurements)), settings

    settings = {
        "latent_size": args.gino_latent_size,
        "n_modes": args.n_modes or 8,
        "hidden_channels": args.hidden_channels or 16,
        "layers": args.layers or 3,
        "input_radius": args.gino_input_radius,
        "output_radius": args.gino_output_radius,
        "use_torch_scatter": args.gino_use_torch_scatter,
    }
    if args.representation == "cartesian":
        model = build_cartesian_gino(
            data.axis,
            data.measurement_points,
            latent_size=settings["latent_size"],
            n_modes=settings["n_modes"],
            hidden_channels=settings["hidden_channels"],
            n_layers=settings["layers"],
            input_radius=settings["input_radius"],
            output_radius=settings["output_radius"],
            use_torch_scatter=settings["use_torch_scatter"],
        ).to(device)
    else:
        model = build_polar_gino(
            data.radii,
            data.angles,
            data.measurement_points,
            latent_size=settings["latent_size"],
            n_modes=settings["n_modes"],
            hidden_channels=settings["hidden_channels"],
            n_layers=settings["layers"],
            input_radius=settings["input_radius"],
            output_radius=settings["output_radius"],
            use_torch_scatter=settings["use_torch_scatter"],
        ).to(device)
    settings["neighbor_stats"] = model.neighbor_stats
    return model, model, settings


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_benchmark(
        args.dataset,
        args.representation,
        args.batch_size,
        device.type == "cuda",
        args.num_workers,
        args.max_train_samples,
        args.max_validation_samples,
        args.max_test_samples,
    )
    model, forward_batch, model_settings = build_experiment_model(args, data, device)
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
        "model_settings": model_settings,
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
    parser.add_argument("--n-modes", type=int)
    parser.add_argument("--hidden-channels", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--gino-latent-size", type=int, default=16)
    parser.add_argument("--gino-input-radius", type=float, default=0.14)
    parser.add_argument("--gino-output-radius", type=float, default=0.10)
    parser.add_argument("--gino-use-torch-scatter", action="store_true")
    parser.add_argument("--validation-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
