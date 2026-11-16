# FNO Inverse Gravimetry

This project compares NeuralOperator models for reconstructing binary shapes from complex boundary-gradient measurements on the unit circle.

The permanent clean benchmark is stored in `shapes/benchmark_v1.npz` and contains 10,000 training, 1,000 validation, 1,000 test, and five fixed comparison shapes. Its noise level is `noise_sigma = 0.0`.

## Run Experiments

```powershell
python main.py --model fno --representation cartesian
python main.py --model fno --representation polar
python main.py --model gino --representation cartesian
python main.py --model gino --representation polar
```

FNO uses `neuralop.models.FNO`. GINO uses NeuralOperator's geometry-informed model, `neuralop.models.GINO`, with unit-circle sensor coordinates and either Cartesian or polar reconstruction queries.

Each completed run saves model checkpoints, a metric summary, and a fixed-shape reconstruction plot under `results/<model>_<representation>/`.

## GINO Smoke Test

GINO is more expensive than FNO because it maps between geometric point sets. Start with a small deterministic subset before a full run:

```powershell
python main.py --model gino --representation cartesian --epochs 1 --batch-size 8 --max-train-samples 64 --max-validation-samples 32 --max-test-samples 32 --validation-every 1 --min-epochs 1
```

GINO caches its fixed unit-circle-to-latent and latent-to-output neighbor graphs. The optional `torch-scatter` package can further accelerate graph reductions, but it must match the installed PyTorch and CUDA versions. See `requirements-gino-optional.txt`; Open3D is not used by this project's 2D GINO configuration.

## Generate a New Benchmark

The tracked benchmark should be reused for model comparisons. Only generate a new version when intentionally changing the dataset protocol:

```powershell
python generate_dataset.py --output shapes/benchmark_v2.npz --noise-sigma 0.0
```
