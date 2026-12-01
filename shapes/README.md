# Benchmark Shapes

This folder contains gravimetry shape definitions and matched benchmark datasets used to compare FNO formulations.

Generate all datasets together and reuse each one whenever its model is retrained. The clean, 5% noise, and 10% noise files have identical shapes, splits, and targets, so metric differences isolate the impact of input noise.

Run `python -m shapes.generate_dataset` from the project root. It creates `benchmark_clean.npz`, `benchmark_noise_05.npz`, and `benchmark_noise_10.npz`, each with 10,000 training, 1,000 validation, 1,000 test, and five fixed comparison shapes.

Each benchmark stores flattened real/imaginary gradients and one Cartesian 32x32 mask target. The five fixed comparison shapes are circle, ellipse, annulus, rectangle, and two disconnected circles.

Noise is independent zero-mean Gaussian perturbation of every real and imaginary measurement component. Its standard deviation is 0%, 5%, or 10% of the clean training-gradient RMS and is recorded in each JSON metadata file.
