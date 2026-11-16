# Benchmark Shapes

This folder contains the original gravimetry shape definitions and the permanent benchmark used to compare FNO versions.

Generate the dataset once, save it here, and reuse the same training, validation, test, and fixed-shape data whenever the model is retrained. This makes a change in the reported metrics evidence that the model improved or worsened, rather than an effect of randomly generated shapes.

Run `python generate_dataset.py` once from the project root. It creates `benchmark_v1.npz` and `benchmark_v1_metadata.json` here with 10,000 training, 1,000 validation, 1,000 test, and five fixed comparison shapes. The first three counts are plainly defined at the top of `generate_dataset.py` and can also be changed with command-line options.

Both Cartesian and polar FNO experiments load this same file. They use two coordinate views of each saved physical shape, not two separately generated datasets. The five fixed comparison shapes remain: ellipse, circle, annulus, rectangle, and two disconnected circles.

The current `benchmark_v1` has `noise_sigma: 0.0`, so its saved boundary measurements are clean. Set `--noise-sigma` only when deliberately creating a new benchmark version; it adds independent Gaussian noise to the real and imaginary measurement components before the data is saved.
