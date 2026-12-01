# FNO Inverse Gravimetry

This project reconstructs 32x32 binary masks from complex boundary-gradient measurements with a Fourier Neural Operator (FNO).

The benchmark contains balanced examples of ellipses, annuli, rectangles, and pairs of circles. Standalone filled circles are excluded because the current exterior boundary-gradient model cannot uniquely distinguish them from area-matched annuli.

## Generate Data

```powershell
python -m shapes.generate_dataset
```

This writes `shapes/benchmark.npz`, with flattened real/imaginary inputs of shape `(samples, 128)` and masks of shape `(samples, 32, 32)`.

## Train

Edit the constants at the top of `main.py`, especially `FORMULATION`, then run:

```powershell
python main.py
```

`FORMULATION` can be `"broadcast"` for PDF Formulation A or `"polar"` for PDF Formulation B. Results include model checkpoints, fixed-shape predictions, learning curves, and per-family Dice/IoU metrics under `results/<formulation>/`.
