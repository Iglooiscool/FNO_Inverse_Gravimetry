# FNO Inverse Gravimetry

This project reconstructs 32x32 binary masks from complex boundary-gradient measurements with a Fourier Neural Operator (FNO).

The benchmark contains circles (10%), ellipses (15%), annuli (25%), rectangles (25%), and pairs of circles (25%).

## Generate Data

```powershell
python -m shapes.generate_dataset
```

This writes matched `benchmark_clean.npz`, `benchmark_noise_05.npz`, and `benchmark_noise_10.npz` files. They share exactly the same shapes and masks; only their boundary measurements differ. Noise is added independently to every real and imaginary value, using standard deviations of 0%, 5%, and 10% of the clean training-gradient RMS.

## Train

Edit `DATASET_PATH`, `MODEL`, `FORMULATION`, and `EXPERIMENT_NAME` at the top of `main.py`, then run:

```powershell
python main.py
```

`FORMULATION` can be `"broadcast"` or `"polar"`. Broadcast preserves the full real and imaginary signals by placing them along complementary grid axes; polar maps values to Cartesian pixels by polar angle. Results include model checkpoints, fixed-shape predictions, learning curves, and per-family Dice/IoU metrics under `results/<experiment_name>/`.

Set `MODEL = "dnn_mlp"` to run the Task 7 two-stage baseline on the same data. Its DNN maps 128 gradient features to 18 real/imaginary coefficient features, then its MLP maps those predicted coefficients to a 32x32 mask. `FORMULATION` is ignored for this model.
