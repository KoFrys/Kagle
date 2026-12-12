# Alien physics (Kaggle) — solution

Predict positions of particles (types A/B/C) at frames 40, 50, 60, 75, 90, 110 from frames 0–29. Metric: RMSE.

## Findings
* Cyclic "chase" interaction: A is attracted to B, B to C, C to A; the chased type is repelled by its chaser (non-reciprocal, short range, < ~2 units).
* Weak linear drag, weak pull to the centre, elastic walls, plus a soft repulsive zone at the top wall.
* Dynamics are **stochastic**: random velocity kicks (std ≈ 0.0035 per frame per axis) on top of measurement noise (≈ 0.010). This sets a floor on long-horizon accuracy, so the final forecast is the mean of an ensemble of stochastic rollouts (conditional mean = RMSE-optimal).
* No drift of the parameters with `day` was found in train.

## Method
1. `01_fit_regression.py` – derivative matching: local quadratic smoothing, least squares on force features (piecewise-linear kernels in distance per type pair, wall kernels, drag, harmonic term).
2. `02_train_rollout.py` – JAX/Adam fine-tuning of the same parameters on multi-step rollout MSE (starts at frames 9 and 29, horizons 50/70).
3. `03_predict.py` – initial state from a quadratic fit of the last 10 observed frames, ensemble of 48 stochastic rollouts, average.

Local validation (last 250 train records, start frames 0–29, targets 40/50/60/75): RMSE ≈ 0.49 vs ≈ 0.79 for the constant-velocity baseline.
Frames 90/110 cannot be validated on train (it ends at frame 79).

## Run
```bash
pip install -r requirements.txt
export PYTHONPATH=.            # data/ must contain train.csv, test.csv, sample_submission.csv
python scripts/01_fit_regression.py
python scripts/02_train_rollout.py --iters 900 --lr 3e-4            # repeat with --resume --lr 8e-5 to fine-tune
python scripts/03_predict.py                                        # -> submission.csv
```
`weights/params.pkl` holds the trained parameters, so step 3 alone reproduces the submission (up to Monte-Carlo noise).
CPU only; the whole pipeline takes about 10–15 minutes.
