"""Step 1: derivative matching. Smooth trajectories with a local quadratic fit,
regress accelerations on force features (pair kernels per type pair, walls,
drag, harmonic pull). Gives the initial parameters for step 2."""
import argparse, numpy as np
from alienphysics.features import load, pad, fit_theta
ap = argparse.ArgumentParser(); ap.add_argument('--data', default='data'); ap.add_argument('--out', default='weights/theta_regression.npy')
a = ap.parse_args()
sims = load(f'{a.data}/train.csv')
ids, X, ty, m = pad(sims)
th = fit_theta(ids, X, ty, m)
np.save(a.out, th); print('saved', a.out, th.shape)
