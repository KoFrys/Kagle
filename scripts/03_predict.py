"""Step 3: forecast test records and write submission.csv.
Start state = local quadratic fit over frames 20-29; then an ensemble of stochastic
rollouts (kick std 0.0035/frame) is averaged -> conditional mean."""
import argparse, pickle, numpy as np, pandas as pd, jax, jax.numpy as jnp
from alienphysics.features import load, pad
from alienphysics.dynamics import init_state, rollout_noisy
ap = argparse.ArgumentParser()
ap.add_argument('--data', default='data'); ap.add_argument('--params', default='weights/params.pkl')
ap.add_argument('--out', default='submission.csv'); ap.add_argument('--sig', type=float, default=0.0035)
ap.add_argument('--members', type=int, default=48); ap.add_argument('--seed', type=int, default=11)
a = ap.parse_args()
params = jax.tree.map(jnp.array, pickle.load(open(a.params, 'rb')))
ids, X, ty, m = pad(load(f'{a.data}/test.csv'), T=30)
P0, V0 = init_state(X, 29)
Ps = np.array(jax.jit(lambda P0, V0, k: rollout_noisy(params, P0, V0, jnp.array(ty), jnp.array(m), 81, a.sig, k, a.members))(
    jnp.array(P0), jnp.array(V0), jax.random.PRNGKey(a.seed)))      # index h-1 = frame 29+h
idx = {s: i for i, s in enumerate(ids)}
sub = pd.read_csv(f'{a.data}/sample_submission.csv')
p = sub.id.str.extract(r'(?P<sim>te\d+)_p(?P<pid>\d+)_s(?P<step>\d+)_(?P<c>[xy])')
sub['value'] = np.clip(Ps[p.step.astype(int).values - 30, p.sim.map(idx).values, p.pid.astype(int).values, (p.c == 'y').astype(int).values], 0, 10)
sub.to_csv(a.out, index=False); print('wrote', a.out, sub.shape)
