"""Step 2: refine parameters by minimising multi-step rollout MSE (JAX + Adam).
Training starts from frame 29 (horizon 50) and frame 9 (horizon 70) of train records.
Run several times with --resume to continue (about 3 s per 10 iterations on 1 CPU)."""
import argparse, os, pickle, time, numpy as np, jax, jax.numpy as jnp, optax
from alienphysics.features import load, pad
from alienphysics.dynamics import rollout, init_state, params_from_th
ap = argparse.ArgumentParser()
ap.add_argument('--data', default='data'); ap.add_argument('--theta', default='weights/theta_regression.npy')
ap.add_argument('--out', default='weights/params.pkl'); ap.add_argument('--iters', type=int, default=600)
ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--batch', type=int, default=96)
ap.add_argument('--val', type=int, default=250, help='hold out the last N train records for validation (0 = use all)')
ap.add_argument('--resume', action='store_true'); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
_, X, ty, m = pad(load(f'{a.data}/train.csv'))
nv = a.val
Xtr, tytr, mtr = (X[:-nv], ty[:-nv], m[:-nv]) if nv else (X, ty, m)
if nv: Xva, tyva, mva = X[-nv:], ty[-nv:], m[-nv:]
params = (jax.tree.map(jnp.array, pickle.load(open(a.out, 'rb'))) if a.resume and os.path.exists(a.out)
          else params_from_th(np.load(a.theta)))

def loss_fn(params, P0, V0, ty, mask, Xt, c, H):
    Ps = rollout(params, P0, V0, ty, mask, H)
    tgt = jnp.moveaxis(Xt[:, :, c+1:c+1+H, :], 2, 0)
    err = ((Ps - tgt)**2).sum(-1) * mask[None]
    w = (jnp.arange(H) >= 9)[:, None, None]
    return (err * w).sum() / (w.sum() * mask.sum()) / 2

def evalv(params):
    P0, V0 = init_state(Xva, 29)
    Ps = np.array(rollout(params, jnp.array(P0), jnp.array(V0), jnp.array(tyva), jnp.array(mva), 50))
    e = [((Ps[s-30] - Xva[:, :, s, :])**2).sum(-1)[mva].mean() / 2 for s in [40, 50, 60, 75]]
    return float(np.sqrt(np.mean(e)))

opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr)); st = opt.init(params)
def mk(c, H):
    @jax.jit
    def f(params, st, P0, V0, ty, mask, Xt):
        l, g = jax.value_and_grad(loss_fn)(params, P0, V0, ty, mask, Xt, c, H)
        up, st = opt.update(g, st, params); return optax.apply_updates(params, up), st, l
    return f
f29, f9 = mk(29, 50), mk(9, 70)
rng = np.random.default_rng(a.seed); t0 = time.time()
for it in range(a.iters):
    b = rng.choice(len(Xtr), a.batch, replace=False); c = 29 if it % 2 == 0 else 9
    P0, V0 = init_state(Xtr[b], c)
    params, st, l = (f29 if c == 29 else f9)(params, st, jnp.array(P0), jnp.array(V0), jnp.array(tytr[b]), jnp.array(mtr[b]), jnp.array(Xtr[b]))
    if it % 20 == 0: print(it, 'train rmse', float(np.sqrt(l)), f'{time.time()-t0:.0f}s', flush=True)
    if nv and it % 100 == 99: print('  val RMSE (frames 40/50/60/75):', evalv(params), flush=True)
pickle.dump(jax.tree.map(np.array, params), open(a.out, 'wb')); print('saved', a.out)
