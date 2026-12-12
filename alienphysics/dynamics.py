import numpy as np, jax, jax.numpy as jnp, optax, pickle, time, sys
from .features import pad, PK, WK, K, KW, localfit
jax.config.update('jax_enable_x64',False)
PKj=jnp.array(PK,jnp.float32); WKj=jnp.array(WK,jnp.float32)
def interp_tab(r,knots,tab):
    """r any shape; tab (...,K) already gathered per element as (r.shape+(K,)) -> too big. instead pass idx/weights"""
    pass
def lin_idx(r,knots):
    k=knots.shape[0]
    i=jnp.clip(jnp.searchsorted(knots,r)-1,0,k-2)
    lo=knots[i]; hi=knots[i+1]
    w=jnp.clip((r-lo)/(hi-lo),0.,1.)
    return i,w
def accel(params,P,V,ty,mask):
    S,N,_=P.shape
    d=P[:,:,None,:]-P[:,None,:,:]
    pm=(mask[:,:,None]&mask[:,None,:])&(~jnp.eye(N,dtype=bool))[None]
    r2=(d**2).sum(-1)
    r=jnp.sqrt(jnp.where(pm,r2,1.0))
    u=d/r[...,None]
    i,w=lin_idx(r,PKj)
    tab=params['pair']  # 3,3,K
    ti=ty[:,:,None]*jnp.ones((1,1,N),int); tj=ty[:,None,:]*jnp.ones((1,N,1),int)
    f=tab[ti,tj,i]*(1-w)+tab[ti,tj,i+1]*w
    f=jnp.where(pm,f,0.)
    if 'rel' in params:
        dv=V[:,None,:,:]-V[:,:,None,:]
        g=params['rel'][ti,tj,i]*(1-w)+params['rel'][ti,tj,i+1]*w
        g=jnp.where(pm,g,0.)
        a_rel=(g[...,None]*dv).sum(2)
    else: a_rel=0.
    a=(f[...,None]*u).sum(2)+a_rel
    # walls: tab (3,4,KW)
    x=P[...,0]; y=P[...,1]
    wt=params['wall']
    def wallf(dist,wi,sign,comp):
        j,ww=lin_idx(dist,WKj)
        val=wt[ty,wi,j]*(1-ww)+wt[ty,wi,j+1]*ww
        return val*sign
    ax=wallf(x,0,1.,0)+wallf(10-x,1,-1.,0)
    ay=wallf(y,2,1.,1)+wallf(10-y,3,-1.,1)
    a=a+jnp.stack([ax,ay],-1)
    a=a+params['drag'][ty][...,None]*V
    a=a+params['harm'][ty]*(P-5.)
    return a
def step(params,state,ty,mask):
    P,V=state
    a=accel(params,P,V,ty,mask)
    V=V+a; P=P+V
    lo=P<0; hi=P>10
    P=jnp.where(lo,-P,P); P=jnp.where(hi,20-P,P); V=jnp.where(lo|hi,-V,V)
    return (P,V)
def rollout(params,P0,V0,ty,mask,T):
    f=jax.checkpoint(lambda s,_: (lambda n:(n,n[0]))(step(params,s,ty,mask)))
    _,Ps=jax.lax.scan(f,(P0,V0),None,length=T)
    return Ps  # T,S,N,2
def init_state(X,c,W=10):
    tt=np.arange(-(W-1),1.0); A=np.vander(tt,3,increasing=True); Pm=np.linalg.pinv(A)
    seg=X[:,:,c-W+1:c+1,:]
    return np.einsum('k,snkc->snc',Pm[0],seg).astype(np.float32),np.einsum('k,snkc->snc',Pm[1],seg).astype(np.float32)
def params_from_th(th):
    th=np.asarray(th); pair=np.zeros((3,3,K)); wall=np.zeros((3,4,KW))
    for b in range(3):
        pair[b]=th[b,:3*K].reshape(3,K)
        for w in range(4): wall[b,w]=th[b,3*K+w*KW:3*K+(w+1)*KW]
    drag=th[:,4*KW+3*K]; harm=np.stack([th[:,4*KW+3*K+1],th[:,4*KW+3*K+2]],-1)
    return dict(pair=jnp.array(pair,jnp.float32),wall=jnp.array(wall,jnp.float32),drag=jnp.array(drag,jnp.float32),harm=jnp.array(harm,jnp.float32))


def rollout_noisy(params, P0, V0, ty, mask, T, sig, key, M):
    """Ensemble of M stochastic rollouts (random velocity kicks of std `sig`),
    averaged over the ensemble -> conditional-mean forecast (optimal for RMSE).
    Returns array (T, S, N, 2) of positions at steps 1..T after the start state."""
    S, N, _ = P0.shape
    P0 = jnp.repeat(P0, M, 0); V0 = jnp.repeat(V0, M, 0)
    ty = jnp.repeat(ty, M, 0); mask = jnp.repeat(mask, M, 0)

    def f(carry, k):
        P, V = carry
        a = accel(params, P, V, ty, mask)
        V = V + a + sig * jax.random.normal(k, V.shape)
        P = P + V
        lo = P < 0; hi = P > 10
        P = jnp.where(lo, -P, P); P = jnp.where(hi, 20 - P, P)
        V = jnp.where(lo | hi, -V, V)
        return (P, V), P

    _, Ps = jax.lax.scan(f, (P0, V0), jax.random.split(key, T))
    return Ps.reshape(T, S, M, N, 2).mean(2)
