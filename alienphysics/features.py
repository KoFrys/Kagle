import numpy as np, pandas as pd, pickle
TM={'A':0,'B':1,'C':2}
PK=np.array([0,.15,.3,.5,.75,1,1.4,2,3,4.5,7,15.]); K=len(PK)
WK=np.array([0,.15,.3,.6,1,1.5,2.5,4,10.]); KW=len(WK)
def hat(r,knots):
    k=len(knots); out=np.zeros(r.shape+(k,))
    for i in range(k):
        c=knots[i]
        if i>0:
            l=knots[i-1]; m=(r>=l)&(r<=c); out[...,i][m]=((r-l)/(c-l))[m]
        if i<k-1:
            u=knots[i+1]; m=(r>c)&(r<=u); out[...,i][m]=((u-r)/(u-c))[m]
        else: out[...,i][r>c]=1
    return out
NF=3*K+4*KW+4   # pair(3 src types) + walls + drag, harmonic(x,y), const? 
def feats(P,V,ty,mask):
    """P,V:(S,N,2) ty:(S,N) int, mask:(S,N) bool -> F:(S,N,2,NF)"""
    S,N,_=P.shape
    d=P[:,:,None,:]-P[:,None,:,:]
    pm=(mask[:,:,None]&mask[:,None,:])&(~np.eye(N,dtype=bool))[None]
    r=np.where(pm,np.sqrt((d**2).sum(-1)),1e9)+1e-9
    u=d/r[...,None]
    H=hat(r,PK)*pm[...,None]            # S,N,N,K
    oh=np.eye(3)[ty]*mask[...,None]      # S,N,3 (source onehot)
    pair=np.einsum('sijk,sijc,sjb->sibkc',H,u,oh)  # S,N,3,K,2
    F=np.zeros((S,N,2,NF))
    for c in range(2): F[:,:,c,:3*K]=pair[...,c].reshape(S,N,3*K)
    x=P[...,0]; y=P[...,1]
    o=3*K
    F[:,:,0,o:o+KW]=hat(x,WK); o+=KW
    F[:,:,0,o:o+KW]=-hat(10-x,WK); o+=KW
    F[:,:,1,o:o+KW]=hat(y,WK); o+=KW
    F[:,:,1,o:o+KW]=-hat(10-y,WK); o+=KW
    F[:,:,0,o]=V[...,0]; F[:,:,1,o]=V[...,1]; o+=1
    F[:,:,0,o]=x-5; F[:,:,1,o+1]=y-5; o+=2
    F[:,:,0,o]=1; F[:,:,1,o]=1
    return F
def pad(sims,maxn=14,T=80):
    ids=list(sims); S=len(ids)
    X=np.zeros((S,maxn,T,2)); ty=np.zeros((S,maxn),int); mask=np.zeros((S,maxn),bool)
    for a,s in enumerate(ids):
        x,y,t=sims[s]; n=len(t); T_=x.shape[1]
        X[a,:n,:T_,0]=x; X[a,:n,:T_,1]=y; ty[a,:n]=[TM[c] for c in t]; mask[a,:n]=True
    return ids,X,ty,mask
def load(path):
    df=pd.read_csv(path).sort_values(['sim_id','particle_id','step'])
    sims={}
    for sid,g in df.groupby('sim_id',sort=False):
        n=g.particle_id.nunique(); T=g.step.nunique()
        sims[sid]=(g.x.values.reshape(n,T),g.y.values.reshape(n,T),g.groupby('particle_id').type.first().values)
    return sims
def localfit(X,c,W):
    """X:(...,T,2) polynomial fit quad over window ending/centered; returns pos,vel,acc at c (center)"""
    h=W//2; tt=np.arange(-h,h+1.0); A=np.vander(tt,3,increasing=True); Pm=np.linalg.pinv(A)
    seg=X[...,c-h:c+h+1,:]
    return np.einsum('k,...kc->...c',Pm[0],seg),np.einsum('k,...kc->...c',Pm[1],seg),np.einsum('k,...kc->...c',2*Pm[2],seg)
def fit_theta(ids,X,ty,mask,W=9,step=2,ridge=1e-6):
    S=len(ids); h=W//2; res={}
    Fs={0:[],1:[],2:[]}; Ts={0:[],1:[],2:[]}
    for c in range(h,80-h,step):
        p,v,a=localfit(X,c,W)
        F=feats(p,v,ty,mask)
        for b in range(3):
            m=mask&(ty==b)
            Fs[b].append(F[m].reshape(-1,NF)); Ts[b].append(a[m].reshape(-1))
    th=[]
    for b in range(3):
        F=np.concatenate(Fs[b]); T=np.concatenate(Ts[b])
        A=F.T@F+ridge*len(T)*np.eye(NF)*1e-3; th.append(np.linalg.solve(A,F.T@T))
    return np.array(th)
def rollout(th,P0,V0,ty,mask,nsteps):
    """semi-implicit: v+=a ; x+=v ; reflect. returns dict step->P (relative frames after start)"""
    P=P0.copy(); V=V0.copy(); out=[]
    tho=th[ty]  # S,N,NF
    for s in range(nsteps):
        F=feats(P,V,ty,mask)
        a=np.einsum('snck,snk->snc',F,tho)
        V=V+a; P=P+V
        lo=P<0; hi=P>10
        P=np.where(lo,-P,P); P=np.where(hi,20-P,P); V=np.where(lo|hi,-V,V)
        out.append(P.copy())
    return out
