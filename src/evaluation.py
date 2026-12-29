"""Validation-only selection and held-out diagnostics."""
import numpy as np
from .metrics import scores,kernel

def calibrate(x,y):
    center=x.mean(1,keepdims=True)
    grid=np.linspace(.8,1.5,15)
    return float(min(grid,key=lambda k:scores(center+k*(x-center),y)['crps']))

def scale(x,k):
    center=x.mean(1,keepdims=True); return center+k*(x-center)

def joint_mmd(x,y,c):
    kc=kernel(c,c)
    return float(np.mean([np.mean(kc*(kernel(z,z)+kernel(y,y)-2*kernel(z,y))) for z in x[:,:32].transpose(1,0,2)]))

def drawdown(x):
    p=np.exp(np.concatenate([np.zeros((*x.shape[:-1],1)),x.cumsum(-1)],axis=-1))
    return (1-p/np.maximum.accumulate(p,axis=-1)).max(-1)

def diagnostics(x,y,c):
    total=x.sum(-1); actual=y.sum(-1); q=np.quantile(total,.05,axis=1)
    def corr(a,b):
        return float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>0 else float('nan')
    def acf(a,lag):
        return corr(a[...,:-lag].ravel(),a[...,lag:].ravel())
    return dict(cumulative_std=float(total.std()),actual_cumulative_std=float(actual.std()),cumulative_coverage=float(np.mean((actual>=q)&(actual<=np.quantile(total,.95,axis=1)))),vol_corr=corr(c.std(-1),x.std(-1).mean(1)),actual_vol_corr=corr(c.std(-1),y.std(-1)),mdd_mean=float(drawdown(x).mean()),mdd95=float(np.quantile(drawdown(x),.95)),actual_mdd95=float(np.quantile(drawdown(y),.95)),var95_breach=float(np.mean(actual<q)),es95_loss=float(np.mean([ -a[a<=b].mean() for a,b in zip(total,q)])),**{f'acf_squared_{i}':acf(x*x,i) for i in range(1,min(6,x.shape[-1]))},**{f'acf_return_{i}':acf(x,i) for i in range(1,min(6,x.shape[-1]))})

def paired_ci(x,z,y,block=1,seed=42,B=5000):
    d=np.array([scores(a[None],b[None])['crps']-scores(e[None],b[None])['crps'] for a,e,b in zip(x,z,y)])
    rng=np.random.default_rng(seed); n=len(d); block=min(block,n)
    ix=(rng.integers(n,size=(B,int(np.ceil(n/block)),1))+np.arange(block))%n
    boot=d[ix.reshape(B,-1)[:,:n]].mean(1)
    return [float(d.mean()),*map(float,np.quantile(boot,[.025,.975]))]
