"""Independent Monte Carlo paths; financial time in years."""
import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class Params:
    mu: float = .05
    sigma: float = .20
    dt: float = 1/252
    kappa: float = 3.
    theta: float = .04
    xi: float = .35
    rho: float = -.6

def simulate(kind, n, length, rng, p=Params(), v0=None):
    if kind not in ('bs','heston'): raise ValueError(kind)
    z = rng.standard_normal((n,length))
    if kind == 'bs':
        return (p.mu-.5*p.sigma**2)*p.dt+p.sigma*np.sqrt(p.dt)*z, None
    # Full truncation Euler for latent variance, log-Euler for price.
    v = np.full(n,p.theta) if v0 is None else np.broadcast_to(v0,(n,)).copy()
    r = np.empty_like(z)
    for j in range(length):
        vp = np.maximum(v,0)
        w = p.rho*z[:,j]+np.sqrt(1-p.rho**2)*rng.standard_normal(n)
        r[:,j]=(p.mu-.5*vp)*p.dt+np.sqrt(vp*p.dt)*z[:,j]
        v += p.kappa*(p.theta-vp)*p.dt+p.xi*np.sqrt(vp*p.dt)*w
    return r,v

def dataset(kind,n,L,H,rng,p=Params()):
    # Burn-in reduces dependence on arbitrary initial variance.
    past,v=simulate(kind,n,L+252,rng,p)
    future,_=simulate(kind,n,H,rng,p,v)
    return past[:,-L:],future,v
