"""Daily S&P 500 price index, chronological target splits and observable baselines."""
import numpy as np
import pandas as pd

def load_prices(cache, start='1990-01-01', end='2026-12-01'):
    from pathlib import Path
    path=Path(cache)
    if path.exists():
        frame=pd.read_csv(path,parse_dates=['Date']).set_index('Date'); close=frame['Close']
    else:
        import yfinance as yf
        frame=yf.download('^GSPC',start=start,end=end,auto_adjust=False,progress=False)
        if frame.empty: raise RuntimeError('Yahoo returned no data; supply a Date,Close CSV instead.')
        close=frame['Close']; close=close.iloc[:,0] if isinstance(close,pd.DataFrame) else close
        close.index.name='Date'; path.parent.mkdir(parents=True,exist_ok=True); close.rename('Close').to_csv(path)
    close=close.sort_index().loc[start:]; close=close[close.index<pd.Timestamp(end)]
    if close.index.has_duplicates or not np.isfinite(close).all() or (close<=0).any(): raise ValueError('Invalid prices')
    return close

def split_prices(close,L,H):
    r=np.diff(np.log(close.to_numpy())); n=len(r); a=int(.7*n); b=int(.85*n)
    def windows(lo,hi,stride):
        ix=np.arange(max(lo,L),hi-H+1,stride)
        if not len(ix): raise ValueError('Insufficient history for split')
        return np.stack([r[i-L:i] for i in ix]),np.stack([r[i:i+H] for i in ix]),ix
    return windows(0,a,1),windows(a,b,H),windows(b,n,H),r[:a]

def garch_fit(r):
    from scipy.optimize import minimize
    mu=r.mean(); z=(r-mu)*100; v0=z.var()
    def filt(p,z):
        w,a,b=p; v=np.empty(len(z)+1); v[0]=v0
        for i,x in enumerate(z): v[i+1]=w+a*x*x+b*v[i]
        return v
    def obj(p):
        v=filt(p,z)[:-1]; return .5*np.sum(np.log(v)+z*z/v)
    fit=minimize(obj,[.05*v0,.08,.87],bounds=[(1e-8,None),(0,.998),(0,.998)],constraints=[{'type':'ineq','fun':lambda p:.999-p[1]-p[2]}],method='SLSQP')
    if not fit.success: raise RuntimeError(f'GARCH fit failed: {fit.message}')
    return mu,fit.x,v0

def garch_paths(context,M,H,rng,fit):
    mu,(w,a,b),v0=fit; v=np.full(len(context),v0)
    for x in context.T: v=w+a*((x-mu)*100)**2+b*v
    v=np.repeat(v[:,None],M,axis=1); out=[]
    for _ in range(H):
        z=np.sqrt(v)*rng.standard_normal(v.shape); out.append(mu+z/100); v=w+a*z*z+b*v
    return np.stack(out,axis=-1)
