"""Scores on held-out contexts; all path metrics use training-standardized returns."""
import numpy as np
from scipy.spatial.distance import cdist

def scores(x,y):
    # x: contexts x scenarios x horizon; y: one realized future per context
    crps=[]; energy=[]; variogram=[]
    for a,b in zip(x,y):
        m=len(a); w=2*np.arange(1,m+1)-m-1
        crps.append((np.abs(a-b).mean(0)-(w[:,None]*np.sort(a,axis=0)).sum(0)/m**2).mean())
        energy.append(np.linalg.norm(a-b,axis=1).mean()-.5*cdist(a,a).mean())
        i,j=np.triu_indices(len(b),1)
        variogram.append(np.mean((np.abs(b[i]-b[j])**.5-np.mean(np.abs(a[:,i]-a[:,j])**.5,axis=0))**2) if len(i) else 0.)
    return dict(crps=float(np.mean(crps)),energy=float(np.mean(energy)),variogram=float(np.mean(variogram)),coverage90=float(np.mean((y>=np.quantile(x,.05,axis=1))&(y<=np.quantile(x,.95,axis=1)))))

def kernel(a,b):
    # Multiscale kernel on ordered returns and cumulative returns, normalized by horizon.
    H=a.shape[1]; d=cdist(a,b,'sqeuclidean')/H+cdist(np.cumsum(a,1),np.cumsum(b,1),'sqeuclidean')/H**2
    return sum(np.exp(-d/(2*s*s)) for s in (.5,1.,2.))/3

def conditional_path_mmd(x,ref):
    # Paired contexts with independent oracle ensembles; biased nonnegative V-statistic.
    return float(np.mean([kernel(a,a).mean()+kernel(b,b).mean()-2*kernel(a,b).mean() for a,b in zip(x,ref)]))
