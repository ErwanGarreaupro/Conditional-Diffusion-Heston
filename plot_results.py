import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('directory'); a=p.parse_args(); root=Path(a.directory); d=np.load(root/'scenarios.npz'); y=d['actual']; names=[k for k in d.files if d[k].ndim==3]; j=int(np.argmax(d['context'].std(1))); fig,ax=plt.subplots()
for k in names:
    x=d[k][j]; price=100*np.exp(np.c_[np.zeros(len(x)),x.cumsum(1)]); lo,mid,hi=np.quantile(price,[.05,.5,.95],axis=0); ax.plot(mid,label=k); ax.fill_between(np.arange(len(mid)),lo,hi,alpha=.12)
ax.plot(100*np.exp(np.r_[0,y[j].cumsum()]),'k--',label='actual'); ax.legend(); ax.set(xlabel='Day',ylabel='Price (base 100)'); fig.tight_layout(); fig.savefig(root/'fan.png'); plt.close(fig)
fig,ax=plt.subplots(); ax.hist(y.sum(1),bins=15,density=True,histtype='step',label='actual');
for k in names: ax.hist(d[k].sum(-1).ravel(),bins=40,density=True,histtype='step',label=k)
ax.legend(); ax.set(xlabel='Cumulative log return',ylabel='Density'); fig.tight_layout(); fig.savefig(root/'cumulative.png'); plt.close(fig)
