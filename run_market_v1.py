import argparse,json,csv
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.market import load_prices,split_prices,garch_fit,garch_paths
from src.diffusion_v1 import Predictor,train,sample
from src.metrics import scores,kernel

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',default='data/sp500.csv'); p.add_argument('--start',default='1990-01-01'); p.add_argument('--end',default='2026-12-01'); p.add_argument('--lookback',type=int,default=60); p.add_argument('--horizon',type=int,default=20); p.add_argument('--epochs',type=int,default=100); p.add_argument('--steps',type=int,default=500); p.add_argument('--scenarios',type=int,default=128); p.add_argument('--seed',type=int,default=42); p.add_argument('--out',default='results/sp500'); a=p.parse_args(); torch.set_num_threads(2)
    L,H,M=a.lookback,a.horizon,a.scenarios
    if min(L,H,M,a.epochs,a.steps)<2: p.error('sizes must be >=2')
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(a.seed)
    close=load_prices(a.csv,a.start,a.end); (c,y,_),(cv,yv,_),(ct,yt,ix),r=split_prices(close,L,H); mu,sd=r.mean(),r.std(); norm=lambda x:(x-mu)/sd; tensor=lambda x:torch.tensor(norm(x),dtype=torch.float32)
    fit=garch_fit(r); candidates={'empirical':norm(y[rng.integers(len(y),size=(len(ct),M))]),'gaussian':rng.standard_normal((len(ct),M,H)),'garch':norm(garch_paths(ct,M,H,rng,fit))}
    for mode in ('conditional','unconditional'):
        torch.manual_seed(a.seed); model=Predictor(L,H); cc,ccv,cct=map(tensor,(c,cv,ct))
        if mode=='unconditional': cc,ccv,cct=map(torch.zeros_like,(cc,ccv,cct))
        hist=train(model,cc,tensor(y),ccv,tensor(yv),a.epochs,a.seed+1); np.savetxt(root/f'{mode}_loss.csv',hist,delimiter=',',header='epoch,train,val',comments=''); torch.save({'state':model.state_dict(),'mean':mu,'std':sd,'L':L,'H':H},root/f'{mode}.pt'); candidates[mode]=sample(model,cct,H,M,a.steps,a.seed+2)
    rows=[]; actual=norm(yt)
    for name,x in candidates.items():
        # Joint context/path kernel MMD: one independent generated draw per context, averaged over draws.
        kc=kernel(norm(ct),norm(ct)); vals=[]
        for j in range(min(M,32)):
            z=x[:,j,:]; vals.append(np.mean(kc*(kernel(z,z)+kernel(actual,actual)-2*kernel(z,actual))))
        rows.append(dict(model=name,**scores(x,actual),joint_mmd2=float(np.mean(vals)),std_return=float((x*sd+mu).std())))
    with (root/'metrics.csv').open('w') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (root/'config.json').write_text(json.dumps({**vars(a),'first_price':str(close.index[0]),'last_price':str(close.index[-1]),'test_contexts':len(ct),'garch':fit[1].tolist(),'mean':mu,'std':sd},indent=2)); np.savez_compressed(root/'scenarios.npz',context=ct,actual=yt,dates=close.index[ix].astype(str).to_numpy(dtype=str),**{k:x*sd+mu for k,x in candidates.items()})
    j=len(ct)-1; t=np.arange(H+1); fig,ax=plt.subplots(); s0=close.iloc[ix[j]]
    for name in ('conditional','unconditional','garch'):
        z=s0*np.exp(np.column_stack((np.zeros(M),np.cumsum(candidates[name][j]*sd+mu,axis=1)))); lo,mid,hi=np.quantile(z,[.05,.5,.95],axis=0); ax.plot(t,mid,label=name); ax.fill_between(t,lo,hi,alpha=.12)
    ax.plot(t,s0*np.exp(np.r_[0,np.cumsum(yt[j])]),'k--',label='realized'); ax.set(xlabel='Trading day',ylabel='S&P 500 index points'); ax.legend(); fig.tight_layout(); fig.savefig(root/'fan.png'); plt.close(fig)
    print(rows)
if __name__=='__main__': main()
