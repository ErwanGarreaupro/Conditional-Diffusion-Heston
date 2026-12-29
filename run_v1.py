import argparse,json,csv
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data import dataset,simulate,Params
from src.diffusion_v1 import Predictor,train,sample
from src.metrics import scores,conditional_path_mmd

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--process',choices=['bs','heston','both'],default='both'); ap.add_argument('--train',type=int,default=12000); ap.add_argument('--val',type=int,default=1500); ap.add_argument('--test',type=int,default=128); ap.add_argument('--epochs',type=int,default=60); ap.add_argument('--steps',type=int,default=300); ap.add_argument('--scenarios',type=int,default=64); ap.add_argument('--lookback',type=int,default=60); ap.add_argument('--horizon',type=int,default=20); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--out',default='results'); a=ap.parse_args()
    if min(a.train,a.val,a.test,a.epochs,a.steps,a.scenarios,a.lookback,a.horizon)<2: ap.error('all sizes must be >=2')
    torch.set_num_threads(2); root=Path(a.out); root.mkdir(parents=True,exist_ok=True); p=Params(); (root/'config.json').write_text(json.dumps({**vars(a),'sde':vars(p)},indent=2)); rows=[]
    for kind in (['bs','heston'] if a.process=='both' else [a.process]):
        rng=np.random.default_rng(a.seed); L,H,M=a.lookback,a.horizon,a.scenarios
        c,y,_=dataset(kind,a.train,L,H,rng,p); cv,yv,_=dataset(kind,a.val,L,H,rng,p); ct,yt,v=dataset(kind,a.test,L,H,rng,p)
        mu,sd=c.mean(),c.std(); norm=lambda x:(x-mu)/sd; tensor=lambda x:torch.tensor(norm(x),dtype=torch.float32)
        # Oracle sees latent variance in Heston: not a fair observable-information competitor.
        def oracle():
            r,_=simulate(kind,a.test*M,H,rng,p,None if v is None else np.repeat(v,M)); return norm(r).reshape(a.test,M,H)
        ref=oracle(); candidates={'oracle':oracle()}
        # Observable baseline: unconditional empirical paths from training.
        candidates['empirical']=norm(y[rng.integers(len(y),size=(a.test,M))])
        for mode in ('conditional','unconditional'):
            torch.manual_seed(a.seed); model=Predictor(L,H); cc,ccv,cct=map(tensor,(c,cv,ct))
            if mode=='unconditional': cc,ccv,cct=map(torch.zeros_like,(cc,ccv,cct))
            hist=train(model,cc,tensor(y),ccv,tensor(yv),a.epochs,a.seed+1)
            np.savetxt(root/f'{kind}_{mode}_loss.csv',hist,delimiter=',',header='epoch,train,val',comments=''); torch.save({'state':model.state_dict(),'mean':mu,'std':sd,'L':L,'H':H},root/f'{kind}_{mode}.pt')
            candidates[mode]=sample(model,cct,H,M,a.steps,a.seed+2)
        for name,x in candidates.items():
            row=dict(process=kind,model=name,**scores(x,norm(yt)),path_mmd2=conditional_path_mmd(x,ref),mean_return=float((x*sd+mu).mean()),std_return=float((x*sd+mu).std())); rows.append(row); print(row,flush=True)
        np.savez_compressed(root/f'{kind}_scenarios.npz',context=ct,actual=yt,**{k:x*sd+mu for k,x in candidates.items()})
        fig,ax=plt.subplots(); j=int(np.argmax(np.std(ct,axis=1))); t=np.arange(H+1)
        for name in ('oracle','conditional','unconditional'):
            prices=100*np.exp(np.column_stack((np.zeros(M),np.cumsum(candidates[name][j]*sd+mu,axis=1)))); lo,mid,hi=np.quantile(prices,[.05,.5,.95],axis=0); ax.plot(t,mid,label=name); ax.fill_between(t,lo,hi,alpha=.12)
        ax.plot(t,100*np.exp(np.r_[0,np.cumsum(yt[j])]),'k--',label='realized'); ax.set(xlabel='Financial day',ylabel='Price (initial 100)',title=f'{kind}: high past volatility context'); ax.legend(); fig.tight_layout(); fig.savefig(root/f'{kind}_fan.png'); plt.close(fig)
    with (root/'metrics.csv').open('w') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
