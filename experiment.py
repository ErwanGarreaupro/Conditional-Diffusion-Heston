"""One reproducible experiment; architecture and sampler selected on validation only."""
import argparse,json,csv
from pathlib import Path
import numpy as np
import torch
from src.data import dataset,simulate,Params
from src.market import load_prices,split_prices,garch_fit,garch_paths
from src.diffusion import Predictor,train,sample
from src.architecture import ContextPredictor
from src.metrics import scores,conditional_path_mmd
from src.evaluation import calibrate,scale,joint_mmd,diagnostics,paired_ci

def main():
    p=argparse.ArgumentParser(); p.add_argument('--process',choices=['bs','heston','sp500'],required=True); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=42); p.add_argument('--train',type=int,default=12000); p.add_argument('--val',type=int,default=1500); p.add_argument('--test',type=int,default=128); p.add_argument('--epochs',type=int,default=100); p.add_argument('--scenarios',type=int,default=128); p.add_argument('--steps',type=int,nargs='+',default=[100,300,500,1000]); p.add_argument('--csv',default='data/sp500.csv'); p.add_argument('--lookback',type=int,default=60); p.add_argument('--horizon',type=int,default=20); a=p.parse_args(); torch.set_num_threads(2)
    if min(a.train,a.val,a.test,a.epochs,a.scenarios,a.lookback,a.horizon,*a.steps)<2: p.error('sizes >=2 required')
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(a.seed); L,H,M=a.lookback,a.horizon,a.scenarios; market=a.process=='sp500'; params=Params()
    if market:
        close=load_prices(a.csv); (c,y,_),(cv,yv,_),(ct,yt,ix),r=split_prices(close,L,H); mu,sd=r.mean(),r.std(); fit=garch_fit(r); bench=garch_paths(ct,M,H,rng,fit); dates=close.index[ix].astype(str).to_numpy(dtype=str)
    else:
        c,y,_=dataset(a.process,a.train,L,H,rng,params); cv,yv,_=dataset(a.process,a.val,L,H,rng,params); ct,yt,v=dataset(a.process,a.test,L,H,rng,params); mu,sd=c.mean(),c.std(); dates=np.arange(len(ct)); bench=simulate(a.process,len(ct)*M,H,rng,params,None if v is None else np.repeat(v,M))[0].reshape(len(ct),M,H)
        ref=simulate(a.process,len(ct)*M,H,rng,params,None if v is None else np.repeat(v,M))[0].reshape(len(ct),M,H)
    norm=lambda x:(x-mu)/sd; tensor=lambda x:torch.tensor(norm(x),dtype=torch.float32)
    # Cap validation sampling cost, fixed evenly spaced contexts; same contexts for all candidates.
    vi=np.linspace(0,len(cv)-1,min(128,len(cv)),dtype=int); vm=min(M,64); vc=tensor(cv[vi]); vy=norm(yv[vi]); trials=[]; best=None
    for cls in (Predictor,ContextPredictor):
        torch.manual_seed(a.seed); model=cls(L,H); hist=train(model,tensor(c),tensor(y),tensor(cv),tensor(yv),a.epochs,a.seed+1); np.savetxt(root/f'{cls.__name__}_loss.csv',hist,delimiter=',',header='epoch,train,val',comments='')
        for steps in a.steps:
            x=sample(model,vc,H,vm,steps,a.seed+2); k=calibrate(x,vy); raw=scores(x,vy)['crps']; adjusted=scores(scale(x,k),vy)['crps']; row=dict(architecture=cls.__name__,steps=steps,raw_crps=raw,calibrated_crps=adjusted,scale=k); trials.append(row)
            if best is None or raw<best[0]: best=(raw,cls,model,steps,k)
    _,cls,model,steps,k=best; torch.manual_seed(a.seed); ab=cls(L,H); hist=train(ab,torch.zeros_like(tensor(c)),tensor(y),torch.zeros_like(tensor(cv)),tensor(yv),a.epochs,a.seed+1); np.savetxt(root/'ablation_loss.csv',hist,delimiter=',',header='epoch,train,val',comments='')
    x=sample(model,tensor(ct),H,M,steps,a.seed+3); z=sample(ab,torch.zeros_like(tensor(ct)),H,M,steps,a.seed+3); name='garch' if market else 'oracle'; candidates={name:bench,'conditional':x*sd+mu,'conditional_calibrated':scale(x,k)*sd+mu,'unconditional':z*sd+mu}; rows=[]
    for key,value in candidates.items():
        q=norm(value); row=dict(model=key,**scores(q,norm(yt)),joint_mmd_proxy=joint_mmd(q,norm(yt),norm(ct)),**diagnostics(value,yt,ct));
        if not market: row['oracle_mmd_proxy']=conditional_path_mmd(q,norm(ref))
        rows.append(row)
    for filename,records in [('metrics.csv',rows),('validation.csv',trials)]:
        with (root/filename).open('w') as f: w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    config={**vars(a),'architecture':cls.__name__,'selected_steps':steps,'scale':k,'mean':float(mu),'std':float(sd),'sde':vars(params),'test_contexts':len(ct),'benchmark':name}; (root/'config.json').write_text(json.dumps(config,indent=2)); torch.save({'state':model.state_dict(),'config':config},root/'conditional.pt'); torch.save({'state':ab.state_dict(),'config':config},root/'unconditional.pt')
    np.savez_compressed(root/'scenarios.npz',context=ct,actual=yt,dates=dates,**candidates); (root/'paired_ci.json').write_text(json.dumps({key:paired_ci(norm(candidates['conditional']),norm(candidates[key]),norm(yt),block=3 if market else 1,seed=a.seed) for key in (name,'unconditional')},indent=2)); print(rows)
if __name__=='__main__': main()
