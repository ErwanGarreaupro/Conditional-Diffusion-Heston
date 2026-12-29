import argparse,subprocess,sys
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser(); p.add_argument('--out',default='results/v2'); p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46]); p.add_argument('--processes',nargs='+',default=['bs','heston','sp500']); a,extra=p.parse_known_args(); frames=[]
for process in a.processes:
    for seed in a.seeds:
        out=Path(a.out)/process/str(seed); subprocess.run([sys.executable,'experiment.py','--process',process,'--seed',str(seed),'--out',str(out),*extra],check=True); frames.append(pd.read_csv(out/'metrics.csv').assign(process=process,seed=seed))
f=pd.concat(frames); f.to_csv(Path(a.out)/'all_metrics.csv',index=False); f.groupby(['process','model']).agg({k:['mean','std'] for k in ['crps','energy','variogram','coverage90','joint_mmd_proxy']}).to_csv(Path(a.out)/'summary.csv')
