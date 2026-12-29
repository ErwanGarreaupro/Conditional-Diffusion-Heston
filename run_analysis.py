"""Post-hoc financial diagnostics on frozen, raw log-return scenarios."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import dataset, Params
from src.market import load_prices, split_prices

REGIMES = ("low", "medium", "high")
def vol(x):
    return np.std(x, axis=-1)*np.sqrt(252)*100

def lag_corr(x, lag):
    a=x[..., :-lag].ravel(); b=x[..., lag:].ravel()
    return np.corrcoef(a,b)[0,1] if min(a.std(),b.std())>0 else np.nan

def training_contexts(cfg, base, context, actual):
    L,H=cfg["lookback"],cfg["horizon"]
    if cfg["process"]=="sp500":
        tr, _, te, _=split_prices(load_prices(base/cfg["csv"]),L,H)
        c=tr[0]; ct,yt,_=te
    else:
        rng=np.random.default_rng(cfg["seed"]); p=Params(**cfg["sde"])
        c,_,_=dataset(cfg["process"],cfg["train"],L,H,rng,p)
        dataset(cfg["process"],cfg["val"],L,H,rng,p)
        ct,yt,_=dataset(cfg["process"],cfg["test"],L,H,rng,p)
    np.testing.assert_allclose(ct,context,rtol=1e-6,atol=1e-9)
    np.testing.assert_allclose(yt,actual,rtol=1e-6,atol=1e-9)
    return c

def analyze_run(path, base):
    cfg=json.loads((path/"config.json").read_text())
    with np.load(path/"scenarios.npz",allow_pickle=False) as f:
        c,y=f["context"],f["actual"]
        models={k:f[k] for k in (cfg["benchmark"],"conditional","unconditional","conditional_calibrated")}
    if not all(np.isfinite(a).all() for a in [c,y,*models.values()]):
        raise ValueError(f"Nonfinite values: {path}")
    if any(a.shape!=(len(y),cfg["scenarios"],y.shape[1]) for a in models.values()):
        raise ValueError(f"Unexpected scenario shape: {path}")
    tr=training_contexts(cfg,base,c,y)
    past=vol(c); thresholds=np.quantile(vol(tr),[1/3,2/3])
    group=np.searchsorted(thresholds,past,side="left")
    meta=dict(process=cfg["process"],seed=cfg["seed"])
    rows=[]; profiles=[]; acfs=[]; points=[]
    for name,x in {"actual":y[:,None,:],**models}.items():
        future=vol(x).mean(1)
        for i in range(len(y)):
            points.append(dict(**meta,model=name,context=i,regime=REGIMES[group[i]],past_vol=past[i],future_vol=future[i]))
        for g,label in enumerate(REGIMES):
            mask=group==g
            if not mask.any(): continue
            a=x[mask]; total=a.sum(-1)*100
            row=dict(**meta,model=name,regime=label,n=int(mask.sum()),threshold_low=thresholds[0],threshold_high=thresholds[1],past_vol=past[mask].mean(),future_vol=future[mask].mean(),cumulative_std=total.std(),cumulative_q05=np.quantile(total,.05))
            if name!="actual":
                q=np.quantile(total,.05,axis=1)
                row["var_breach"]=np.mean(y[mask].sum(-1)*100<q)
                row["vol_bias"]=np.mean(future[mask]-vol(y[mask]))
                row["vol_mae"]=np.mean(abs(future[mask]-vol(y[mask])))
            rows.append(row)
            # Common raw second moment, estimable for actual and all models.
            # Not latent variance or per-context conditional variance.
            for j,value in enumerate(np.mean(a*a,axis=(0,1))*252):
                profiles.append(dict(**meta,model=name,regime=label,day=j+1,annual_second_moment=value))
        for lag in range(1,min(6,y.shape[1])):
            acfs.append(dict(**meta,model=name,lag=lag,returns=lag_corr(x,lag),squared=lag_corr(x*x,lag)))
    return rows,profiles,acfs,points

def plot(df, x, y, group, title, ylabel, path):
    fig,ax=plt.subplots(figsize=(7,4))
    for name,d in df.groupby(group,sort=False):
        if name=="conditional_calibrated": continue
        a=d.groupby(x)[y].agg(["mean","min","max"]).reset_index()
        xx=np.arange(len(REGIMES)) if x=="regime" else a[x].to_numpy()
        if x=="regime":
            a=a.set_index(x).reindex(REGIMES).reset_index()
            ax.set_xticks(xx); ax.set_xticklabels(a[x])
        ax.plot(xx,a["mean"].to_numpy(),marker="o",label=name)
        ax.fill_between(xx,a["min"].to_numpy(),a["max"].to_numpy(),alpha=.12)
    ax.set(title=title,xlabel=x,ylabel=ylabel); ax.legend(); fig.tight_layout()
    fig.savefig(path); plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",default="results/v2")
    p.add_argument("--out",default="results/financial")
    args=p.parse_args()
    base=Path(__file__).resolve().parent
    source=base/args.source; out=base/args.out; out.mkdir(parents=True,exist_ok=True)
    records=[[],[],[],[]]
    for process in ("bs","heston","sp500"):
        for seed in (42,43,44):
            for dst,src in zip(records,analyze_run(source/process/str(seed),base)): dst.extend(src)
    regimes,profiles,acfs,points=map(pd.DataFrame,records)
    for name,df in zip(("regimes","profiles","acf","context_volatility"),(regimes,profiles,acfs,points)):
        df.to_csv(out/f"{name}.csv",index=False)
    regimes.groupby(["process","model","regime"],sort=False).mean(numeric_only=True).drop(columns="seed").to_csv(out/"regime_summary.csv")
    for process in ("bs","heston","sp500"):
        d=regimes[regimes.process==process]
        plot(d,"regime","future_vol","model",f"{process}: future volatility by historical regime","Annualized volatility (%)",out/f"{process}_regimes.pdf")
        plot(acfs[acfs.process==process],"lag","squared","model",f"{process}: squared-return dependence","Pooled within-path correlation",out/f"{process}_acf.pdf")
    for process in ("bs","heston","sp500"):
        d=points[(points.process==process)&(points.seed==42)]
        fig,ax=plt.subplots(figsize=(7,4))
        for name,a in d.groupby("model",sort=False):
            if name=="conditional_calibrated": continue
            ax.scatter(a.past_vol,a.future_vol,s=9,alpha=.45,label=name)
        ax.set(xlabel="Historical annualized volatility (%)",ylabel="Future annualized volatility (%)",title=f"{process}: context response (seed 42)")
        ax.legend(); fig.tight_layout(); fig.savefig(out/f"{process}_context.pdf"); plt.close(fig)
    for regime in ("low","high"):
        d=profiles[(profiles.process=="heston")&(profiles.regime==regime)]
        plot(d,"day","annual_second_moment","model",f"Heston: {regime} historical volatility","Annualized return second moment",out/f"heston_{regime}_profile.pdf")
    print(f"Completed 9 frozen runs. Outputs: {out}")
if __name__=="__main__":
    main()
