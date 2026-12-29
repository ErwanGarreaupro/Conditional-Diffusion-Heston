"""PyTorch port of the original LibTorch VP diffusion core."""
import torch
from torch import nn

def schedule(s):
    B=.1*s+9.95*s*s
    return .1+19.9*s, torch.exp(-B/2), torch.sqrt(-torch.expm1(-B))

class Predictor(nn.Module):
    def __init__(self,L,H,width=128):
        super().__init__(); self.net=nn.Sequential(nn.Linear(L+H+1,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,H))
    def forward(self,y,s,c): return self.net(torch.cat((y,s,c),dim=-1))

def train(model,c,y,cv,yv,epochs,seed,patience=20):
    torch.manual_seed(seed); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    def noisy(y):
        s=.0001+.9999*torch.rand(len(y),1,device=y.device); e=torch.randn_like(y); _,a,b=schedule(s); return a*y+b*e,s,e
    vy,vs,ve=noisy(yv); best=float('inf'); history=[]
    for epoch in range(epochs):
        model.train(); total=0.
        for idx in torch.randperm(len(y),device=y.device).split(128):
            yy,s,e=noisy(y[idx]); loss=(model(yy,s,c[idx])-e).square().mean(); opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()*len(idx)
        model.eval()
        with torch.no_grad(): val=(model(vy,vs,cv)-ve).square().mean().item()
        if not torch.isfinite(torch.tensor(val)): raise RuntimeError('Nonfinite loss')
        history.append([epoch+1,total/len(y),val])
        if val<best: best=val; best_epoch=epoch; state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch>=patience: break
    model.load_state_dict(state); return history

@torch.no_grad()
def sample(model,c,H,M,steps,seed):
    torch.manual_seed(seed); model.eval(); c=c.repeat_interleave(M,dim=0); out=[]; h=.999/steps
    for cc in c.split(4096):
        y=torch.randn(len(cc),H,device=c.device)
        for k in range(steps):
            s=torch.full((len(cc),1),1-k*h,device=c.device); beta,_,sigma=schedule(s)
            y=y+h*(.5*beta*y-beta/sigma*model(y,s,cc))+torch.sqrt(beta*h)*torch.randn_like(y)
        out.append(y.cpu())
    return torch.cat(out).reshape(-1,M,H).numpy()
