import torch
from torch import nn

class ContextPredictor(nn.Module):
    """Historical returns and rolling volatilities; no external features."""
    def __init__(self,L,H,width=128):
        super().__init__()
        self.register_buffer('freq', 2*torch.pi*2**torch.arange(8,dtype=torch.float32))
        self.context=nn.Sequential(nn.Linear(L+3,64),nn.SiLU(),nn.Linear(64,32))
        self.input=nn.Linear(H+16+32,width)
        self.block=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.output=nn.Linear(width,H)
    def forward(self,y,s,c):
        vol=torch.stack([c[:,-k:].std(dim=1,unbiased=False) for k in (5,20,60)],dim=1)
        z=self.context(torch.cat([c,vol],dim=1)); t=s*self.freq
        h=self.input(torch.cat([y,t.sin(),t.cos(),z],dim=1))
        return self.output(h+self.block(h))
